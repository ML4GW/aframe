"""In-process inference: the snapshotter -> whitener -> NN ensemble on a GPU.

Streams the updates of a stream sequence through the model locally instead of
sending them to a Triton server.

Supports three backends:
    export: load ExportedProgram and run as a GraphModule. GPU agnostic
    compile: load ExportedProgram + torch.compile. GPU agnostic, per-job warmup
    aoti: load pre-compiled AOTInductor package. GPU specific, no warmup.
"""

import logging
import time
from pathlib import Path

import numpy as np
import torch
from ml4gw.utils.slicing import unfold_windows
from torch.export.passes import move_to_device_pass
from utils.preprocessing import BackgroundSnapshotter, BatchWhitener


def build_model(weights, backend, device, aoti_path=None):
    """Load the trained NN by backend."""
    if backend == "aoti":
        if aoti_path is None:
            raise ValueError("backend 'aoti' requires aoti_path")
        # aoti_load_package references torch._inductor.codecache without
        # importing it. `import torch._inductor.codecache` would make
        # `torch` local to this function, breaking the other backends.
        from torch._inductor import codecache  # noqa: F401

        return torch._inductor.aoti_load_package(str(aoti_path))

    if backend in ("export", "compile"):
        exported = torch.export.load(weights)
        module = exported.module().to(device)
        return torch.compile(module) if backend == "compile" else module

    raise ValueError(
        f"backend must be 'export', 'compile', or 'aoti', got {backend}"
    )


def compile_aoti(weights: Path, package: Path, device: str) -> None:
    """Compile the exported model into an AOTInductor package"""
    # Training exports the model on the CPU with its batch dimension left
    # free, so one package runs any number of kernels per call
    exported = move_to_device_pass(torch.export.load(weights), device)
    torch._inductor.aoti_compile_and_package(
        exported, package_path=str(package)
    )


class LocalInferenceClient:
    """Run the streaming ensemble locally, several streams at a time."""

    def __init__(
        self,
        weights: str,
        backend: str = "export",
        aoti_path: str | None = None,
        asd_length: float = 64.0,
        kernel_length: float = 1.5,
        fduration: float = 1.0,
        sample_rate: float = 2048.0,
        inference_sampling_rate: float = 4.0,
        batch_size: int = 128,
        highpass: float = 32.0,
        fftlength: float | None = None,
        augmentor=None,
        device: str = "cuda",
    ):
        self.device = device
        self.model = build_model(weights, backend, device, aoti_path)
        self.snapshotter = BackgroundSnapshotter(
            asd_length=asd_length,
            kernel_length=kernel_length,
            fduration=fduration,
            sample_rate=sample_rate,
            inference_sampling_rate=inference_sampling_rate,
        ).to(device)
        self.whitener = BatchWhitener(
            kernel_length=kernel_length,
            sample_rate=sample_rate,
            inference_sampling_rate=inference_sampling_rate,
            batch_size=batch_size,
            fduration=fduration,
            fftlength=fftlength,
            highpass=highpass,
            augmentor=augmentor,
        ).to(device)
        self._stream_state: torch.Tensor | None = None
        self._call_sizes: set[int] = set()
        name = device
        if "cuda" in device:
            name = torch.cuda.get_device_name(device)
        logging.info(f"LocalInferenceClient ready (backend={backend}, {name})")

    def reset(self):
        """Clear the streams' state before a new sequence"""
        self._stream_state = None

    def infer_streams(
        self,
        update: np.ndarray,
        asd_source: list[int],
        output_shapes: dict[str, tuple[int, ...]],
    ) -> np.ndarray:
        """
        Send a batch update with several streams through the model.

        Args:
            update:
                The new samples for this step, of shape `(N, C, step)`.
            asd_source:
                `N` indices. The `i`th stream of `update` is whitened by
                the ASD of stream `asd_source[i]`.

        Returns:
            Array of model outputs with shape `(N, batch_size)`.

        """
        num_streams, num_channels, _ = update.shape

        with torch.no_grad():
            # Move the new data to the device and append it to the streams'
            # snapshot state.
            x = torch.tensor(update, dtype=torch.float32, device=self.device)
            if self._stream_state is None:
                self._stream_state = torch.zeros(
                    num_streams,
                    num_channels,
                    self.snapshotter.state_size,
                    device=self.device,
                )
            full, state = self.snapshotter(x, self._stream_state)
            self._stream_state = state

            # Do the splitting, ASD estimation, and whitening manually, as
            # opposed to using the BatchWhitener, to avoid the logic in the
            # AsdEstimator that says that a batch of exactly two means that
            # the data from the second batch element should be whitened with
            # the ASD from the first batch element.
            size = self.whitener.asd_estimator.size
            asd_part, data = torch.split(
                full, [full.shape[-1] - size, size], dim=-1
            )
            asds = self.whitener.asd_estimator.spectral_density(
                asd_part[asd_source]
            )
            whitened = self.whitener.whitener(data, asds)

            # Unfold the whitened streams into kernels, and reshape so
            # that the ordering goes stream by stream and different streams'
            # outputs aren't interleaved.
            kernels = unfold_windows(
                whitened,
                self.whitener.kernel_size,
                self.whitener.stride_size,
            ).transpose(0, 1)

            kernels = kernels.reshape(
                -1, num_channels, self.whitener.kernel_size
            )

            # If the BatchWhitener was created with an augmentor, apply it here
            if self.whitener.augmentor is not None:
                kernels = self.whitener.augmentor(kernels)

            # With the compile backend, the first call at each size includes
            # compiling for that size. Time how long that takes and log it.
            start = time.perf_counter()
            y = self.model(kernels)
            if not isinstance(y, (tuple, list)):
                y = (y,)
            y = {key: y[i].cpu() for i, key in enumerate(output_shapes.keys())}
            batches = (
                y["detection_statistic"].reshape(num_streams, -1).shape[1]
            )
            for key in output_shapes.keys():
                y[key] = (
                    y[key]
                    .reshape(num_streams, batches, *output_shapes[key])
                    .numpy()
                )

            num_kernels = len(kernels)
            if num_kernels not in self._call_sizes:
                self._call_sizes.add(num_kernels)
                logging.info(
                    f"First call with {num_kernels} kernels took "
                    f"{time.perf_counter() - start:.1f} s"
                )
        return y
