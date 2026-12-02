import torch
from ml4gw.utils.slicing import sample_kernels

from train.data.base import BaseAframeDataset

Tensor = torch.Tensor


class AutoencoderAframeDataset(BaseAframeDataset):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.hparams.waveform_prob = 1

    @torch.no_grad()
    def inject(
        self, X: Tensor, waveforms: Tensor | None = None
    ) -> tuple[Tensor, None]:
        if self.waveforms_from_disk and waveforms is None:
            raise ValueError(
                "Waveforms should be passed to the `inject` method "
                "if waveforms are being loaded from disk, got None"
            )

        X, psds = self.psd_estimator(X)
        X = self.inverter(X)
        X = self.reverser(X)

        N = len(X)
        if self.waveforms_from_disk:
            idx = torch.randperm(waveforms.shape[0])[:N]
            waveforms = waveforms[idx].to(X.device).float()
            hc, hp = waveforms[:, 0], waveforms[:, 1]
        else:
            hc, hp = self.waveform_sampler.sample(X)

        dec, psi, phi = self.sample_extrinsic(X)
        snrs = self.snr_sampler.sample((N,)).to(X.device)
        responses = self.projector(
            dec, psi, phi, snrs, psds, cross=hc, plus=hp
        )
        # If we're loading waveforms from disk, we'll have sliced
        # the waveforms already in `on_before_batch_transfer`
        if not self.waveforms_from_disk:
            responses = self.slice_waveforms(responses)

        kernels = sample_kernels(
            responses, kernel_size=X.size(-1), coincident=True
        )
        X += kernels
        X = self.whitener(X, psds)
        return X, None

    def build_val_batches(self, background, signals):
        X_bg, X_inj, psds = super().build_val_batches(background, signals)
        X_bg = self.whitener(X_bg, psds)
        # whiten each view of injections
        X_fg = []
        for inj in X_inj:
            inj = self.whitener(inj, psds)
            X_fg.append(inj)

        X_fg = torch.stack(X_fg)
        return X_bg, X_fg
