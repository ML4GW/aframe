import io
import shutil

import fsspec
import h5py
import torch
from architectures.supervised import SupervisedTransferRegressionCombined
from lightning import pytorch as pl
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.cli import SaveConfigCallback
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.utilities import grad_norm


def write_hdf5(path: str, datasets: dict[str, torch.Tensor]) -> None:
    """Write tensors to an HDF5 file at a local or s3:// path."""
    # build the file in memory, since s3 files can't seek
    with io.BytesIO() as buffer:
        with h5py.File(buffer, "w") as f:
            for name, x in datasets.items():
                f[name] = x.cpu().numpy()
        with fsspec.open(path, "wb") as f:
            f.write(buffer.getvalue())


class WandbSaveConfig(SaveConfigCallback):
    """
    Override of `lightning.pytorch.cli.SaveConfigCallback` for use with WandB
    to ensure all the hyperparameters are logged to the WandB dashboard.
    """

    def get_wandb_logger(self, trainer) -> WandbLogger | None:
        for logger in trainer.loggers:
            if isinstance(logger, WandbLogger):
                return logger

    def save_config(self, trainer, _, stage) -> None:
        wandb_logger = self.get_wandb_logger(trainer)
        if stage == "fit" and wandb_logger is not None:
            # pop off unecessary trainer args
            config = self.config.as_dict()
            config.pop("trainer")
            wandb_logger.experiment.config.update(config)


class EmbeddingExport(torch.nn.Module):
    """Expose model embeddings as a separately exported forward graph."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, *inputs):
        return self.model.embed(*inputs)


class ModelCheckpoint(pl.callbacks.ModelCheckpoint):
    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        # A resumed run logs to a new logger version, so the dirpath
        # changes and Lightning drops the pre-resume best. Restore it
        # so on_train_end exports the best epoch across the whole run.
        self.best_model_score = state_dict["best_model_score"]
        self.best_k_models = state_dict["best_k_models"]
        self.kth_best_model_path = state_dict["kth_best_model_path"]
        self.kth_value = state_dict["kth_value"]

    def on_train_epoch_end(self, trainer, pl_module):
        super().on_train_epoch_end(trainer, pl_module)
        # Lightning 2.6 writes last.ckpt only on epochs that save a new
        # best; write it every epoch so a resume starts from the latest.
        if not self._should_skip_saving_checkpoint(trainer):
            monitor_candidates = self._monitor_candidates(trainer)
            self._save_last_checkpoint(trainer, monitor_candidates)

    def on_train_end(self, trainer, pl_module):
        torch.cuda.empty_cache()
        # Restore the best checkpoint's weights for export.
        # torch>=2.6 defaults torch.load to weights_only=True,
        # which rejects the pickled distribution objects
        # (e.g. ml4gw.distributions.Cosine) in the saved hyperparameters.
        # Set weights_only=False and load the state_dict into pl_module.
        with fsspec.open(self.best_model_path, "rb") as f:
            ckpt = torch.load(f, map_location="cpu", weights_only=False)
        pl_module.load_state_dict(ckpt["state_dict"])

        X, _ = trainer.datamodule.sample_train_batch(pl_module.device)

        example = X if isinstance(X, tuple) else (X,)
        # Whitening crops the batch to a non-contiguous view. A model
        # exported from one fails its own input check on every call, and
        # However, if it were on CPU already, it remains non-contiguous, and
        # a model that gets exported with `x` as an example input fails.
        example = tuple(x.cpu().contiguous() for x in example)
        model = pl_module.model.to("cpu")
        model.eval()
        # Dim.AUTO allows the batch size to be dynamic.
        dynamic_shapes = tuple({0: torch.export.Dim.AUTO} for _ in example)
        exported = torch.export.export(
            model, example, dynamic_shapes=dynamic_shapes
        )

        artifacts = {"model_exported.pt2": exported}
        if callable(getattr(model, "embed", None)):
            artifacts["embeddings_exported.pt2"] = torch.export.export(
                EmbeddingExport(model).eval(),
                example,
                dynamic_shapes={"inputs": dynamic_shapes},
            )

        save_dir = trainer.logger.save_dir
        for filename, artifact in artifacts.items():
            with fsspec.open(f"{save_dir}/{filename}", "wb") as f:
                torch.export.save(artifact, f)
        with (
            fsspec.open(self.best_model_path, "rb") as src,
            fsspec.open(f"{save_dir}/best.ckpt", "wb") as dst,
        ):
            shutil.copyfileobj(src, dst)


class FusedModelCheckpoint(ModelCheckpoint):
    def on_train_end(self, trainer, pl_module):
        super().on_train_end(trainer, pl_module)
        save_dir = trainer.logger.save_dir
        torch.cuda.empty_cache()
        # Restore the best checkpoint's weights for export.
        # torch>=2.6 defaults torch.load to weights_only=True,
        # which rejects the pickled distribution objects
        # (e.g. ml4gw.distributions.Cosine) in the saved hyperparameters.
        # Set weights_only=False and load the state_dict into pl_module.
        with fsspec.open(self.best_model_path, "rb") as f:
            ckpt = torch.load(f, map_location="cpu", weights_only=False)
        pl_module.load_state_dict(ckpt["state_dict"])
        model = SupervisedTransferRegressionCombined(
            resnet=trainer.datamodule.graph.to("cpu"),
            regresser=pl_module.model.to("cpu"),
        )
        model.eval()

        X, _ = trainer.datamodule.sample_td_batch(pl_module.device)

        example = X if isinstance(X, tuple) else (X,)
        # Whitening crops the batch to a non-contiguous view. A model
        # exported from one fails its own input check on every call, and
        # However, if it were on CPU already, it remains non-contiguous, and
        # a model that gets exported with `x` as an example input fails.
        example = tuple(x.cpu().contiguous() for x in example)
        # Dim.AUTO allows the batch size to be dynamic.
        dynamic_shapes = tuple({0: torch.export.Dim.AUTO} for _ in example)
        exported = torch.export.export(
            model, example, dynamic_shapes=dynamic_shapes
        )

        with (
            fsspec.open(f"{save_dir}/model_exported.pt2", "rb") as src,
            fsspec.open(
                f"{save_dir}/seperated_model_exported.pt2", "wb"
            ) as dst,
        ):
            shutil.copyfileobj(src, dst)

        artifacts = {"model_exported.pt2": exported}
        for filename, artifact in artifacts.items():
            with fsspec.open(f"{save_dir}/{filename}", "wb") as f:
                torch.export.save(artifact, f)


class SaveAugmentedBatch(Callback):
    def on_train_start(self, trainer, pl_module):
        if trainer.global_rank == 0:
            # find device module is on
            device = pl_module.device
            save_dir = trainer.logger.save_dir

            X, y, *_ = trainer.datamodule.sample_train_batch(device)
            # If X is not a tuple, make it one for consistency
            # of format for saving to file below
            if not isinstance(X, tuple):
                X = (X,)
            batch = {f"input_{i}": x for i, x in enumerate(X)}
            # unsupervised models have no labels
            if y is not None:
                if not isinstance(y, tuple):
                    y = (y,)
                for i, y_i in enumerate(y):
                    batch[f"output_{i}"] = y_i
            write_hdf5(f"{save_dir}/batch.hdf5", batch)

            # build val batch by hand
            [background, _, _], [signals] = next(
                iter(trainer.datamodule.val_dataloader())
            )
            background = background.to(device)
            signals = signals.to(device)
            X_bg, X_inj, *_ = trainer.datamodule.build_val_batches(
                background, signals
            )
            # Make background and injected validation data into
            # tuples for consistency if necessary
            if not isinstance(X_bg, tuple):
                X_bg = (X_bg,)
            if not isinstance(X_inj, tuple):
                X_inj = (X_inj,)
            val_batch = {}
            for i, (bg, inj) in enumerate(zip(X_bg, X_inj, strict=True)):
                val_batch[f"X_bg_{i}"] = bg
                val_batch[f"X_inj_{i}"] = inj
            write_hdf5(f"{save_dir}/val_batch.hdf5", val_batch)

            # while we're here let's log the wandb url
            # associated with the run
            maybe_wandb_logger = trainer.loggers[-1]
            if isinstance(maybe_wandb_logger, pl.loggers.WandbLogger):
                url = maybe_wandb_logger.experiment.url
                with fsspec.open(f"{save_dir}/wandb_url.txt", "w") as f:
                    f.write(url)


class SaveFusedAugmentedBatch(SaveAugmentedBatch):
    def on_train_start(self, trainer, pl_module):
        if trainer.global_rank == 0:
            super().on_train_start(trainer, pl_module)
            # This only changes batch.hdf5
            # find device module is on
            device = pl_module.device
            save_dir = trainer.logger.save_dir

            with (
                fsspec.open(f"{save_dir}/batch.hdf5", "rb") as src,
                fsspec.open(f"{save_dir}/separated_batch.hdf5", "wb") as dst,
            ):
                shutil.copyfileobj(src, dst)

            X, y, *_ = trainer.datamodule.sample_td_batch(device)
            # If X is not a tuple, make it one for consistency
            # of format for saving to file below
            if not isinstance(X, tuple):
                X = (X,)
            batch = {f"input_{i}": x for i, x in enumerate(X)}
            # unsupervised models have no labels
            if y is not None:
                if not isinstance(y, tuple):
                    y = (y,)
                for i, y_i in enumerate(y):
                    batch[f"output_{i}"] = y_i
            write_hdf5(f"{save_dir}/batch.hdf5", batch)


class GradientTracker(Callback):
    def __init__(self, norm_type: int = 2):
        self.norm_type = norm_type

    def on_before_optimizer_step(self, trainer, pl_module, optimizer):
        norms = grad_norm(pl_module, norm_type=self.norm_type)
        total_norm = norms[f"grad_{float(self.norm_type)}_norm_total"]
        self.log(f"grad_norm_{self.norm_type}", total_norm)
