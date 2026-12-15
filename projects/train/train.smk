"""Snakemake rules for model training.

Rules:
  train         run `train fit` locally via the Lightning CLI
  train_remote  submit training to Nautilus via train-remote

Only one of the two is defined, controlled by the `remote_train`
config flag.

For remote training, the model and batch file end up in
`remote_run_dir` on S3, so the rule's local output is a
sentinel file marking the rule's completion. Remote training also needs
`remote_background_dir` and `remote_waveforms_dir` in the config.

The train_config YAML defines all the model/data/trainer hyperparameters.
This rule adds the preprocessing args shared with inference, and any
`train_overrides` from the config.
"""

PRETRAINED_MODEL_DIR = config["pretrained_model_dir"]
train_out = Path(PRETRAINED_MODEL_DIR or run_dir / "train")
train_log_dir = log_dir / "train"

TRAIN_CONTAINER = container("train")


# GPUs for training. Uses `train_num_gpus` of them, determined by `train_gpus`
# on a shared node or the least used with `auto`. `null` uses whatever is
# visible, which for slurm is the allocation.
TRAIN_GPU_ENV = gpu_env(config["train_gpus"], config["train_num_gpus"])
TRAIN_NUM_GPUS = config["train_num_gpus"]


def _val_waveform_inputs(wildcards):
    """Validation waveforms, one file per population."""
    return expand(val_waveform_files, population=POPULATIONS)


def _train_waveform_inputs(wildcards):
    """Pre-generated training waveforms, one file per population, when enabled."""
    if PREGENERATE_TRAINING_WAVEFORMS:
        return expand(training_waveform_files, population=POPULATIONS)
    return []


# Arguments shared between local and remote training.
train_data_params = dict(
    train_config=config["train_config"],
    seed=config["seed"],
    ifos="[" + ",".join(config["ifos"]) + "]",
    sample_rate=config["sample_rate"],
    kernel_length=config["kernel_length"],
    fduration=config["fduration"],
    fftlength=config["fftlength"] or "null",
    highpass=config["highpass"],
    lowpass=config["lowpass"] or "null",
)

train_cli_args = (
    " --config {params.train_config}"
    " --seed_everything {params.seed}"
    " --data.ifos '{params.ifos}'"
    " --data.background_dir {params.background_dir}"
    " --data.waveforms_dir {params.waveforms_dir}"
    " --data.sample_rate {params.sample_rate}"
    " --data.kernel_length {params.kernel_length}"
    " --data.fduration {params.fduration}"
    " --data.fftlength {params.fftlength}"
    " --data.highpass {params.highpass}"
    " --data.lowpass {params.lowpass}"
    " --trainer.logger.save_dir {params.save_dir}"
)

# Per-run changes to the train config. They come after --config, so
# they replace its values.
train_cli_args += "".join(
    f" --{name} {value}" for name, value in config["train_overrides"].items()
)


if PRETRAINED_MODEL_DIR:
    pass

elif config["remote_train"]:

    rule train_remote:
        """Submit training to Nautilus and wait for the pod.

        train-remote runs on the submit node, while the training
        itself runs in a pod on the Nautilus. The background_dir,
        waveforms_dir, and remote_run_dir must all be s3:// paths that
        the pod can reach, and AWS_* / WANDB_API_KEY must be set in the
        submitting environment.

        NOTE: not yet functional
        """
        input:
            background=train_background_files,
            val_waveforms=_val_waveform_inputs,
            train_waveforms=_train_waveform_inputs,
        output:
            touch(str(train_out / "remote_train.done")),
        log:
            str(train_log_dir / "train_remote.log"),
        localrule: True
        params:
            **train_data_params,
            background_dir=config["remote_background_dir"],
            waveforms_dir=config["remote_waveforms_dir"],
            save_dir=config["remote_run_dir"],
        shell:
            "train-remote --train_args fit" + train_cli_args + " &> {log}"

else:

    rule train:
        """Train the aframe model with the Lightning CLI.

        With gpu_rules_local set to True, this runs on the node where
        snakemake is invoked.

        The waveform sampler is given exactly this rule's validation and
        training waveform files, one per active population. The GPU count
        overrides trainer.devices in the train config.
        """
        input:
            background=train_background_files,
            val_waveforms=_val_waveform_inputs,
            train_waveforms=_train_waveform_inputs,
        output:
            exported=str(train_out / "model_exported.pt2"),
            batch=str(train_out / "batch.hdf5"),
        log:
            str(train_log_dir / "train.log"),
        localrule: config["gpu_rules_local"]
        container:
            TRAIN_CONTAINER
        # never reaches condor, so slurm GPU keys only
        resources:
            **rule_resources("train", "train"),
            slurm_partition=config["train_partition"],
            gpu=TRAIN_NUM_GPUS,
        params:
            **train_data_params,
            gpu_env=TRAIN_GPU_ENV,
            num_gpus=TRAIN_NUM_GPUS,
            background_dir=str(train_bg),
            waveforms_dir=str(train_waveforms),
            save_dir=str(train_out),
            # comma-separated, since snakemake writes a list of files with
            # spaces, which the CLI would read as a single path
            val_files=lambda wc, input: ",".join(input.val_waveforms),
            train_files=lambda wc, input: ",".join(input.train_waveforms),
        shell:
            "{params.gpu_env}python -m train fit"
            + train_cli_args
            + " --data.waveform_sampler.init_args.val_waveform_files"
            " '[{params.val_files}]'"
            + (
                " --data.waveform_sampler.init_args.training_waveform_files"
                " '[{params.train_files}]'"
                if PREGENERATE_TRAINING_WAVEFORMS
                else ""
            )
            + " --trainer.devices {params.num_gpus} &> {log}"
