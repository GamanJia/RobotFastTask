"""Explicit checkpoint precision with the upstream UR3 policy transforms."""


def install_bounded_policy_restore():
    """Install single-stream restore and cap the in-flight checkpoint reads."""
    import orbax.checkpoint as ocp
    from orbax.checkpoint._src.serialization import serialization, tensorstore_utils
    from checkpoint_io_limits import bounded_context_factory
    from streaming_restore import install_streaming_restore

    class BoundedCheckpointer(ocp.Checkpointer):
        def __init__(self, primary_host=0, use_ocdbt=True, use_zarr3=False):
            handler = ocp.PyTreeCheckpointHandler(use_ocdbt=use_ocdbt, use_zarr3=use_zarr3, restore_concurrent_gb=6)
            options = ocp.options.MultiprocessingOptions(primary_host=primary_host)
            super().__init__(handler, multiprocessing_options=options)

    factory = bounded_context_factory(tensorstore_utils.get_ts_context, maximum=1)
    tensorstore_utils.get_ts_context = factory
    serialization.TS_CONTEXT = factory(use_ocdbt=False)
    ocp.PyTreeCheckpointer = BoundedCheckpointer
    install_streaming_restore()


def create_policy(config, checkpoint, *, parameter_dtype, sample_kwargs=None):
    from pathlib import Path
    import jax.numpy as jnp
    from openpi.models import model as model_lib
    from openpi.policies import policy
    from openpi.training import checkpoints
    from openpi import transforms

    if parameter_dtype not in ('float32', 'bfloat16'):
        raise ValueError(parameter_dtype)
    checkpoint = Path(checkpoint)
    model = config.model.load(model_lib.restore_params(
        checkpoint / 'params', dtype=getattr(jnp, parameter_dtype)))
    model.eval()
    data = config.data.create(config.assets_dirs, config.model)
    if data.asset_id is None:
        raise ValueError('Checkpoint normalization asset id is required')
    statistics = checkpoints.load_norm_stats(checkpoint / 'assets', data.asset_id)
    return policy.Policy(
        model,
        transforms=[transforms.InjectDefaultPrompt(None), *data.data_transforms.inputs,
                    transforms.Normalize(statistics, use_quantiles=data.use_quantile_norm),
                    *data.model_transforms.inputs],
        output_transforms=[*data.model_transforms.outputs,
                           transforms.Unnormalize(statistics, use_quantiles=data.use_quantile_norm),
                           *data.data_transforms.outputs],
        sample_kwargs={'num_steps': 10} if sample_kwargs is None else sample_kwargs,
        metadata=config.policy_metadata)


def experiment_config(directory):
    import argparse
    import json
    from pathlib import Path
    import sys
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / 'code/policies'))
    from train_d_pi05 import make_config
    settings = json.loads((Path(directory) / 'experiment.json').read_text())
    settings.update(workers=0, resume=False)
    for key in ('train', 'validation', 'assets', 'base_params', 'run_root'):
        if key in settings:
            settings[key] = Path(settings[key])
    return make_config(argparse.Namespace(**settings)), settings
