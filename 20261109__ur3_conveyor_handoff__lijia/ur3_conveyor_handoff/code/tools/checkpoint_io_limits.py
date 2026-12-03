"""Process-local checkpoint I/O limits; not a remedy for machine-check faults.

The pause guard must still pass before this module is used with real libraries.
"""

from functools import lru_cache


def bounded_context_factory(factory, *, maximum=1):
    if not isinstance(maximum, int) or isinstance(maximum, bool) or maximum < 1:
        raise ValueError("maximum must be a positive integer")

    @lru_cache(maxsize=8)
    def get_context(*, use_ocdbt=True, file_io_concurrency_limit=None,
                    data_copy_concurrency_limit=None):
        def capped(value):
            if value is None:
                return maximum
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError("Concurrency must be a positive integer")
            return min(value, maximum)
        return factory(use_ocdbt=use_ocdbt,
                       file_io_concurrency_limit=capped(file_io_concurrency_limit),
                       data_copy_concurrency_limit=capped(data_copy_concurrency_limit))

    return get_context


def install_checkpoint_io_limits():
    from experiment_guard import check_experiment_access
    check_experiment_access()
    from orbax.checkpoint._src.serialization import serialization
    from orbax.checkpoint._src.serialization import tensorstore_utils

    factory = bounded_context_factory(tensorstore_utils.get_ts_context, maximum=1)
    tensorstore_utils.get_ts_context = factory
    serialization.TS_CONTEXT = factory(use_ocdbt=False)
    specs = {}
    for ocdbt in (False, True):
        spec = factory(use_ocdbt=ocdbt).spec.to_json()
        for key in ("file_io_concurrency", "data_copy_concurrency"):
            if spec.get(key, {}).get("limit") != 1:
                raise RuntimeError(f"Checkpoint context failed verification: {spec}")
        specs[str(ocdbt)] = spec
    return specs
