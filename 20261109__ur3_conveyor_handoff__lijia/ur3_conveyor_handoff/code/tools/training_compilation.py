"""Compile the training executable afresh before checking its memory budget."""


def compile_for_memory_audit(train_step, *args, audit_directory=None):
    import jax
    from jax.experimental.compilation_cache import compilation_cache

    # JAX0.5.3 memoizes is_cache_used() after the first compile. Changing the
    # enable flag alone leaves an initialized cache active. Reset process-local
    # cache state as well; this does not remove shared cache files from disk.
    previous = jax.config.jax_enable_compilation_cache
    compilation_cache.reset_cache()
    try:
        jax.config.update('jax_enable_compilation_cache', False)
        lowered = train_step.lower(*args)
        if audit_directory is not None:
            import gzip
            import json
            from pathlib import Path
            directory = Path(audit_directory)
            directory.mkdir(parents=True, exist_ok=True)
            with gzip.open(directory / 'lowered.mlir.gz', 'wt') as stream:
                stream.write(lowered.as_text())
            (directory / 'donation.json').write_text(json.dumps(dict(
                flat_donated_arguments=list(lowered.donate_argnums),
                persistent_compilation_cache_enabled=False), indent=2) + '\n')
        compiled = lowered.compile()
        if audit_directory is not None:
            memory = compiled.memory_analysis()
            (directory / 'memory_before_hlo.json').write_text(json.dumps({name: int(getattr(memory, name)) for name in (
                'argument_size_in_bytes', 'output_size_in_bytes', 'alias_size_in_bytes', 'temp_size_in_bytes')}, indent=2) + '\n')
            with gzip.open(directory / 'optimized.hlo.gz', 'wt') as stream:
                stream.write(compiled.as_text())
            memory = compiled.memory_analysis()
            (directory / 'memory.json').write_text(json.dumps({name: int(getattr(memory, name)) for name in (
                'argument_size_in_bytes', 'output_size_in_bytes', 'alias_size_in_bytes', 'temp_size_in_bytes')}, indent=2) + '\n')
        return compiled
    finally:
        compilation_cache.reset_cache()
        jax.config.update('jax_enable_compilation_cache', previous)
