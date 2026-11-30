"""The entry points you run:

    python -m scripts.collect_memory     roll out the frozen policy, keep the successes (the memory bank)
    python -m scripts.collect_failures   roll out the frozen policy, keep the failures (the failure bench)
    python -m scripts.eval_retrieval     the evaluation: frozen policy vs RAAG, with an end-of-run table
    python -m scripts.eval_libero        the LIBERO harness (raag/envs/libero/): frozen policies and RAAG

Everything else runs in place: the memory-bank pipeline is ``raag.memory.*``, tables, figures and benchmarks are
``analysis.*``. Shared evaluation setup is ``raag.evaluation.drivers``.
"""
