"""The memory: the frozen policy's clean successes, recorded as relations, as the retrieval reads them.

    bank           MemoryBank: read access to a collected bank
    collect        the collectors (python -m scripts.collect_memory)
    phases         a recorded trajectory's phases: the close and release frames, the soft phase
    crop_encoder   the frozen crop encoder of policies without their own embeddings (the SIMPLER policies)
    embed_crops    python -m raag.memory.embed_crops: backfill a bank's crop embeddings with it
    check_phases   python -m raag.memory.check_phases --tag <tag>: flag samples with an anomalous phase structure

Changing what the collectors write changes the retrieval key: the bank is then rebuilt.
"""
