"""Real-robot perception: what a simulator gives for free and a camera does not.

  * ``sam3_tracker`` -- SAM 3 video tracking, batch (bank building) and streaming (live).
  * ``annotate`` -- tracked masks plus joints -> the ``RelationalObs`` RAAG retrieves on.
  * ``episodes``, ``lerobot_frames`` -- a demonstration's grasp window and full-resolution frames.
  * ``build_bank``, ``convert_sim_bank`` -- the SO101 memory bank, from demonstrations or from a
    simulated bank.
  * ``sam3_http_server``, ``sam3_track_server`` -- SAM 3 served to the real robot and to the
    simulated benchmarks (``RAAG_PERCEPTION=sam3track``).
  * ``compare_segmenters``, ``finetune_sam3``, ``sam3_negatives`` -- the segmenter study: the comparison on
    simulator frames, the fine-tune and its vocabularies. Its scoring scripts are ``analysis/seg_*``.
"""
