"""OpenVLA-OFT on the SO101: training data, training, deployment and the RAAG front end.

  * data: ``scripts.export_lerobot_hdf5`` (LeRobot -> HDF5), ``merge_so101_exports`` (merge,
    rewrite as anchored deltas), ``build_rlds.sh`` + ``build_so101_rlds`` + ``rlds_builder/``
    (HDF5 -> RLDS), ``validate_so101_rlds``.
  * training: ``train`` (validated launcher for upstream ``finetune.py``), ``setup_cuda_env.sh``,
    ``verify_cuda_environment``, ``scripts.apply_openvla_oft_so101`` (the SO101 patch of the
    vendored checkout), ``verify_so101_oft_import``, ``write_training_sidecar``.
  * checkpoints: ``materialize_checkpoint`` (merged weights are a cache rebuilt from the
    adapter), ``deploy_so101`` (validated server launcher).
  * sessions, on the robot computer: ``evaluate_so101`` (one rollout: observations out, actions in,
    checked and executed), ``interactive_test`` (the operator's sessions), ``raag_debug_view`` (the
    dashboard), ``summarize_sessions``.
  * on the inference computer: ``raag_controller`` / ``delta_guidance`` (RAAG localization on the
    policy's discrete logits), ``deploy/`` (the server that answers with the actions).
"""

import os

# Disable Media Foundation hardware transforms (slow camera opening on Windows) before any cv2 capture.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
