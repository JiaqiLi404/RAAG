"""RAAG -- training-free retrieval-augmented action generation for frozen VLAs.

A frozen policy is guided at test time toward the gripper-object relations of its past successes: retrieve
geometrically compatible experience, retarget the successful relation to the current scene, and let the policy
generate the motion toward it.

    core/          what every part shares: the scene / policy interfaces, the robot's conventions, the geometry
    memory/        the memory of successes: collecting it, reading it, its phases and crop embeddings
    method/        RAAG itself: localize -> grasp -> transport, the confidence gate, one episode, the lock-step driver
    evaluation/    running and scoring: the evaluation drivers, per-episode records and videos, the table numbers
    comparisons/   the other arms under the same contract: ablations and baselines (RT-Cache, VINN)
    envs/          one scene adapter per simulator (ManiSkill, SIMPLER) and the LIBERO client/server harness
    policies/      one policy adapter per frozen VLA (OpenVLA-OFT, the SIMPLER policies)
    paths.py       where models, data and outputs live: machine profiles and the output tree

``core`` and ``method`` never import a simulator or a model: scenes and policies arrive as arguments.
"""
