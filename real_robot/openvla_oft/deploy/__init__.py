"""The inference computer, and what the robot computer shares with it.

  * ``platform_guard`` -- import the OpenVLA-OFT constants as SO101 whatever argv says.
  * ``discrete_policy`` -- the frozen policy's ``[K,D,B]`` action-bin logits.
  * ``rollout`` -- one rollout: the policy alone, or with RAAG (``raag_controller``), which reads the memory.
  * ``discrete_server`` -- the port that answers the robot computer with actions.
  * ``wire`` -- what both computers use: images as text, the identity of a calibration.
  * ``robot_io`` -- the frozen motor calibration and the follower's motor bus.
"""
