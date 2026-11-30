"""The policies' client: RAAG on top of the frozen policy's server.

    base         PolicyClient (openpi's websocket connection) and ChunkExecutor (replans every replan_steps)
    target       TargetPolicy: the current target from the task's goal predicates and what the cameras see
    raag         RAAGPolicy: retrieval, confidence gate, geometric selection, the pull, the memory's contact
    sam3         SAM 3: the server's requests, the things' identification (seg=sam3*), the memory's looks
    calib        the front camera re-fitted from the robot's own parts (calib=auto, calib=stale_pose)
"""
