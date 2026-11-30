"""RAAG itself: the three stages, in the order they run (localize -> grasp -> transport), one episode, and the driver
that runs many episodes in lock-step.

    <stage>.py         WHAT to recall: the retrieval index and its endpoint. No simulator calls: given a bank and a
                       relational observation it picks the memory and the timestep to aim for.
    <stage>_guide.py   HOW to execute it: the closed loop that drives toward that endpoint, fusing with the frozen
                       policy by the retrieval confidence.
    gate.py            the confidence gate (CG, RAAG_CG) that can set the linear fusion's blend weight
    episode.py         one episode: the stages, the grasp-verification retries, the hand-off, the policy finishing
    lockstep.py        many episodes in lock-step: the policy forward batched across environments, one budget each

Transport has no index of its own: it reuses ``LocalizeIndex`` with the receptacle as the reference.
"""
