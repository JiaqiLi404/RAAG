"""Running and scoring the evaluations (ManiSkill and SIMPLER; LIBERO has its own harness in raag.envs.libero).

    drivers     the evaluation drivers: the FailureBench states and official conditions, the frozen policy's and
                RAAG's lock-step runs over them
    records     each episode's record and its artifacts (traces, videos)
    videos      the frames of those videos and the top-k retrieval figure
    aggregate   the one definition of what a table number means; every reported rate goes through it
"""
