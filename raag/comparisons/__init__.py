"""The arms RAAG is compared against, run under the method's contract (RAAG_METHOD, RAAG_MEM_SELECT).

    ablations       single-axis arms of the method: replay, visual servoing, the policy's own approach, which
                    memory is used
    baselines       other methods reproduced over the same bank: RT-Cache, VINN
    rtcache_index   python -m raag.comparisons.rtcache_index: RT-Cache's retrieval index
"""
