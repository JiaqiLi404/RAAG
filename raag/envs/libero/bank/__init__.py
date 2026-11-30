"""RAAG's memory and its side files, from episodes recorded with ``scripts.eval_libero --raag-record``; each runs as
``python -m raag.envs.libero.bank.<name> <command>``.

    build    the memory banks (raag_bank_<suite>.npz): build from a record, subset to a size, merge another bank's tasks
    cameras  calib=auto / stale_pose's side files: the nominal front cameras (raag_nominal_cams.npz, beside a bank) and
             the robot's parts as anchors (robot_anchors.npz)
    sam3     the memory under SAM 3 perception: candidates, the memory's looks (sam3looks.pkl, seg=sam3look), relabel
    replay   a memory episode carried out again from its actions and rendered, checked against the memory's hand
"""
