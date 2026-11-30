"""What every part of RAAG shares.

    interfaces   RelationalObs (one frame as the method sees it), SceneAdapter, PolicyAdapter
    embodiment   the robot profiles: action layout, gripper sign and widths, finger axis, table height
    geometry     wxyz quaternions, the reference point in the gripper frame, table-plane angles
    image        mask and camera geometry: centroids, projection and back-projection, footprints
"""
