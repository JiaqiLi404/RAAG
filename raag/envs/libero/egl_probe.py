"""Print the first MUJOCO_EGL_DEVICE_ID for which robosuite can create and bind an EGL context.

robosuite uses CUDA_VISIBLE_DEVICES as the EGL device index unless MUJOCO_EGL_DEVICE_ID is set,
and on multi-GPU systems the EGL enumeration need not match CUDA's. Each candidate is tried in a fresh
subprocess through robosuite's own ``EGLGLContext`` (the exact code path the simulator uses).
Candidates: the job's CUDA_VISIBLE_DEVICES entries first, then 0..7.  Prints the index or -1.
``--all`` prints every working index among the job's CUDA_VISIBLE_DEVICES entries (space separated;
falls back to the first working index of the full candidate list), to spread rendering over GPUs.
"""

from __future__ import annotations

import os
import subprocess
import sys

_TRY = (
    "from robosuite.renderers.context.egl_context import EGLGLContext\n"
    "ctx = EGLGLContext(max_width=64, max_height=64, device_id=-1)\n"
    "ctx.make_current()\n"
    "print('EGL_OK')\n"
)


def works(c: str, cvd: str) -> bool:
    env = {**os.environ, "PYOPENGL_PLATFORM": "egl", "MUJOCO_GL": "egl", "MUJOCO_EGL_DEVICE_ID": c,
           "CUDA_VISIBLE_DEVICES": f"{cvd},{c}" if cvd else c}
    try:
        r = subprocess.run([sys.executable, "-c", _TRY], capture_output=True, text=True, env=env, timeout=120)
    except subprocess.TimeoutExpired:
        return False
    return "EGL_OK" in r.stdout


def main() -> None:
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    first = [c for c in cvd.split(",") if c.strip().isdigit()]
    if "--all" in sys.argv[1:]:
        ok = [c for c in dict.fromkeys(first) if works(c, cvd)]
        if ok:
            print(" ".join(ok))
            return
    for c in dict.fromkeys(first + [str(i) for i in range(8)]):
        if works(c, cvd):
            print(c)
            return
    print(-1)


if __name__ == "__main__":
    main()
