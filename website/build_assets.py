"""The project page's media, built from the local output tree into website/assets/.

Run from the repository root, with numpy, Pillow, OpenCV and ffmpeg (libx264) available:

    python website/build_assets.py

Inputs, all under outputs/: the README's seven example episodes rendered with --video (ManiSkill3, FailureBench and
SimplerEnv under runs/<dataset>/viz/; LIBERO-Plus under runs/libero/, with the recalled memories replayed by
raag.envs.libero.bank.replay), the ManiSkill3 memory bank (memory/maniskill_25main/v1) and the localize retrieval
recorded for the seed-20 episode (its topk_guidance.png).

Outputs: assets/ex/<key>/{frozen,raag,memory}.mp4 with .jpg posters and the two close-ups {mem,now}.jpg;
assets/wall.webp, the memory's episodes at the moment of the grasp; assets/recall/*.jpg; assets/data.js, the
captions, the points drawn over the close-ups and the layout of the wall (window.RAAG_DATA).
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from analysis.video_showcase import _pinhole, libero_example, maniskill_example, read_video  # noqa: E402
from raag import paths  # noqa: E402

OUT = os.path.join(REPO, "website", "assets")
RUNS = os.path.join(paths.path("OUTPUTS"), "runs")
MEM = os.path.join(paths.path("OUTPUTS"), "memory")
FFMPEG = shutil.which("ffmpeg")
NICE = {"plant": "potted plant", "carrot simpler": "carrot", "plate simpler": "plate", "zuchinni": "zucchini"}

VIZ = f"{RUNS}/maniskill_25main/viz"
LIB = f"{RUNS}/libero"
EXAMPLES = [
    dict(key="position", kind="maniskill", bench="ManiSkill3", policy="OpenVLA-OFT", change="Unseen position",
         episode=f"{VIZ}/raag_official/sample20_Execution_Positionv1_test_seed20", memory=f"{MEM}/maniskill_25main",
         now=["pipe", "unseen position"], mem_text=["potted plant", "another scene"],
         frozen="goes to the plate empty-handed", raag="grasps the pipe and places it on the plate",
         recalled="a potted plant, grasped in another scene"),
    dict(key="texture", kind="maniskill", bench="ManiSkill3", policy="OpenVLA-OFT", change="Unseen texture",
         episode=f"{VIZ}/raag_official/sample04_Vision_VisionWhole05v1_test_seed4", memory=f"{MEM}/maniskill_25main",
         now=["7up can", "unseen texture"], mem_text=["ketchup bottle", "training scene"],
         frozen="pushes the can away without picking it up", raag="grasps the can and places it",
         recalled="a ketchup bottle, in one of the training scenes"),
    dict(key="distractor", kind="maniskill", bench="ManiSkill3", policy="OpenVLA-OFT-PPO", change="Two objects",
         episode=f"{VIZ}/raag_official/sample01_Semantic_MultiCarrotv1_test_seed1", memory=f"{MEM}/maniskill_25main",
         now=["onion", "two objects"], mem_text=["hamburger", "another scene"],
         frozen="puts the baguette on the plate", raag="takes the onion, as asked",
         recalled="a hamburger"),
    dict(key="failurebench", kind="maniskill", bench="FailureBench", policy="OpenVLA-OFT-GRPO",
         change="Starts toppled", episode=f"{VIZ}/raag_failure_bench/sample07_Appearance_obj07_fail2_ov12_Appearance",
         memory=f"{MEM}/maniskill_25main", now=["watering can", "toppled"], mem_text=["hamburger", "another scene"],
         frozen="cannot pick the can up", raag="picks the can up and places it", recalled="a hamburger"),
    dict(key="simpler", kind="maniskill", bench="SimplerEnv Bridge", policy="OpenVLA-7B", change="Real-to-sim",
         episode=f"{RUNS}/simpler_bridge/viz/raag_official/sample00_eggplant_basket_PutEggplantInBasketScenev0_all_seed0",
         memory=f"{MEM}/simpler_bridge", now=["eggplant", "this layout"], mem_text=["eggplant", "SpatialVLA"],
         frozen="hovers over the eggplant until time runs out", raag="puts the eggplant in the basket",
         recalled="another model's success, in another layout"),
    dict(key="camera", kind="libero", bench="LIBERO-Plus", policy="π0", change="Camera moved",
         frozen_run=f"{LIB}/ev_shp0F/show/10_plus", raag_run=f"{LIB}/ev_shp0D/show/10_plus",
         scene="task913_i00_nominal", bank="p2", at=201, now=["book", "camera moved"],
         mem_text=["book, π0.5", "original camera"], frozen="drops the book", raag="puts the book in the caddy",
         recalled="another model's success, with the original camera", pair=False),   # (the book is out of view by then)
    dict(key="robot", kind="libero", bench="LIBERO-Plus", policy="OpenVLA-OFT", change="New robot start",
         frozen_run=f"{LIB}/ev_shoftF/show/spatial_plus", raag_run=f"{LIB}/ev_shoftD/show/spatial_plus",
         scene="task466_i00_nominal", bank="p1", at=8, now=["black bowl", "new robot start"],
         mem_text=["black bowl, π0.5", "unperturbed scene"], frozen="leaves the bowl and hovers over the plate",
         raag="grasps the bowl and places it on the plate", recalled="another model's success, from the original start"),
]

# The seed-20 retrieval as recorded in its topk_guidance.png: the five best memories and their fused distance D.
TOPK = [("583084", 1.53), ("793289", 1.60), ("746264", 1.74), ("517414", 2.09), ("122149", 2.10)]


def nice(name: str) -> str:
    name = name.strip()
    return NICE.get(name, name)


def obj_name(source_obj: str) -> str:
    """'012_plant_1' -> 'potted plant'."""
    parts = source_obj.split("_")
    return nice(" ".join(parts[1:-1]) if len(parts) > 2 else source_obj)


def ffmpeg(args):
    subprocess.run([FFMPEG, "-v", "error", "-y", *args], check=True)


def encode(src, out, speed=1.0, cut=0, height=0, fps=0):
    """An H.264 copy of a clip for the web: cut to ``cut`` frames, ``speed`` times faster, ``height`` px tall."""
    vf = []
    if cut:
        vf += [f"trim=end_frame={cut}", "setpts=PTS-STARTPTS"]
    if speed != 1:
        vf.append(f"setpts=PTS/{speed}")
    if height:
        vf.append(f"scale=-2:{height}:flags=lanczos")
    vf.append("format=yuv420p")
    rate = ["-r", str(fps)] if fps else []
    ffmpeg(["-i", src, "-vf", ",".join(vf), *rate, "-an", "-c:v", "libx264", "-preset", "slow", "-crf", "23",
            "-movflags", "+faststart", out])
    frames = read_video(out)
    Image.fromarray(frames[0]).save(out[:-4] + ".jpg", quality=86)
    Image.fromarray(frames[-1]).save(out[:-4] + "_end.jpg", quality=86)
    return len(frames)


def closeups(sides, size=480):
    """The two close-ups of a still at one zoom (as analysis.video_showcase draws them), and the object's and the
    gripper's points in each as fractions of its side."""
    pts = [[sd["obj"], sd["grip"]] for sd in sides]

    def half(frame, P):
        P = np.asarray(P, float)
        span = float(np.max(np.abs(P - P.mean(0))))
        return max(0.13 * max(frame.shape[:2]), 1.7 * span)

    h = max(half(sd["frame"], p) for sd, p in zip(sides, pts))
    out = []
    for sd, P in zip(sides, pts):
        c = np.asarray(P, float).mean(0)
        x0, y0 = c - h
        canvas = Image.new("RGB", (int(2 * h), int(2 * h)), (40, 44, 52))
        canvas.paste(Image.fromarray(sd["frame"]), (int(-x0), int(-y0)))
        im = canvas.resize((size, size), Image.LANCZOS)
        rel = [[round((p[0] - x0) / (2 * h), 4), round((p[1] - y0) / (2 * h), 4)] for p in P]
        out.append((im, {"o": rel[0], "g": rel[1], "lines": sd["lines"]}))
    return out


def example(spec):
    d = os.path.join(OUT, "ex", spec["key"])
    os.makedirs(d, exist_ok=True)
    if spec["kind"] == "maniskill":
        ex = maniskill_example(spec["episode"], spec["memory"], spec["now"], spec["mem_text"])
        opts = dict(speed=1.0)
        cut = 0
        fps_in = 12
    else:
        ex = libero_example(spec["frozen_run"], spec["raag_run"], spec["scene"], spec["bank"], spec["at"],
                            spec["now"], memory_text=spec["mem_text"], replays=f"{LIB}/replay",
                            banks=f"{MEM}/libero")
        rec = next(json.loads(r) for f in sorted(glob.glob(f"{spec['raag_run']}/episodes.shard*.jsonl"))
                   for r in open(f, encoding="utf-8") if r.strip() and json.loads(r)["scene"] == spec["scene"])
        cut = int(rec["limit"])      # the frozen video runs on to the extended budget; the suite's limit ends it
        opts = dict(speed=3.0, height=384, fps=30)
        fps_in = 20
    n = {}
    n["frozen"] = encode(ex["frozen"], f"{d}/frozen.mp4", cut=cut, **opts)
    n["raag"] = encode(ex["raag"], f"{d}/raag.mp4", **opts)
    n["memory"] = encode(ex["memory"], f"{d}/memory.mp4", **opts)
    (mem_im, mem_pts), (now_im, now_pts) = closeups(ex["sides"])
    mem_im.save(f"{d}/mem.jpg", quality=88)
    now_im.save(f"{d}/now.jpg", quality=88)
    fps = opts.get("fps") or fps_in * opts["speed"]
    keep = ("key", "bench", "policy", "change", "frozen", "raag", "recalled")
    pair = {"mem": mem_pts, "now": now_pts} if spec.get("pair", True) else {}
    return {**{k: spec[k] for k in keep}, "frames": n, "fps": fps, **pair}, ex


def method_overlay(spec, ex):
    """The seed-20 episode at its first step: the object, the gripper and the recalled place re-anchored on the
    object (the target), in the RAAG clip's first frame; the memory's object and gripper at its endpoint."""
    ep = spec["episode"]
    mem = [a["localize"] for a in json.load(open(os.path.join(ep, "memory.json"))) if "localize" in a][-1]
    npz = np.load(os.path.join(spec["memory"], mem["file"]), allow_pickle=True)
    md = json.loads(str(npz["metadata"]))
    proj, z = _pinhole(md["camera_K"], md["camera_E"]), float(md["table_z"])
    H, W = md["image_hw"]
    m = json.load(open(os.path.join(ep, "trace.json")))["metrics"]
    ef = int(mem["endpoint_frame"])
    f = lambda p: [round(p[0] / W, 4), round(p[1] / H, 4)]   # noqa: E731
    first, last = m[0], m[-1]
    frame0 = read_video(ex["raag"])[0]
    Image.fromarray(frame0).save(os.path.join(OUT, "recall", "now.jpg"), quality=88)
    Image.fromarray(read_video(ex["memory"])[ef]).save(os.path.join(OUT, "recall", "mem_end.jpg"), quality=88)
    track = [[*f(proj([*o, z])), *f(proj(g[:3])), int(v), *f(proj([*t, z]))]   # per frame: object, gripper,
             for o, g, v, t in zip(npz["obj_ground_xy"], npz["eef_pose"], npz["obj_vis"],  # visible, receptacle
                                   npz["tgt_ground_xy"])]
    return {
        "now": {"o": f(proj([*first["obj_ground_xy"], z])), "g": f(proj(first["eef_xyz"])),
                "t": f(proj(first["eef_star_xyz"])), "t_end": f(proj(last["eef_star_xyz"]))},
        "mem": {"o": f(proj([*npz["obj_ground_xy"][ef], z])), "g": f(proj(npz["eef_pose"][ef][:3])), "ef": ef,
                "close_f": int(npz["close_f"]), "release_f": int(npz["release_f"]), "track": track},
        "gap_cm": round(100 * float(np.linalg.norm(np.subtract(first["eef_xyz"], [*first["obj_ground_xy"], z]))), 1),
    }


def recall_cards(spec):
    """The five panels of the recorded retrieval (topk_guidance.png), cut out, with each memory's object."""
    png = np.asarray(Image.open(os.path.join(spec["episode"], "topk_guidance.png")).convert("RGB")).astype(int)
    H, W, _ = png.shape
    ink = png.min(axis=2) < 250                    # the figure's ground is white; the pictures are not
    band = ink[int(H * 0.4):int(H * 0.75)].mean(0) > 0.5
    runs, x = [], 0
    while x < W:
        if band[x]:
            s = x
            while x < W and band[x]:
                x += 1
            if x - s > 150:
                runs.append((s, x))
        x += 1
    if len(runs) != 6:
        raise SystemExit(f"expected the query and five memories in topk_guidance.png, found {len(runs)} panels")
    cards = []
    for i, (x0, x1) in enumerate(runs):
        rows = ink[:, x0:x1].mean(1) > 0.9         # (a caption line can run over a panel's width)
        lo = int(H * 0.2)
        ys = np.nonzero(rows[lo:int(H * 0.95)])[0] + lo
        y0, y1 = ys.min(), ys.max() + 1
        inset = 9 if i == 1 else 2                 # (the selected memory is framed in red)
        im = Image.fromarray(png[y0 + inset:y1 - inset, x0 + inset:x1 - inset].astype(np.uint8))
        im.save(os.path.join(OUT, "recall", f"cand{i}.jpg"), quality=88)
        cards.append(im.size)
    out = []
    for i, (eid, D) in enumerate(TOPK):
        npz_path = glob.glob(f"{MEM}/maniskill_25main/v1/train/*/mem*_eid{eid}.npz")[0]
        md = json.loads(str(np.load(npz_path, allow_pickle=True)["metadata"]))
        out.append({"name": obj_name(md["source_obj"]), "D": D, "img": f"assets/recall/cand{i + 1}.jpg"})
    return {"query": "assets/recall/cand0.jpg", "cands": out, "sizes": cards}


def wall(tw=128, th=96, cols=30):
    """Every episode of the ManiSkill3 memory at the moment it closed the gripper, as one sprite sheet."""
    import cv2
    files = sorted(glob.glob(f"{MEM}/maniskill_25main/v1/train/*/mem*_raw.mp4"))
    rows = (len(files) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tw, rows * th), (12, 14, 18))
    tiles = []
    for i, f in enumerate(files):
        meta = json.load(open(f[:-8] + ".json"))
        cap = cv2.VideoCapture(f)
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(meta["close_f"]))
        ok, fr = cap.read()
        cap.release()
        if not ok:
            raise SystemExit(f"no frame {meta['close_f']} in {f}")
        im = Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)).resize((tw, th), Image.LANCZOS)
        sheet.paste(im, ((i % cols) * tw, (i // cols) * th))
        ins = meta["instruction"]
        name = ins[4:ins.index(" on ")] if ins.startswith("put ") and " on " in ins else ins
        cell = meta["cell"]
        tiles.append([nice(name), int(cell.split("_s")[1])])
    sheet.save(os.path.join(OUT, "wall.webp"), quality=72, method=6)
    pairs = len({json.load(open(f[:-8] + ".json"))["cell"] for f in files})
    return {"src": "assets/wall.webp", "tw": tw, "th": th, "cols": cols, "rows": rows, "n": len(files),
            "pairs": pairs, "tiles": tiles}


def main() -> int:
    if not FFMPEG:
        raise SystemExit("ffmpeg is not on the path")
    os.makedirs(os.path.join(OUT, "recall"), exist_ok=True)
    data = {"examples": []}
    for spec in EXAMPLES:
        item, ex = example(spec)
        data["examples"].append(item)
        if spec["key"] == "position":
            data["method"] = method_overlay(spec, ex)
            data["recall"] = recall_cards(spec)
        print(f"[page] {spec['key']}: frames {item['frames']}")
    data["wall"] = wall()
    print(f"[page] wall: {data['wall']['n']} episodes over {data['wall']['pairs']} object-scene pairs")
    with open(os.path.join(OUT, "data.js"), "w", encoding="utf-8") as fh:
        fh.write("// Written by website/build_assets.py from the local output tree. Do not edit by hand.\n")
        fh.write("window.RAAG_DATA = " + json.dumps(data, ensure_ascii=False) + ";\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
