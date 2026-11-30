"""The README's example videos. One episode as three panels side by side - the frozen policy's rollout, RAAG's rollout
from the same start, and the memory RAAG recalled - under a title naming the benchmark, the episode and the model;
then a still of what RAAG took from that memory: the gripper's place relative to the object, an arrow from the
object to the gripper on a close-up of the memory's frame and of the episode's frame. Each panel plays at its own
length and holds its last frame, marked with its outcome; the GIF loops.

    # an episode of scripts.eval_retrieval --video (ManiSkill3, FailureBench, SimplerEnv)
    python -m analysis.video_showcase maniskill \\
        --episode outputs/runs/maniskill_25main/viz/raag_official/sample04_Vision_VisionWhole05v1_test_seed4 \\
        --memory-root outputs/memory/maniskill_25main --now "7up can" "unseen texture over the image" \\
        --title "..." --labels "OpenVLA-OFT" "OpenVLA-OFT + RAAG" "Recalled memory" --out docs/assets/examples/x.gif
    # an episode of scripts.eval_libero --video: its frozen and RAAG runs, and the memory episode replayed by
    # raag.envs.libero.bank.replay (outputs/runs/libero/replay/<bank>_<suite>_ep<k>.mp4)
    python -m analysis.video_showcase libero --frozen-run outputs/runs/libero/<frozen>/<tag>/10_plus \\
        --raag-run outputs/runs/libero/<raag>/<tag>/10_plus --scene task913_i00_nominal --bank p2 --at 201 ...

The points come from what the evaluation recorded: the gripper from forward kinematics, the object from RAAG's own
estimate of it, both carried into the picture by the camera the frame was taken with. The episode's close-up shows
the recalled place carried onto this episode's object (the arrow's head) and, where it differs, the gripper itself.
--at (LIBERO) names the step to show: a request RAAG pulled (its recalled row) or a step of the memory's contact (the
memory's endpoint). --stride k keeps every k-th frame; --cut n ends the frozen policy's panel at frame n (after the
stride), e.g. at the suite's step limit when its video runs on to the extended budget.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

_FONTS = ("DejaVuSans.ttf", "Arial.ttf", "arial.ttf", "segoeui.ttf", "LiberationSans-Regular.ttf")
_OUTCOME = {"success": ("success", (46, 160, 67)), "fail": ("failure", (207, 34, 46)), "none": ("", (90, 90, 90))}
_INK, _OBJ, _GRIP = (36, 41, 47), (230, 159, 0), (0, 114, 178)   # text; the object; the gripper and the arrow


def _font(size):
    from PIL import ImageFont
    for name in _FONTS:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def read_video(path, stride=1):
    """The frames of a video (RGB uint8), every ``stride``-th."""
    import cv2
    cap = cv2.VideoCapture(path)
    out, i = [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % stride == 0:
            out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        i += 1
    cap.release()
    if not out:
        raise SystemExit(f"no frames in {path}")
    return out


def _n_frames(path):
    return len(read_video(path)) if os.path.exists(path) else 0


def _fit(img, h):
    from PIL import Image
    im = Image.fromarray(img)
    return im.resize((max(1, round(im.width * h / im.height)), h), Image.LANCZOS)


def _pinhole(K, E):
    """world -> pixel of a pinhole camera (K 3 x 3, E the 3 x 4 world -> camera transform)."""
    K, E = np.asarray(K, float), np.asarray(E, float)

    def proj(p):
        uvw = K @ (E[:, :3] @ np.asarray(p, float) + E[:, 3])
        return float(uvw[0] / uvw[2]), float(uvw[1] / uvw[2])
    return proj


def _libero_camera(M, size=256):
    """world -> pixel of the policy's front picture from a LIBERO camera matrix (4 x 4 at ``size``,
    raag.envs.libero.things.camera_matrix): that picture is the camera's mirrored left to right."""
    M = np.asarray(M, float).reshape(4, 4)

    def proj(p):
        q = M @ np.r_[np.asarray(p, float), 1.0]
        return float(size - 1 - q[0] / q[2]), float(q[1] / q[2])
    return proj


def _arrow(d, a, b, color, width=3, head=9):
    """A line a -> b with a filled head at b."""
    d.line([a, b], fill=color, width=width)
    v = np.subtract(b, a).astype(float)
    n = float(np.linalg.norm(v))
    if n < 1e-6:
        return
    v /= n
    p = np.array([-v[1], v[0]])
    tip = np.asarray(b, float)
    d.polygon([tuple(tip), tuple(tip - head * v + 0.55 * head * p), tuple(tip - head * v - 0.55 * head * p)],
              fill=color)


def _half(frame, pts):
    """Half the side of a square crop that holds the points with room around them."""
    P = np.asarray([p for p in pts if p is not None], float)
    span = float(np.max(np.abs(P - P.mean(0)))) if len(P) > 1 else 0.0
    return max(0.13 * max(frame.shape[:2]), 1.7 * span)


def _closeup(frame, pts, size, half):
    """A square crop of side 2 * ``half`` around the points (object first), padded where it leaves the frame, scaled
    to ``size``; the points in the crop's pixels."""
    from PIL import Image
    c = np.asarray([p for p in pts if p is not None], float).mean(0)
    x0, y0 = c - half
    canvas = Image.new("RGB", (int(2 * half), int(2 * half)), (128, 128, 128))
    canvas.paste(Image.fromarray(frame), (int(-x0), int(-y0)))
    s = size / (2 * half)
    out = canvas.resize((size, size), Image.LANCZOS)
    return out, [None if p is None else ((p[0] - x0) * s, (p[1] - y0) * s) for p in pts]


def card(sides, title, footer, W, H, head=34, foot=30, pad=6):
    """The still: per side (memory, episode) a close-up with the object (dot) and the gripper's place relative to it
    (an arrow from the object to a ring), beside its lines of text."""
    from PIL import Image, ImageDraw
    canvas = Image.new("RGB", (W, H), (250, 250, 250))
    d = ImageDraw.Draw(canvas)
    d.rectangle([0, 0, W, head], fill=_INK)
    d.text((pad + 2, head // 2), title, font=_font(17), fill=(255, 255, 255), anchor="lm")
    block = (W - 3 * pad) // 2
    size = min(H - head - foot - 2 * pad, block - 150)   # (the close-up as tall as the card, text beside it)
    room = block - size - 14
    longest = max((ln for sd in sides for ln in [sd["label"], *sd["lines"]]), key=len)
    fs = next(n for n in range(14, 9, -1) if _font(n).getlength(longest) <= room or n == 10)
    f_head, f_line = _font(fs + 2), _font(fs)
    pts = [[sd["obj"], sd["grip"]] for sd in sides]
    half = max(_half(sd["frame"], p) for sd, p in zip(sides, pts))   # (one zoom: the arrows compare)
    for k, sd in enumerate(sides):
        x = pad + k * (block + pad)
        im, (o, g) = _closeup(sd["frame"], pts[k], size, half)
        canvas.paste(im, (x, head + pad))
        dd = ImageDraw.Draw(canvas)
        off = np.array([x, head + pad])
        oo, gg = tuple(np.add(o, off)), tuple(np.add(g, off))
        _arrow(dd, oo, gg, _GRIP)
        dd.ellipse([oo[0] - 6, oo[1] - 6, oo[0] + 6, oo[1] + 6], fill=_OBJ, outline=(255, 255, 255), width=2)
        dd.ellipse([gg[0] - 8, gg[1] - 8, gg[0] + 8, gg[1] + 8], outline=_GRIP, width=3)
        ty = head + pad + 4
        d.text((x + size + 10, ty), sd["label"], font=f_head, fill=_INK, anchor="lt")
        for i, line in enumerate(sd["lines"]):
            d.text((x + size + 10, ty + fs + 12 + (fs + 6) * i), line, font=f_line, fill=(87, 96, 106), anchor="lt")
    ff = next(n for n in range(14, 9, -1) if _font(n).getlength(footer) <= W - 2 * pad - 4 or n == 10)
    d.text((pad + 2, H - foot // 2 - 2), footer, font=_font(ff), fill=_INK, anchor="lm")
    return canvas


def compose(panels, labels, outcomes, title, height=240, hold=12, marks=None):
    """The GIF's frames: per time step the panels side by side, each under its label; a finished panel holds its
    last frame and shows its outcome. ``marks``: per panel, {frame: text} shown from that frame on for a while."""
    from PIL import Image, ImageDraw
    pad, bar, head = 6, 30, 34
    f_lab, f_head, f_badge = _font(15), _font(17), _font(15)
    first = [_fit(p[0], height) for p in panels]
    W = sum(im.width for im in first) + pad * (len(panels) + 1)
    H = head + height + bar + pad
    T = max(len(p) for p in panels) + hold
    frames = []
    for t in range(T):
        canvas = Image.new("RGB", (W, H), (250, 250, 250))
        d = ImageDraw.Draw(canvas)
        d.rectangle([0, 0, W, head], fill=_INK)
        d.text((pad + 2, head // 2), title, font=f_head, fill=(255, 255, 255), anchor="lm")
        x = pad
        for k, p in enumerate(panels):
            ended = t >= len(p) - 1
            im = _fit(p[min(t, len(p) - 1)], height)
            canvas.paste(im, (x, head))
            text, color = _OUTCOME[outcomes[k]]
            if ended and text:
                d.rectangle([x, head, x + im.width - 1, head + height - 1], outline=color, width=4)
            mark = (marks or [None] * len(panels))[k]
            txt = next((v for f, v in sorted(mark.items()) if f <= t < f + max(hold, 8)), None) if mark else None
            if txt:
                tw = d.textlength(txt, font=f_badge)
                d.rectangle([x + 6, head + 6, x + 14 + tw, head + 28], fill=(255, 255, 255))
                d.text((x + 10, head + 17), txt, font=f_badge, fill=_INK, anchor="lm")
            y = head + height + bar // 2
            d.text((x + 2, y), labels[k], font=f_lab, fill=_INK, anchor="lm")
            if ended and text:   # the outcome as a filled badge (a colour the palette keeps)
                tw = d.textlength(text, font=f_badge)
                x1 = x + im.width - 2
                d.rectangle([x1 - tw - 12, y - 10, x1, y + 10], fill=color)
                d.text((x1 - 6, y), text, font=f_badge, fill=(255, 255, 255), anchor="rm")
            x += im.width + pad
        frames.append(canvas)
    return frames


def save_gif(frames, out, fps, colors=192):
    """The GIF through ffmpeg's two-pass palette (one palette for the clip, only the changed rectangle per frame);
    PIL's encoder where there is no ffmpeg."""
    import shutil
    import subprocess

    from PIL import Image
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        W, H = frames[0].size
        graph = (f"split[a][b];[a]palettegen=max_colors={colors}:stats_mode=full[p];"
                 "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle")
        proc = subprocess.Popen([ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                                 "-r", str(fps), "-i", "-", "-lavfi", graph, "-loop", "0", out], stdin=subprocess.PIPE)
        for f in frames:
            proc.stdin.write(f.convert("RGB").tobytes())
        proc.stdin.close()
        if proc.wait() != 0:
            raise SystemExit("ffmpeg failed")
    else:
        pal = [f.convert("P", palette=Image.ADAPTIVE, colors=colors, dither=Image.NONE) for f in frames]
        pal[0].save(out, save_all=True, append_images=pal[1:], duration=round(1000 / fps), loop=0, optimize=True,
                    disposal=1)
    print(f"[showcase] {len(frames)} frames, {os.path.getsize(out) / 1e6:.1f} MB -> {out}")


def _gap(grip, obj):
    """The gripper's distance from the object (3-D, m in), a line of the still: the drawn arrows can differ in length
    with the gripper's heading and the camera's angle while the relation is the same."""
    return f"gripper–object: {100 * float(np.linalg.norm(np.subtract(grip, obj))):.1f} cm"


def _apart(a, b):
    """How far the episode's object lies from the memory's, on the table (world xy in m; two lines of the still)."""
    return [f"{100 * float(np.hypot(*np.subtract(a[:2], b[:2]))):.0f} cm from the", "memory's object"]


def maniskill_example(episode, memory_root, now, memory_text=None):
    """An eval_retrieval --video folder: the three videos, the memory's recalled frame and both sides of the still
    (the memory's endpoint; the end of the episode's last localization, where the gripper reached the recalled
    place)."""
    mem = [a["localize"] for a in json.load(open(os.path.join(episode, "memory.json"))) if "localize" in a][-1]
    npz = np.load(os.path.join(memory_root, mem["file"]), allow_pickle=True)
    md = json.loads(str(npz["metadata"]))
    proj, z = _pinhole(md["camera_K"], md["camera_E"]), float(md["table_z"])
    raw_mem = os.path.join(memory_root, mem["file"][:-4] + "_raw.mp4")
    ef = int(mem["endpoint_frame"])
    m = json.load(open(os.path.join(episode, "trace.json")))["metrics"][-1]
    raw = read_video(os.path.join(episode, "pipeline_raw_all_attempts.mp4"))
    attempts = json.load(open(os.path.join(episode, "attempts.json")))
    if "frames" in attempts[-1]:          # the last attempt's localization, its last frame
        at = attempts[-1]["frames"]["localize"][1] - 1
    elif len(attempts) == 1:              # (a folder written before the stages' frame spans were kept)
        at = _n_frames(os.path.join(episode, "localize.mp4")) - 1
    else:
        raise SystemExit(f"{episode}: {len(attempts)} attempts and no frame spans in attempts.json")
    name = md.get("source_obj", "").split("_")[1] if "_" in md.get("source_obj", "") else md.get("source_obj", "")
    o_m, g_m = [*npz["obj_ground_xy"][ef], z], npz["eef_pose"][ef][:3]
    o_e, g_e = [*m["obj_ground_xy"], z], m["eef_star_xyz"]
    sides = [{"label": "Memory", "frame": read_video(raw_mem)[ef], "obj": proj(o_m), "grip": proj(g_m),
              "lines": [*(memory_text or [name]), _gap(g_m, o_m)]},
             {"label": "This episode", "frame": raw[at], "obj": proj(o_e), "grip": proj(g_e),
              "lines": [*now, *_apart(o_e, o_m), _gap(g_e, o_e)]}]
    return {"frozen": os.path.join(episode, "base.mp4"), "raag": os.path.join(episode, "pipeline_raw_all_attempts.mp4"),
            "memory": raw_mem, "mark": ef, "sides": sides}


def libero_example(frozen_run, raag_run, scene, bank, at, now, frame_at=None, memory_text=None,
                   replays="outputs/runs/libero/replay", banks="outputs/memory/libero"):
    """An eval_libero --video episode (its record in raag_run) at step ``at``: a request RAAG pulled (its recalled
    row) or a step of the memory's contact (the memory's endpoint); the memory episode replayed by
    raag.envs.libero.bank.replay. ``frame_at``: the episode's picture and target from a later request instead,
    the recalled place carried onto the target as seen there."""
    from raag.envs.libero.tasks import base_suite
    rec = next(r for f in sorted(glob.glob(os.path.join(raag_run, "episodes.shard*.jsonl")))
               for r in map(json.loads, filter(str.strip, open(f, encoding="utf-8"))) if r["scene"] == scene)
    suite, ra = base_suite(rec["suite"]), rec["raag"]
    B = dict(np.load(os.path.join(banks, bank, f"raag_bank_{suite}.npz"), allow_pickle=True))
    row = None
    for mc in ra.get("mc") or []:
        for tr in mc[6]:
            if tr[0] == at and tr[1] in ("go", "open"):   # (cm) the memory's endpoint here, the target (tr[7], tr[8])
                goal, obj = (np.asarray(v, float) / 100 for v in tr[7:9])
                seg = int(mc[2])
                row = int(B["s_end"][seg])
    if row is None:
        t = next(t for t in ra.get("trace") or [] if t.get("t") == at and t.get("op") == 2)
        goal, obj = (np.asarray(t[k], float) for k in ("gp", "o"))
        seg, row = int(t["seg"]), int(t["gr"])
    ep, task = int(B["s_ep"][seg]), int(B["s_task"][seg])
    segs = np.nonzero(np.asarray(B["s_ep"]) == ep)[0]
    lo = int(np.asarray(B["r_aidx"])[np.isin(B["r_seg"], segs)].min())
    step = int(B["r_aidx"][row]) - lo
    replay = os.path.join(replays, f"{bank}_{suite}_ep{ep}")
    info = json.load(open(replay + ".json"))
    nominal = _libero_camera(np.load(os.path.join(banks, bank, "raag_nominal_cams.npz"))[f"{suite}_{task}"])
    cam = _libero_camera(ra["cam0"])
    video = lambda run, tag: os.path.join(run, "videos", f"{scene}__t-1__{tag}.mp4")   # noqa: E731
    mo = np.asarray(B["s_o"][seg], float)
    shown = at
    if frame_at is not None:
        t = next(t for t in ra.get("trace") or [] if t.get("t") == frame_at and "hp" in t)
        o2 = np.asarray(t["o"], float)
        goal, obj, shown = o2 + (goal - obj), o2, frame_at
    sides = [{"label": "Memory", "frame": read_video(replay + ".mp4")[step], "obj": nominal(mo),
              "grip": nominal(B["r_h"][row]),
              "lines": [*(memory_text or ["unperturbed scene", f"initial state {info['init']}"]),
                        _gap(B["r_h"][row], mo)]},
             {"label": "This episode", "frame": read_video(video(raag_run, "S"))[shown], "obj": cam(obj),
              "grip": cam(goal), "lines": [*now, *_apart(obj, mo), _gap(goal, obj)]}]
    return {"frozen": video(frozen_run, "F"), "raag": video(raag_run, "S"), "memory": replay + ".mp4", "mark": step,
            "sides": sides}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="kind", required=True)
    for kind in ("maniskill", "libero"):
        q = sub.add_parser(kind)
        if kind == "maniskill":
            q.add_argument("--episode", required=True, help="a runs/<dataset>/viz/raag_<source>/<episode> folder")
            q.add_argument("--memory-root", required=True, help="outputs/memory/<dataset>")
        else:
            q.add_argument("--frozen-run", required=True, help="the frozen policy's run: <policy>/<tag>/<suite>")
            q.add_argument("--raag-run", required=True, help="RAAG's run of the same episode")
            q.add_argument("--scene", required=True, help="the episode, e.g. task913_i00_nominal")
            q.add_argument("--bank", required=True, help="the memory's folder under outputs/memory/libero")
            q.add_argument("--at", type=int, required=True, help="the step whose recalled place the still shows")
            q.add_argument("--frame-at", type=int, default=None, help="the episode's picture from this later step")
        q.add_argument("--now", nargs="+", default=[], help="the episode's lines in the still (object, scene)")
        q.add_argument("--memory-text", nargs="+", default=None, help="the memory's lines in the still")
        q.add_argument("--title", required=True)
        q.add_argument("--labels", nargs=3, default=["Frozen policy", "+ RAAG", "Recalled memory"])
        q.add_argument("--card-title", default="What RAAG reuses: where the gripper was, relative to the object")
        q.add_argument("--card-footer", default="Orange: the object. Blue arrow: the gripper relative to it, the same "
                                                "relation on both sides, seen from different angles.")
        q.add_argument("--card-seconds", type=float, default=6, help="0: no still (e.g. the object out of view)")
        q.add_argument("--stride", type=int, default=1)
        q.add_argument("--cut", type=int, default=0, help="end the frozen panel at this frame (after the stride)")
        q.add_argument("--height", type=int, default=240)
        q.add_argument("--fps", type=float, default=10)
        q.add_argument("--out", required=True, help="the GIF")
    a = ap.parse_args()
    if a.kind == "maniskill":
        ex = maniskill_example(a.episode, a.memory_root, a.now, a.memory_text)
    else:
        ex = libero_example(a.frozen_run, a.raag_run, a.scene, a.bank, a.at, a.now, a.frame_at, a.memory_text)
    fz, rg, mem = (read_video(ex[k], a.stride) for k in ("frozen", "raag", "memory"))
    if a.cut:
        fz = fz[: a.cut]
    frames = compose([fz, rg, mem], a.labels, ["fail", "success", "none"], a.title, height=a.height,
                     marks=[None, None, {ex["mark"] // a.stride: "recalled"}])
    if a.card_seconds > 0:
        still = card(ex["sides"], a.card_title, a.card_footer, *frames[0].size)
        frames += [still] * round(a.card_seconds * a.fps)
    save_gif(frames, a.out, a.fps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
