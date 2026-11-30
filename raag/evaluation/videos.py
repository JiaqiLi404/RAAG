"""Diagnostic figures and videos of an episode: the top-k retrieval figure and one video per stage.

A memory sample's frames are read from its ``<mem>_raw.mp4`` (the npz holds no RGB).
"""
from __future__ import annotations

import os
import re

import numpy as np


def _f(x):
    return f"{x:.3f}" if isinstance(x, (int, float)) else "-"


def _fl(xs):
    return "[" + " ".join(f"{x:.2f}" for x in xs) + "]" if xs else "[]"


def memory_label(memory_bank, sample, *, compact=False):
    """Human-readable provenance for a retrieved memory sample."""
    path = memory_bank.paths[int(sample)]
    cell = os.path.basename(os.path.dirname(path))
    filename = os.path.basename(path)
    match = re.fullmatch(r"c(\d+)_s(\d+)", cell)
    where = f"scene{int(match.group(2)):02d} obj{int(match.group(1)):02d}" if match else cell
    prefix = f"s{int(sample)}" if compact else f"sample {int(sample)}"
    return f"{prefix} | {where}\n{filename}"


def _read_frame(mp4_path, frame):
    try:
        import imageio.v2 as imageio
        frames = imageio.mimread(mp4_path, memtest=False)
        if not frames:
            return None
        return np.asarray(frames[min(int(frame), len(frames) - 1)])
    except Exception:
        return None


def viz_topk(relobs, query_rgb, memory_bank, idx, out_path, k=5, exclude_sample=None):
    """Save the top-k retrieval figure. Returns the top-k list."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tops = idx.match_topk(relobs, k=k, exclude_sample=exclude_sample)
    n = len(tops) + 1
    fig, axs = plt.subplots(1, n, figsize=(3.2 * n, 3.8))
    if n == 1:
        axs = [axs]
    if query_rgb is not None:
        axs[0].imshow(query_rgb)
    axs[0].set_title("QUERY\n(current obs)", fontsize=9)
    axs[0].axis("off")
    for i, t in enumerate(tops):
        ax = axs[i + 1]
        raw = memory_bank.paths[t["sample"]][:-4] + "_raw.mp4"
        im = _read_frame(raw, t["frame"])
        if im is not None:
            ax.imshow(im)
        c = t["comp"]
        sel = "  ★SELECTED" if i == 0 else ""
        ax.set_title(f"top{i + 1}{sel} | {memory_label(memory_bank, t['sample'])}\n"
                     f"D={t['D']:.2f}  overlap={t['iou']:.2f}\n"
                     f"dxyz={c.get('dxyz', 0):.2f}  elong={c.get('elong', 0):.2f}  orient={c.get('orient', 0):.2f}  "
                     f"h={c.get('height', 0):.2f}  iouCost={c.get('iou', 0):.2f}",
                     fontsize=8, color=("red" if i == 0 else "black"))
        ax.set_xticks([])
        ax.set_yticks([])
        if i == 0:
            for s in ax.spines.values():
                s.set_edgecolor("red")
                s.set_linewidth(4)
        else:
            ax.axis("off")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    stage = "Transport" if getattr(idx, "reference", "obj") == "tgt" else "Localize"
    fig.suptitle(f"{stage} retrieval — top-{k} trajectories (lowest fused D = selected; "
                 f"D = dxyz + iouCost + h + elong + orient)", fontsize=11)
    fig.tight_layout()
    w = getattr(idx, "weights", {})    # actual fused-distance weights of THIS index (localize vs transport)
    fig.text(0.01, 0.01, "D weights:  " + "  ".join(f"{k}={float(w.get(k, 0)):.2f}"
                                                     for k in ("dxyz", "iou", "height", "elong", "orient")),
             fontsize=9, family="monospace", ha="left", va="bottom")
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return tops


def render_guide_video(trace, memory_bank, out_dir, fps=12, out_name="localize.mp4",
                       stage_label="pre-grasp", return_frames=False):
    """Localize / transport video: the current frame beside the memory's endpoint frame, with the step's
    metrics below; also saves <name>_conv.png (errors per step). Returns the video path (and frames)."""
    import io

    import matplotlib
    matplotlib.use("Agg")
    import imageio.v2 as imageio
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    frames, metrics, tgt = trace["frames"], trace["metrics"], trace.get("target")
    mem = None
    if tgt is not None:
        mem = _read_frame(memory_bank.paths[tgt["sample"]][:-4] + "_raw.mp4", tgt["endpoint_frame"])
    H = max(1, (len(frames) - 1) // max(1, len(metrics))) if metrics else 1
    out = []
    for fi, ob in enumerate(frames):
        m = metrics[min(len(metrics) - 1, fi // H)] if metrics else {}
        fig = plt.figure(figsize=(9.2, 5.2))
        a1 = fig.add_axes([0.02, 0.30, 0.46, 0.64])
        a1.imshow(ob)
        a1.axis("off")
        a1.set_title("current obs — VLA guided", fontsize=9)
        a2 = fig.add_axes([0.52, 0.30, 0.46, 0.64])
        if mem is not None:
            a2.imshow(mem)
        a2.axis("off")
        provenance = memory_label(memory_bank, tgt["sample"]) if tgt else "-"
        a2.set_title(f"memory target {stage_label}\n{provenance}", fontsize=9)
        ms, rank, cost, cf = m.get("memsrc"), m.get("rank"), m.get("cost"), m.get("confident")
        if m.get("injected"):
            chunk = f"MEM replay s{ms[0]}.f{ms[1]} (VLA stuck)" if ms else "MEM replay (VLA stuck)"
        elif ms:
            chunk = f"GATE conf={cf:.2f}: mem s{ms[0]}.f{ms[1]} + VLA #{(rank or 0) + 1}"
        else:
            chunk = f"VLA chunk #{(rank or 0) + 1}"
        ci, cc, cfd = m.get("conf_init"), m.get("conf_cur"), m.get("confident")
        # the cost the guide minimizes: e_xyz = e_pos + (orient_w * gate) * e_ang
        e_pos_m = m.get("e_pos", m.get("e_xyz", 0.0))
        e_xyz_m = m.get("e_xyz", 0.0)
        gate = m.get("orient_gate", 0.0)
        ow = float(m.get("orient_w", 0.0))
        w_txt = f"orient_w*gate={ow:.2f}*{gate:.2f}={ow * gate:.3f}"
        lines = [
            f"step {m.get('step', '-'):>3}   e_xyz (combined cost) = {e_xyz_m * 100:4.1f}cm    "
            + ("REACHED" if m.get("reached") else f"[{trace.get('status', '')}]"),
            f"  gripper-obj POSITION  e_pos = {e_pos_m * 100:4.1f}cm   (weight 1.0)",
            f"  gripper-obj ANGLE     e_ang = {m.get('e_orient_deg', 0):4.0f}deg  (weight {w_txt})"
            f"  -> +{(e_xyz_m - e_pos_m) * 100:.1f}cm",
            "action: " + chunk + (f"   cost {cost:.3f}" if cost is not None else ""),
            f"confident = conf_init {ci if ci is not None else float('nan'):.2f} x "
            f"conf_cur {cc if cc is not None else float('nan'):.2f} = "
            f"{cfd if cfd is not None else float('nan'):.2f}    "
            f"[mon e_xy={m.get('e_xy', 0) * 100:.1f} e_z={m.get('e_z', 0) * 100:.1f} "
            f"e_q={np.degrees(m.get('e_q', 0)):.0f}d]",
        ]
        if "mem_open" in m:
            rel = "RELEASE" if m.get("released") else "hold (closed)"
            lines.append(f"release-signal: mem_open={'Y' if m.get('mem_open') else 'n'}  -> {rel}")
        if "grasp_verified" in m:
            gm = m.get("grasp_motion") or {}
            lines.append(
                f"grasp-check: {'VERIFIED' if m.get('grasp_verified') else 'probing/not-grasped'}  "
                f"eef={gm.get('eef_motion', 0) * 100:.1f}cm  obj={gm.get('obj_motion', 0) * 100:.1f}cm  "
                f"drift={gm.get('relative_drift', 0) * 100:.1f}cm"
            )
        fig.text(0.04, 0.02, "\n".join(lines), fontsize=11, family="monospace", va="bottom")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=132)
        plt.close(fig)
        buf.seek(0)
        out.append(imageio.imread(buf))
    vid = os.path.join(out_dir, out_name) if out_name else None
    if vid is not None:
        imageio.mimsave(vid, out, fps=fps)
    if metrics and out_name is not None:
        st = [m["step"] for m in metrics]
        fig = plt.figure(figsize=(5, 3))
        plt.plot(st, [m.get("e_xyz", 0) * 100 for m in metrics], "-o", ms=3, label="e_xyz to r* (cm)")
        plt.plot(st, [m.get("e_z", 0) * 100 for m in metrics], "-s", ms=2, label="e_z (cm)")
        plt.plot(st, [np.degrees(m.get("e_q", 0)) for m in metrics], "-^", ms=3, label="e_q to q* (deg)")
        if any(m.get("orient_gate", 0) > 0 for m in metrics):
            plt.plot(st, [m.get("e_orient_deg", 0) for m in metrics], "-d", ms=3, label="finger-line angle err (deg)")
        for m in metrics:
            if m.get("injected"):
                plt.axvline(m["step"], color="r", alpha=0.15, lw=2)
        plt.xlabel("env step")
        plt.ylabel("error (cm / deg)")
        plt.legend(fontsize=7)
        plt.title("localize_guide convergence")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, out_name.replace(".mp4", "_conv.png")), dpi=100)
        plt.close(fig)
    return (vid, out) if return_frames else vid


def render_grasp_video(trace, memory_bank, out_dir, fps=12, k=5, return_frames=False, out_name="grasp.mp4"):
    """Grasp-stage video: the current frame, the round's top-k memory frames and the plans the soft vote kept,
    with the vote's statistics below. Returns the video path (and frames)."""
    import io

    import matplotlib
    matplotlib.use("Agg")
    import imageio.v2 as imageio
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    frames, metrics, loops = trace["frames"], trace["metrics"], trace.get("loops", [])
    loop_top, loop_kept = [], []                             # pre-read memory frames per loop
    for lp in loops:
        loop_top.append([(_read_frame(memory_bank.paths[t["sample"]][:-4] + "_raw.mp4", t["frame"]), t)
                         for t in lp["topk"][:k]])
        kept = []
        for kp in lp.get("kept", []):
            im = (_read_frame(memory_bank.paths[kp["sample"]][:-4] + "_raw.mp4", kp["frame"])
                  if kp["src"] == "mem" else None)            # VLA survivor -> fill with current obs at render
            kept.append((im, kp))
        loop_kept.append(kept)
    out = []
    for fi, ob in enumerate(frames):
        m = metrics[min(fi, len(metrics) - 1)] if metrics else {}
        li = int(m.get("loop", 0))
        tops = loop_top[min(li, len(loop_top) - 1)] if loop_top else []
        kepts = loop_kept[min(li, len(loop_kept) - 1)] if loop_kept else []
        fig = plt.figure(figsize=(13.6, 7.6))
        a1 = fig.add_axes([0.02, 0.34, 0.30, 0.54])
        a1.imshow(ob)
        a1.axis("off")
        a1.set_title("current obs — grasp", fontsize=9)
        fig.text(0.70, 0.95, "ROW 1: top-5 retrieved memory (this loop)", fontsize=8, ha="center")
        for j, (im, t) in enumerate(tops[:k]):
            ax = fig.add_axes([0.36 + j * 0.122, 0.58, 0.115, 0.32])
            if im is not None:
                ax.imshow(im)
            ax.axis("off")
            ax.set_title(f"top{j + 1} f{t['frame']} | {memory_label(memory_bank, t['sample'], compact=True)}\n"
                         f"e{t['sim_emb']:.2f} "
                         f"p{t['sim_pose']:.2f} h{t.get('sim_height', 0):.2f} r{t.get('sim_rel', 0):.2f}",
                         fontsize=5.5, color=("red" if j == 0 else "black"))
        ag = loops[min(li, len(loops) - 1)]["agg"] if loops else {}
        Wv = ag.get("W", [])
        fig.text(0.62, 0.51, "ROW 2: top-2 by soft-vote weight  (executed = weighted average)",
                 fontsize=8, ha="center")
        for j, (im, kp) in enumerate(kepts):
            ax = fig.add_axes([0.40 + j * 0.17, 0.16, 0.15, 0.30])
            show = ob if kp["src"] == "vla" else im
            if show is not None:
                ax.imshow(show)
            ax.axis("off")
            lbl = ("VLA (current obs)" if kp["src"] == "vla"
                   else f"f{kp['frame']} | {memory_label(memory_bank, kp['sample'], compact=True)}")
            wl = f"  w={Wv[j]:.2f}" if j < len(Wv) else ""
            ax.set_title(f"KEPT {j + 1}{wl}: {lbl}", fontsize=6.5, color="green")
        lines = [
            f"step {m.get('step', '-'):>3}  loop {li}  eef_z={m.get('eef_z', 0) * 100:5.1f}cm  "
            f"grip_open={m.get('grip_open', 0):.3f}  close_cmd={'Y' if m.get('close_cmd') else 'n'}",
            f"soft-vote: pool={ag.get('pool', '-')}  q(mem-consensus)={_f(ag.get('q'))}  "
            f"s_mem={_f(ag.get('s_mem'))}  sigma={_f(ag.get('sigma'))}  "
            f"close(top1)={'Y' if ag.get('top_close') else 'n'}  [{trace.get('status', '')}]",
            f"  top2  W={_fl(ag.get('W'))}  consensus={_fl(ag.get('consensus'))}  base={_fl(ag.get('base'))}",
        ]
        fig.text(0.03, 0.02, "\n".join(lines), fontsize=9.5, family="monospace", va="bottom")
        legend = ("ROW1 score = w_e*e + w_p*p + w_h*h + w_r*r\n"
                  "e=crop-emb cosine   p=gripper orient(180deg-sym)\n"
                  "h=gripper height(descent)   r=obj horiz offset\n"
                  "q=mem agreement(->1 tight)  sigma=consensus width")
        fig.text(0.985, 0.02, legend, fontsize=7.5, family="monospace", va="bottom", ha="right", color="dimgray")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=132)
        plt.close(fig)
        buf.seek(0)
        out.append(imageio.imread(buf))
    vid = os.path.join(out_dir, out_name) if out_name else None
    if vid is not None:
        imageio.mimsave(vid, out, fps=fps)
    return (vid, out) if return_frames else vid


def _concat_videos(frame_lists, out_path, fps=12):
    """Concatenate per-stage frame lists into one video, each frame resized to the largest (W, H)."""
    import imageio.v2 as imageio
    from PIL import Image
    flat = [f for fl in frame_lists for f in (fl or [])]
    if not flat:
        return None
    H = max(f.shape[0] for f in flat)
    W = max(f.shape[1] for f in flat)
    out = []
    for f in flat:
        f = np.asarray(f)[..., :3]
        if f.shape[0] != H or f.shape[1] != W:
            f = np.asarray(Image.fromarray(f).resize((W, H)))
        out.append(f)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    imageio.mimsave(out_path, out, fps=fps)
    return out_path
