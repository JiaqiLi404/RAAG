"""Per-episode records and artifacts of the evaluations.

``episode_record`` (numbers only) and ``episode_artifacts`` (also a folder per episode: base.mp4 / pipeline.mp4 /
top-k images / trace jsons / attempts.json / memory.json) return the episode's record. Rendering imports (imageio,
matplotlib) happen inside ``episode_artifacts`` only.
"""
from __future__ import annotations

import json
import os

import numpy as np


def _base(base_ok):
    """The frozen arm's outcome as recorded: None when that arm was not run (--skip-base)."""
    return None if base_ok is None else bool(base_ok)


def _base_tag(base_ok):
    return "-" if base_ok is None else ("S" if base_ok else "F")


def _dump_trace(sdir, trace, base_ok, name="trace.json"):
    tgt = trace.get("target") or {}
    out = {"stage": trace.get("stage", "localize"), "status": trace.get("status"),
           "success": bool(trace.get("success", base_ok)), "base_success": _base(base_ok),
           "target": {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in tgt.items()},
           "metrics": trace.get("metrics", [])}
    with open(os.path.join(sdir, name), "w") as f:
        json.dump(out, f, indent=2)


def _dump_grasp_trace(sdir, gt):
    out = {"stage": "grasp", "status": gt.get("status"), "loops": gt.get("loops", []),
           "metrics": gt.get("metrics", [])}
    with open(os.path.join(sdir, "grasp_trace.json"), "w") as f:
        json.dump(out, f, indent=2)


def _vec(m, key, n=3):
    v = m.get(key) if m else None
    if v is None:
        return None
    a = np.asarray(v, float).reshape(-1)
    return a[:n] if a.size >= n and np.all(np.isfinite(a[:n])) else None


def _dist(a, b, n=2):
    return None if a is None or b is None else round(float(np.linalg.norm(a[:n] - b[:n])), 4)


def _dz(a, b):
    return None if a is None or b is None else round(float(a[2] - b[2]), 4)


def _attempt_diag(att):
    """Where one localize -> grasp -> transport attempt went wrong, from the per-step metrics it recorded. Uses
    the simulator's object / receptacle positions (``sim_*``, never read by control); metres, ``None`` where a
    stage did not run or the scene exposes no simulator pose."""
    tt = att.get("transport") or {}
    if tt.get("stage") == "finish":   # the frozen policy's turn after RAAG's routine (pipeline.policy_finishes)
        return {"finish_after": tt.get("after"), "finish_steps": tt.get("steps"),
                "finish_ok": bool(tt.get("success"))}
    lm = (att.get("localize") or {}).get("metrics") or []
    gm = (att.get("grasp") or {}).get("metrics") or []
    tm = tt.get("metrics") or []
    d = {}
    if lm:
        m = lm[-1]
        d["loc_est"] = _dist(_vec(m, "obj_ground_xy", 2), _vec(m, "sim_obj_xyz"))   # object ground estimate
        d["loc_exec"] = round(float(m["e_xy"]), 4) if m.get("e_xy") is not None else None
    close = next((m for m in gm if m.get("close_cmd") and not m.get("settle")), None)
    if close is not None:
        e, o = _vec(close, "eef_xyz"), _vec(close, "sim_obj_xyz")
        d["g_close_xy"], d["g_close_dz"] = _dist(e, o), _dz(e, o)   # gripper vs object at the close command
    if gm:
        d["g_open_end"] = round(float(gm[-1].get("grip_open", float("nan"))), 4)
    loops = [lp for lp in ((att.get("grasp") or {}).get("loops") or []) if lp.get("kept") is not None]
    if loops and (att.get("grasp") or {}).get("executor") != "policy":
        # memory grasp: the share of its vote rounds whose kept plans include the policy's own proposal
        d["g_vla_kept"] = round(sum(any(k.get("src") == "vla" for k in lp["kept"]) for lp in loops) / len(loops), 3)
    if tm:
        d["t_held0"] = _dist(_vec(tm[0], "eef_xyz"), _vec(tm[0], "sim_obj_xyz"), 3)
        r = next((k for k, m in enumerate(tm) if m.get("released")), None)
        sep = [_dist(_vec(m, "eef_xyz"), _vec(m, "sim_obj_xyz"), 3) for m in (tm[:r] if r is not None else tm)]
        sep = [s for s in sep if s is not None]
        d["t_sep_max"] = max(sep) if sep else None   # largest object-gripper gap while it should be held
        if r is not None:
            m = tm[r]
            o, t, e = _vec(m, "sim_obj_xyz"), _vec(m, "sim_tgt_xyz"), _vec(m, "eef_xyz")
            d["t_rel_step"] = r
            d["t_rel_exec"] = round(float(m["e_xy"]), 4) if m.get("e_xy") is not None else None
            d["t_rel_est"] = _dist(_vec(m, "obj_ground_xy", 2), t)   # target estimate vs the real target
            d["t_rel_objtgt"], d["t_rel_dz"] = _dist(o, t), _dz(o, t)
            d["t_rel_objeef"] = _dist(o, e)
        o, t = _vec(tm[-1], "sim_obj_xyz"), _vec(tm[-1], "sim_tgt_xyz")
        d["t_end_objtgt"], d["t_end_dz"] = _dist(o, t), _dz(o, t)
    return d


def _episode_diag(attempts, trace, gtrace, ttrace):
    """Per-attempt attribution for one episode (diagnostic only; never fails the eval)."""
    try:
        atts = attempts or [{"localize": trace, "grasp": gtrace, "transport": ttrace}]
        return [_attempt_diag(a) for a in atts]
    except Exception as e:   # a diagnostic must not cost an episode
        return [{"error": f"{type(e).__name__}: {str(e)[:80]}"}]


def _outcome(gtrace, ttrace):
    """(grasp status, transport status, transport success) of an episode's final traces."""
    g_status = gtrace.get("status") if gtrace is not None else None
    t_status = ttrace.get("status") if ttrace is not None else None
    t_success = bool(ttrace.get("success", False)) if ttrace is not None else False
    return g_status, t_status, t_success


def _record(i, trace, base_ok, label, tag, gtrace, ttrace, attempts, **extra):
    """One episode's record: its outcome, the localize stage's retrieval and errors, ``extra``, the attempts."""
    m = trace.get("metrics", [])
    tgt = trace.get("target") or {}
    g_status, t_status, t_success = _outcome(gtrace, ttrace)
    rec = {"name": f"sample{i:02d}_{label}_{tag}", "sample": int(tgt.get("sample", -1)),
           "status": trace.get("status"), "base_ok": _base(base_ok),
           "grasp_aligned": bool(tgt.get("grasp_aligned", False)),
           "endpoint_dxy": float(tgt.get("endpoint_dxy", float("inf"))),
           "dist": float(tgt.get("dist", float("inf"))),
           "final_e_xyz": float(m[-1]["e_xyz"]) if m else float("inf"),
           "grasp_status": g_status, "transport_status": t_status, "transport_success": t_success,
           **extra}
    rec["attempts"] = len(attempts or [None])
    rec["diag"] = _episode_diag(attempts, trace, gtrace, ttrace)
    return rec


def episode_record(i, trace, base_ok, label, tag, gtrace=None, ttrace=None, attempts=None):
    """The episode's record, without rendering or files; with the transport's last finite e_xyz and its modes."""
    m = trace.get("metrics", [])
    g_status, t_status, t_success = _outcome(gtrace, ttrace)
    ef = m[-1]["e_xyz"] * 100 if m else float("nan")
    print(f"[guide] sample{i} {label} {tag} base={_base_tag(base_ok)} guide={trace.get('status')} "
          f"grasp={g_status} transport={t_status} succ={t_success} final_e={ef:.1f}cm", flush=True)
    tt_m = ttrace.get("metrics", []) if ttrace is not None else []
    tt_loops = ttrace.get("loops", []) if ttrace is not None else []
    _te = float("inf")
    for _mm in reversed(tt_m):
        _v = _mm.get("e_xyz")
        if _v is not None and float(_v) == float(_v) and abs(float(_v)) < float("inf"):
            _te = float(_v)
            break
    return _record(i, trace, base_ok, label, tag, gtrace, ttrace, attempts, transport_e_xyz=_te,
                   transport_modes=",".join(str(lp.get("mode")) for lp in tt_loops))


def episode_artifacts(i, relobs0, trace, base_frames, base_ok, bank, idx, out_base, label, tag, gtrace=None,
                      ttrace=None, tidx=None, attempts=None):
    """Per-sample folder: base.mp4 (the frozen policy's rollout, when its frames were collected) + localize.mp4 +
    topk.png + trace.json; plus grasp.mp4/grasp_trace.json and transport.mp4/transport_trace.json when those stages
    ran; plus pipeline.mp4 = localize | grasp | transport concatenated into one full video,
    pipeline_raw_all_attempts.mp4 (the same frames without overlays) and memory.json (the memories recalled)."""
    import imageio.v2 as imageio

    from raag.evaluation import videos
    sdir = os.path.join(out_base, f"sample{i:02d}_{label}_{tag}")
    os.makedirs(sdir, exist_ok=True)
    if base_frames:   # (the batched runners render no frozen-policy frames)
        try:
            imageio.mimsave(os.path.join(sdir, "base.mp4"), base_frames, fps=12)
        except Exception as e:
            print(f"  [guide] sample{i} base.mp4 fail: {type(e).__name__}: {str(e)[:120]}", flush=True)
    if attempts:
        try:
            raw = []
            summary = []
            for a in attempts:
                lt, gt, tt = a["localize"], a["grasp"], a["transport"]
                spans = {}   # each stage's frames in pipeline_raw_all_attempts.mp4: [first, end)
                for name, st in (("localize", lt), ("grasp", gt), ("transport", tt)):
                    fr = st.get("frames", []) if st is not None else []
                    spans[name] = [len(raw), len(raw) + len(fr)]
                    raw.extend(fr)
                summary.append({
                    "attempt": int(lt.get("attempt", len(summary) + 1)),
                    "localize": lt.get("status"),
                    "grasp": gt.get("status") if gt is not None else None,
                    "transport": tt.get("status") if tt is not None else None,
                    "grasp_motion": tt.get("grasp_motion") if tt is not None else None,
                    "frames": spans,
                })
            imageio.mimsave(os.path.join(sdir, "pipeline_raw_all_attempts.mp4"), raw, fps=12)
            with open(os.path.join(sdir, "attempts.json"), "w") as f:
                json.dump(summary, f, indent=2)
        except Exception as e:
            print(f"  [retry] sample{i} attempt artifacts fail: {type(e).__name__}: {str(e)[:120]}", flush=True)
    try:
        if trace.get("frames"):   # a start with the gripper closed has no localization frames
            videos.viz_topk(relobs0, trace["frames"][0], bank, idx, os.path.join(sdir, "topk_guidance.png"))
    except Exception as e:
        print(f"  [guide] sample{i} topk_guidance fail: {type(e).__name__}: {str(e)[:120]}", flush=True)
    if ttrace is not None and tidx is not None and ttrace.get("query") is not None:
        try:                                              # transport top-k: object footprint + receptacle d_xyz
            videos.viz_topk(ttrace["query"], ttrace["frames"][0], bank, tidx,
                                  os.path.join(sdir, "topk_transport.png"))
        except Exception as e:
            print(f"  [transport] sample{i} topk_transport fail: {type(e).__name__}: {str(e)[:120]}", flush=True)
    loc_frames = grasp_frames = trans_frames = None
    try:
        _, loc_frames = videos.render_guide_video(trace, bank, sdir, return_frames=True)
    except Exception as e:
        print(f"  [guide] sample{i} render fail: {type(e).__name__}: {str(e)[:120]}", flush=True)
    _dump_trace(sdir, trace, base_ok)
    m = trace["metrics"]
    e0 = m[0]["e_xyz"] * 100 if m else float("nan")
    ef = m[-1]["e_xyz"] * 100 if m else float("nan")
    eq = np.degrees(m[-1].get("e_q", 0)) if m else float("nan")
    ninj = sum(int(x.get("injected", False)) for x in m)
    print(f"[guide] sample{i} {label} {tag} base={_base_tag(base_ok)} guide={trace.get('status')} "
          f"env_steps={len(trace['frames']) - 1} e_xyz {e0:.1f}->{ef:.1f}cm e_q={eq:.0f}d inject={ninj}/{len(m)} -> {sdir}",
          flush=True)
    g_status = None
    if gtrace is not None:
        try:
            _, grasp_frames = videos.render_grasp_video(gtrace, bank, sdir, return_frames=True)
        except Exception as e:
            print(f"  [grasp] sample{i} render fail: {type(e).__name__}: {str(e)[:120]}", flush=True)
        _dump_grasp_trace(sdir, gtrace)
        g_status = gtrace.get("status")
        gm = gtrace.get("metrics", []) or [{}]
        print(f"[grasp] sample{i} {tag} status={g_status} loops={len(gtrace.get('loops', []))} "
              f"steps={len(gtrace['frames']) - 1} "
              f"grip_open {gm[0].get('grip_open', 0):.3f}->{gm[-1].get('grip_open', 0):.3f} "
              f"eef_z {gm[0].get('eef_z', 0) * 100:.1f}->{gm[-1].get('eef_z', 0) * 100:.1f}cm", flush=True)
    t_status, t_success = None, False
    if ttrace is not None:
        try:
            _, trans_frames = videos.render_guide_video(ttrace, bank, sdir, out_name="transport.mp4",
                                                              stage_label="pre-place", return_frames=True)
        except Exception as e:
            print(f"  [transport] sample{i} render fail: {type(e).__name__}: {str(e)[:120]}", flush=True)
        _dump_trace(sdir, ttrace, base_ok, name="transport_trace.json")
        t_status = ttrace.get("status")
        t_success = bool(ttrace.get("success", False))
        tm = ttrace.get("metrics", []) or [{}]
        print(f"[transport] sample{i} {tag} status={t_status} success={t_success} "
              f"env_steps={len(ttrace['frames']) - 1} "
              f"e_xyz {tm[0].get('e_xyz', 0) * 100:.1f}->{tm[-1].get('e_xyz', 0) * 100:.1f}cm", flush=True)
    # pipeline.mp4: every attempt (localize | grasp | transport, with overlays) in order. Earlier attempts are
    # rendered here as frames only; the last reuses the frames rendered above. When the policy finished the
    # episode, the last attempt is its turn alone, so only its frames follow the earlier attempts.
    pipe_lists = []
    finish_tail = bool(attempts) and ((attempts[-1].get("transport") or {}).get("stage") == "finish")
    for a in (attempts or [])[:-1]:
        lt, gt, tt = a.get("localize"), a.get("grasp"), a.get("transport")
        try:
            if lt is not None and lt.get("frames"):
                pipe_lists.append(videos.render_guide_video(lt, bank, sdir, out_name=None,
                                                                  return_frames=True)[1])
            if gt is not None and gt.get("frames"):
                pipe_lists.append(videos.render_grasp_video(gt, bank, sdir, out_name=None,
                                                                  return_frames=True)[1])
            if tt is not None and tt.get("frames"):
                pipe_lists.append(videos.render_guide_video(tt, bank, sdir, out_name=None,
                                                                  stage_label="pre-place", return_frames=True)[1])
        except Exception as e:
            print(f"  [pipeline] sample{i} retry-attempt render fail: {type(e).__name__}: {str(e)[:120]}", flush=True)
    if finish_tail:
        pipe_lists.append(trans_frames)
    else:
        pipe_lists.extend([loc_frames, grasp_frames, trans_frames])
    if any(pipe_lists):
        try:
            videos._concat_videos(pipe_lists, os.path.join(sdir, "pipeline.mp4"))
        except Exception as e:
            print(f"  [pipeline] sample{i} concat fail: {type(e).__name__}: {str(e)[:120]}", flush=True)
    _dump_memories(sdir, attempts or [{"localize": trace, "grasp": gtrace, "transport": ttrace}], bank)
    return _record(i, trace, base_ok, label, tag, gtrace, ttrace, attempts)


def _dump_memories(sdir, attempts, bank):
    """memory.json: per attempt, the memory sample each guided stage recalled (its file, relative to the memory
    root, and the endpoint frame), so a figure can show the memory beside the episode."""
    from raag import paths
    root = os.path.abspath(paths.memory_root())
    out = []
    for a in attempts:
        row = {}
        for stage in ("localize", "transport"):
            tgt = (a.get(stage) or {}).get("target") or {}
            s, f = tgt.get("sample"), tgt.get("endpoint_frame")
            if s is None or not 0 <= int(s) < len(bank.paths):
                continue
            p = os.path.abspath(bank.paths[int(s)])
            row[stage] = {"sample": int(s), "file": os.path.relpath(p, root) if p.startswith(root + os.sep) else p,
                          "endpoint_frame": int(f) if f is not None else -1}
        out.append(row)
    try:
        with open(os.path.join(sdir, "memory.json"), "w") as f:
            json.dump(out, f, indent=2)
    except OSError as e:
        print(f"  [memory] {sdir}: memory.json fail: {e}", flush=True)
