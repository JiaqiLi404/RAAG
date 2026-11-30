"""Memory collector: roll a frozen PolicyAdapter on a SceneAdapter and keep its clean successes as memory.

A success is kept when the task succeeded and the gripper was then opened (or, where allowed, the success
itself ended the episode), the gripper closed exactly once, and the fingers physically closed onto something.
Per kept success it writes (under <out>/<tag>/<split>/<cell>/):
  memN_eidX.npz        the memory the method reads (no object 3D) + soft phase (alpha/w_topk/dxy/close_f/release_f)
  memN_eidX.mp4        annotation overlay with the soft-phase border colour (blue->yellow->green->grey)
  memN_eidX_phases.png 6-frame montage
  memN_eidX.json       summary
  memN_eidX_debug.npz  the simulator's object / receptacle positions (diagnosis only)
  memN_eidX_raw.mp4    raw RGB frames
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np

import raag.core.image as IU
from raag.memory.phases import frame_color, n_close_onsets, physical_grasp, soft_phase


def _overlay(o):
    img = o.rgb.copy()
    if o.obj_mask is not None and o.obj_mask.any():
        img[IU.outline(o.obj_mask)] = (255, 0, 0)
    if o.tgt_mask is not None and o.tgt_mask.any():
        img[IU.outline(o.tgt_mask)] = (0, 180, 180)
    H, W = img.shape[:2]
    if o.obj_vis:
        IU.stamp(img, o.obj_center[0] * W, o.obj_center[1] * H, (0, 255, 0))
    if o.tgt_vis:
        IU.stamp(img, o.tgt_center[0] * W, o.tgt_center[1] * H, (0, 255, 255))
    if np.isfinite(o.grip_uv).all():
        IU.stamp(img, o.grip_uv[0] * W, o.grip_uv[1] * H, (0, 0, 255))
    return img


def _stack(obs_list, attr):
    return np.stack([getattr(o, attr) for o in obs_list])


def _col(obs_list, attr):
    return np.array([getattr(o, attr) for o in obs_list])


def _save(cell_dir, idx, eid, cell_key, scene, policy, obs_list, overlays, acts, bnds, chunks, ph, fps,
          masks=None, crops=None, embs=None, env_i=0):
    import imageio
    os.makedirs(cell_dir, exist_ok=True)
    tag = f"mem{idx}_eid{eid}"
    n = len(obs_list)

    def _ground(attr):
        return np.stack([(getattr(o, attr) if getattr(o, attr) is not None else [np.nan, np.nan])
                         for o in obs_list]).astype(np.float32)

    raw_obj_g, raw_tgt_g = _ground("obj_ground_xy"), _ground("tgt_ground_xy")
    raw_obj_phi = _stack(obs_list, "obj_phi").astype(np.uint8)
    raw_obj_bbox = _stack(obs_list, "obj_bbox").astype(np.float32)
    raw_obj_theta = _col(obs_list, "obj_table_theta").astype(np.float32)   # object long-axis angle (table plane)
    raw_obj_elong = _col(obs_list, "obj_elong").astype(np.float32)
    if masks:   # occlusion-aware ground points and object contour: frames the gripper touches carry the last clean one
        osrc, tsrc = IU.occlusion_clean_src(masks, raw_obj_g, raw_tgt_g)
        clean_obj_g = IU.gather_clean(raw_obj_g, osrc)
        clean_obj_g[osrc < 0] = np.nan
        clean_tgt_g = IU.gather_clean(raw_tgt_g, tsrc)
        clean_tgt_g[tsrc < 0] = np.nan
        clean_obj_phi = IU.gather_clean(raw_obj_phi, osrc)        # the contour from the same frames as the position
        clean_obj_bbox = IU.gather_clean(raw_obj_bbox, osrc)
        clean_obj_theta = IU.gather_clean(raw_obj_theta, osrc)
        clean_obj_theta[osrc < 0] = np.nan
        clean_obj_elong = IU.gather_clean(raw_obj_elong, osrc)
        clean_obj_elong[osrc < 0] = 0.0
    else:
        clean_obj_g, clean_tgt_g = raw_obj_g, raw_tgt_g
        clean_obj_phi, clean_obj_bbox = raw_obj_phi, raw_obj_bbox
        clean_obj_theta, clean_obj_elong = raw_obj_theta, raw_obj_elong

    # --- the memory the method reads (no object 3D) ---
    np.savez(
        os.path.join(cell_dir, tag + ".npz"),
        obj_center=_stack(obs_list, "obj_center").astype(np.float32), obj_area=_col(obs_list, "obj_area").astype(np.float32),
        obj_bbox=clean_obj_bbox, obj_theta=_col(obs_list, "obj_theta").astype(np.float32),
        obj_phi=clean_obj_phi, obj_vis=_col(obs_list, "obj_vis").astype(np.uint8),
        tgt_center=_stack(obs_list, "tgt_center").astype(np.float32), tgt_area=_col(obs_list, "tgt_area").astype(np.float32),
        tgt_bbox=_stack(obs_list, "tgt_bbox").astype(np.float32), tgt_theta=_col(obs_list, "tgt_theta").astype(np.float32),
        tgt_phi=_stack(obs_list, "tgt_phi").astype(np.uint8), tgt_vis=_col(obs_list, "tgt_vis").astype(np.uint8),
        grip_uv=_stack(obs_list, "grip_uv").astype(np.float32), eef_pose=_stack(obs_list, "eef_pose").astype(np.float32),
        grip_open=_col(obs_list, "grip_open").astype(np.float32),
        obj_ground_xy=clean_obj_g, tgt_ground_xy=clean_tgt_g,
        obj_table_theta=clean_obj_theta, obj_elong=clean_obj_elong,
        obj_ground_xy_raw=raw_obj_g, tgt_ground_xy_raw=raw_tgt_g,
        obj_phi_raw=raw_obj_phi, obj_bbox_raw=raw_obj_bbox,
        actions=np.stack(acts).astype(np.float32) if acts else np.zeros((0, scene.action_dim), np.float32),
        chunk_boundary=np.asarray(bnds, bool),
        chunks=np.stack(chunks).astype(np.float32) if chunks else np.zeros((0, policy.chunk_len, scene.action_dim), np.float32),
        alpha=ph["alpha"], w_topk=ph["w_topk"], dxy=ph["dxy"],
        close_f=ph["close_f"], release_f=ph["release_f"],
        episode_id=int(eid), cell_key=json.dumps(list(cell_key) if isinstance(cell_key, (tuple, list)) else [cell_key]),
        instruction=str(scene.instruction(env_i)), scene=scene.name, policy=policy.name, source="policy-success",
        metadata=json.dumps(scene.metadata(env_i), default=str, sort_keys=True),
    )

    # --- soft-phase coloured video + montage ---
    frames = [IU.border(overlays[f], frame_color(f, ph)) for f in range(n)]
    imageio.mimsave(os.path.join(cell_dir, tag + ".mp4"), frames, fps=fps)
    mi = np.linspace(0, n - 1, min(6, n)).round().astype(int)
    imageio.imwrite(os.path.join(cell_dir, tag + "_phases.png"),
                    np.concatenate([IU.border(overlays[i], frame_color(i, ph)) for i in mi], axis=1))

    # --- the simulator's positions (diagnosis only) and the raw frames ---
    has_xyz = n > 0 and obs_list[0].sim_obj_xyz is not None
    if has_xyz:
        oxyz = _stack(obs_list, "sim_obj_xyz").astype(np.float32)
        priv_dxy = np.linalg.norm(oxyz[:, :2] - _stack(obs_list, "eef_pose")[:, :2], axis=1).astype(np.float32)
        np.savez(os.path.join(cell_dir, tag + "_debug.npz"),
                 obj_xyz=oxyz, tgt_xyz=_stack(obs_list, "sim_tgt_xyz").astype(np.float32),
                 priv_dxy=priv_dxy, episode_id=int(eid))
    imageio.mimsave(os.path.join(cell_dir, tag + "_raw.mp4"), [o.rgb for o in obs_list], fps=fps)

    # --- grasp-stage observation: per-frame mask (object 1 / receptacle 2 / gripper 3), the gripper-centred
    #     object + gripper crop and its policy embedding (the grasp stage reads these) ---
    if masks:
        np.savez_compressed(os.path.join(cell_dir, tag + "_mask.npz"), mask=np.stack(masks).astype(np.uint8))
    if crops:
        np.savez_compressed(os.path.join(cell_dir, tag + "_crop.npz"), crop=np.stack(crops).astype(np.uint8))
    if embs is not None and len(embs):
        np.save(os.path.join(cell_dir, tag + "_emb.npy"), np.asarray(embs, np.float32))
    # quick-look crop montage: 6 evenly-sampled frames [raw | colored-mask | gripper-crop] in ONE png
    if crops and masks:
        def _cmask(m):
            o = np.zeros((*m.shape, 3), np.uint8)
            o[m == 1] = (0, 230, 0)
            o[m == 2] = (40, 80, 255)
            o[m == 3] = (255, 40, 40)  # obj/plate/gripper
            return o
        Hc, box = masks[0].shape[0], crops[0].shape[0]
        sel = np.linspace(0, n - 1, min(6, n)).round().astype(int)
        mrows = []
        for i in sel:
            pad = np.zeros((Hc, box, 3), np.uint8)
            pad[:min(box, Hc)] = crops[i][:min(box, Hc)]
            mrows.append(np.concatenate([obs_list[i].rgb, _cmask(masks[i]), pad], axis=1))
        imageio.imwrite(os.path.join(cell_dir, tag + "_crops.png"), np.concatenate(mrows, axis=0))

    with open(os.path.join(cell_dir, tag + ".json"), "w") as f:
        json.dump({"episode_id": int(eid), "cell": scene.cell_dirname(cell_key),
                   "instruction": str(scene.instruction(env_i)),
                   "n_frames": n, "close_f": ph["close_f"], "release_f": ph["release_f"],
                   "scene": scene.name, "policy": policy.name}, f, indent=2)
    print(f"[mem]   {tag}: {n}f  close={ph['close_f']} release={ph['release_f']}", flush=True)


def _keep(cell_dir, idx, eid, cell_key, scene, policy, obs_list, overlays, acts, bnds, chunks, fps, masks, crops,
          env_i=0):
    """Save a finished success as memory ``idx`` of its cell if it closed the gripper exactly once and the fingers
    closed onto something; the un-executed tail of its last chunk is set to NaN. Returns whether it was saved."""
    nco = n_close_onsets(acts, policy.is_close_cmd)
    if nco != 1:
        print(f"[mem]   eid{eid}: rejected ({nco} gripper-close onsets)", flush=True)
        return False
    if chunks:
        ex_last = len(acts) - policy.chunk_len * (len(chunks) - 1)
        if 0 <= ex_last < policy.chunk_len:
            chunks[-1] = chunks[-1].copy()
            chunks[-1][ex_last:] = np.nan
    ph = soft_phase(obs_list, acts, policy.is_close_cmd)
    gok, gdrop, gpost = physical_grasp(obs_list, ph["close_f"])
    if not gok:   # the fingers never closed onto anything (a push or an empty-fist success)
        print(f"[mem]   eid{eid}: rejected (no physical grasp: drop={gdrop:.2f} post={gpost:.2f})", flush=True)
        return False
    embs = (policy.encode_crops(np.stack(crops)) if crops and hasattr(policy, "encode_crops") else None)
    _save(cell_dir, idx, eid, cell_key, scene, policy, obs_list, overlays, acts, bnds, chunks, ph, fps,
          masks=masks, crops=crops, embs=embs, env_i=env_i)
    return True


def collect(scene, policy, *, split, tag, n_per_cell, n_pos, max_cells, max_steps, seed, out_root, fps=12,
            shard=None, accept_terminal_success=False):
    """Collect up to ``n_per_cell`` memories per cell of the scene's episode grid (resumable: episodes already
    collected are skipped). A success counts once the gripper is opened after it; with ``accept_terminal_success``
    (environments whose episode ends at the success, e.g. SIMPLER's stacking task) also when the episode ends there
    (release_f stays n). A timeout without release is rejected either way."""
    scene.make()
    policy.load()
    print(f"[mem] scene={scene.name} policy={policy.name} split={split} -> {out_root}/{tag}/{split}", flush=True)
    grid = scene.episode_grid(split, n_pos)
    if max_cells:
        grid = grid[:max_cells]
    if shard:   # "r/n": this worker takes cells r, r+n, r+2n, ... (disjoint across workers, resume-safe)
        r, n = (int(x) for x in shard.split("/"))
        grid = grid[r::n]
        print(f"[mem] shard {r}/{n}: {len(grid)} cells", flush=True)
    print(f"[mem] {len(grid)} cells x up to {n_pos} tries; target {n_per_cell}/cell", flush=True)
    if getattr(scene, "num_envs", 1) > 1:
        return _collect_batched(scene, policy, grid=grid, split=split, tag=tag, n_per_cell=n_per_cell,
                                max_steps=max_steps, seed=seed, out_root=out_root, fps=fps,
                                accept_terminal_success=accept_terminal_success)
    grand = 0
    for ci, (cell_key, eids) in enumerate(grid):
        cell_dir = os.path.join(out_root, tag, split, scene.cell_dirname(cell_key))
        got = len(glob.glob(os.path.join(cell_dir, "mem*.json")))   # one .json per sample (no _suffix collisions)
        if got >= n_per_cell:
            print(f"[mem] cell {ci + 1}/{len(grid)} {scene.cell_dirname(cell_key)}: have {got} (skip)", flush=True)
            continue
        tries = 0
        for eid in eids:
            if got >= n_per_cell:
                break
            if glob.glob(os.path.join(cell_dir, f"mem*_eid{eid}.json")):
                continue   # resume: this episode already collected -> do NOT duplicate it
            tries += 1
            obs = scene.reset(eid, seed + eid, split)
            policy.on_reset(scene.instruction())
            obs_list, overlays, acts, bnds, chunks = [], [], [], [], []
            has_crop = hasattr(scene, "frame_obs")
            masks, crops = [], []
            o0 = scene.annotate(obs)
            obs_list.append(o0)
            overlays.append(_overlay(o0))
            if has_crop:
                m0, cr0 = scene.frame_obs(obs)
                masks.append(m0)
                crops.append(cr0)
            steps, ok, released, done = 0, False, False, False
            while steps < max_steps and not done:
                chunk = policy.predict_chunk(scene.policy_input(obs))
                chunks.append(chunk)
                for c in range(len(chunk)):
                    obs = scene.step(chunk[c])
                    steps += 1
                    acts.append(np.asarray(chunk[c], np.float32))
                    bnds.append(c == 0)
                    oc = scene.annotate(obs)
                    obs_list.append(oc)
                    overlays.append(_overlay(oc))
                    if has_crop:
                        mc, crc = scene.frame_obs(obs)
                        masks.append(mc)
                        crops.append(crc)
                    if scene.success():
                        ok = True
                    if ok and not policy.is_close_cmd(chunk[c]):   # gripper-OPEN command AFTER success = release
                        released = True
                    if (ok and released) or scene.terminated() or steps >= max_steps:   # stop only after release
                        done = True
                        break
            if not (ok and (released or (accept_terminal_success and scene.terminated()))):
                continue
            if not _keep(cell_dir, got, eid, cell_key, scene, policy, obs_list, overlays, acts, bnds, chunks, fps,
                         masks, crops):
                continue
            got += 1
            grand += 1
        print(f"[mem] cell {ci + 1}/{len(grid)} {scene.cell_dirname(cell_key)}: {got} ok in {tries} tries "
              f"(running {grand})", flush=True)
    print(f"[mem] DONE: {grand} memories -> {out_root}/{tag}/{split}", flush=True)
    return grand


def _collect_batched(scene, policy, *, grid, split, tag, n_per_cell, max_steps, seed, out_root, fps,
                     accept_terminal_success=False):
    """The collector over a batched scene (num_envs > 1): rollouts run in lock-step, one (cell, episode) work
    item per environment, with the same acceptance rules and files as the single-environment path. Padding
    slots replay a duplicate episode and are never saved."""
    N = scene.num_envs
    has_crop = hasattr(scene, "frame_obs")
    cells = []
    for cell_key, eids in grid:
        cell_dir = os.path.join(out_root, tag, split, scene.cell_dirname(cell_key))
        got = len(glob.glob(os.path.join(cell_dir, "mem*.json")))
        pend = [e for e in eids if not glob.glob(os.path.join(cell_dir, f"mem*_eid{e}.json"))]
        cells.append({"key": cell_key, "dir": cell_dir, "got": got, "eids": pend})
    grand = wave_n = 0
    while True:
        wave = []   # one (cell, eid) work item per env slot
        for c in cells:
            need = n_per_cell - c["got"]
            while need > 0 and c["eids"] and len(wave) < N:
                wave.append((c, c["eids"].pop(0)))
                need -= 1
            if len(wave) == N:
                break
        if not wave:
            break
        n_real = len(wave)
        while len(wave) < N:                       # pad: rolled for batch shape only, never saved
            wave.append((None, wave[len(wave) % n_real][1]))
        wave_n += 1
        eids = [int(e) for _, e in wave]
        obs = scene.reset_batch(eids, [seed + e for e in eids], split)
        policy.on_reset(scene.instruction())
        bufs = []
        for i in range(N):
            o0 = scene.annotate(obs, i)
            b = {"obs": [o0], "ov": [_overlay(o0)], "acts": [], "bnds": [], "chunks": [], "masks": [], "crops": []}
            if has_crop:
                m0, cr0 = scene.frame_obs(obs, i=i)
                b["masks"].append(m0)
                b["crops"].append(cr0)
            bufs.append(b)
        ok, released, done = [False] * N, [False] * N, [False] * N
        term = [False] * N   # env terminated (terminal-success acceptance needs it per slot)
        steps = 0
        while steps < max_steps and not all(done):
            chunks = policy.predict_chunk_batch(scene.policy_input(obs))   # [N, chunk_len, 7]
            for i in range(N):
                if not done[i]:
                    bufs[i]["chunks"].append(chunks[i])
            for c in range(chunks.shape[1]):
                obs = scene.step_batch(chunks[:, c])
                steps += 1
                sv = scene.success_vec()
                tv = scene.terminated_vec()
                for i in range(N):
                    if done[i]:
                        continue
                    b = bufs[i]
                    b["acts"].append(np.asarray(chunks[i, c], np.float32))
                    b["bnds"].append(c == 0)
                    oc = scene.annotate(obs, i)
                    b["obs"].append(oc)
                    b["ov"].append(_overlay(oc))
                    if has_crop:
                        mc, crc = scene.frame_obs(obs, i=i)
                        b["masks"].append(mc)
                        b["crops"].append(crc)
                    if sv[i]:
                        ok[i] = True
                    if ok[i] and not policy.is_close_cmd(chunks[i, c]):   # gripper-OPEN after success = release
                        released[i] = True
                    if tv[i]:
                        term[i] = True
                    if (ok[i] and released[i]) or tv[i] or steps >= max_steps:
                        done[i] = True
                if all(done):
                    break
        saved_wave = 0
        for i in range(N):
            cell, eid = wave[i]
            clean_end = released[i] or (accept_terminal_success and term[i])
            if cell is None or not (ok[i] and clean_end) or cell["got"] >= n_per_cell:
                continue
            b = bufs[i]
            if not _keep(cell["dir"], cell["got"], eid, cell["key"], scene, policy, b["obs"], b["ov"], b["acts"],
                         b["bnds"], b["chunks"], fps, b["masks"], b["crops"], env_i=i):
                continue
            cell["got"] += 1
            grand += 1
            saved_wave += 1
        n_done = sum(1 for c in cells if c["got"] >= n_per_cell or not c["eids"])
        print(f"[mem] wave {wave_n} ({n_real} items): {saved_wave} saved (total {grand}); "
              f"cells finished {n_done}/{len(cells)}", flush=True)
    print(f"[mem] DONE: {grand} memories -> {out_root}/{tag}/{split}", flush=True)
    return grand
