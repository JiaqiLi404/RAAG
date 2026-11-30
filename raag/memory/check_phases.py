"""QC over collected relational-memory samples: flag any sample whose phase structure is anomalous,
so a human only needs to watch the flagged videos.

Two flag sources:
  HARD rules   — NO_CLOSE / NO_RELEASE (a phase is missing), NEVER_ALIGNED (localize never reached
                 alpha>=0.9 -> back-projection / annotation likely failed), OBJ_INVIS / TGT_INVIS
                 (object/plate unsegmented too often), BAD_ORDER (close<=release violated),
                 CLOSE_BEFORE_ALIGN.
  OUTLIER      — per-metric robust z-score (|x-median|/MAD > THR) over the whole population, on phase
                 lengths (localize/grasp/transport), total length, and d_xy at close. Catches "this
                 sample's <phase> is far longer/shorter than typical".

  python -m raag.memory.check_phases [--tag v1] [--split train] [--thr 3.5]
"""
from __future__ import annotations

import argparse
import os

import numpy as np

import raag.envs.maniskill.grid as L


def _metrics(d):
    alpha = np.asarray(d["alpha"], float)
    dxy = np.asarray(d["dxy"], float)
    n = len(alpha)
    close_f, release_f = int(d["close_f"]), int(d["release_f"])
    aligned = alpha >= 0.9
    align_f = int(np.argmax(aligned)) if aligned.any() else -1
    pre = alpha[:close_f] if close_f > 0 else alpha
    return {
        "n": n, "close_f": close_f, "release_f": release_f, "align_f": align_f,
        "loc_len": float(align_f if align_f >= 0 else n),
        "grasp_len": float(close_f - align_f if (align_f >= 0 and close_f >= align_f) else 0),
        "trans_len": float(min(release_f, n) - close_f),
        "max_alpha_pre": float(pre.max()) if len(pre) else 0.0,
        "obj_vis": float(np.asarray(d["obj_vis"]).mean()),
        "tgt_vis": float(np.asarray(d["tgt_vis"]).mean()),
        "dxy_close": float(dxy[min(close_f, n - 1)]) if n else -1.0,
    }


def _hard_flags(m):
    f = []
    if m["close_f"] >= m["n"]:
        f.append("NO_CLOSE")
    if m["release_f"] >= m["n"]:
        f.append("NO_RELEASE")
    if m["max_alpha_pre"] < 0.8:
        f.append("NEVER_ALIGNED")
    if m["obj_vis"] < 0.7:
        f.append("OBJ_INVIS")
    if m["tgt_vis"] < 0.7:
        f.append("TGT_INVIS")
    if m["align_f"] >= 0 and m["close_f"] < m["align_f"]:
        f.append("CLOSE_BEFORE_ALIGN")
    if not (m["close_f"] <= m["release_f"]):
        f.append("BAD_ORDER")
    return f


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--split", default="train")
    ap.add_argument("--thr", type=float, default=3.5, help="robust z-score (MAD) outlier threshold")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    from raag.memory.bank import MemoryBank
    bank = MemoryBank(tag=args.tag, split=args.split, root=args.out or L.memory_root())
    base, paths = bank.base, bank.paths   # the samples only, without their _crop / _mask / _debug sidecars
    if not paths:
        print(f"[qc] no samples under {base}")
        return 1

    rows = []
    for p in paths:
        try:
            d = np.load(p, allow_pickle=True)
            m = _metrics(d)
        except Exception as ex:
            rows.append((p, {"n": 0}, ["LOAD_FAIL:" + type(ex).__name__]))
            continue
        rows.append((p, m, _hard_flags(m)))

    # population robust-outlier flags
    out_metrics = ["n", "loc_len", "grasp_len", "trans_len", "dxy_close"]
    valid = [m for _, m, _ in rows if m.get("n", 0) > 0]
    stats = {}
    for k in out_metrics:
        vals = np.array([m[k] for m in valid], float)
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med))) or 1e-9
        stats[k] = (med, 1.4826 * mad)
    # require BOTH robust-z > thr AND a meaningful absolute deviation (floor, frac*median),
    # so small spreads (tiny MAD) don't flag e.g. a 4-frame length difference.
    GUARD = {"n": (5, 0.40), "loc_len": (3, 0.70), "grasp_len": (4, 0.60), "trans_len": (4, 0.60), "dxy_close": (0.03, 0.80)}
    for p, m, fl in rows:
        if m.get("n", 0) <= 0:
            continue
        for k in out_metrics:
            med, sd = stats[k]
            floor, frac = GUARD.get(k, (0.0, 0.0))
            dev = abs(m[k] - med)
            if sd > 1e-6 and dev / sd > args.thr and dev > max(floor, frac * abs(med)):
                fl.append(f"OUT_{k}({m[k]:.2f}~med{med:.2f})")

    flagged = [(p, m, fl) for p, m, fl in rows if fl]
    flagged.sort(key=lambda r: -len(r[2]))

    print(f"[qc] {len(paths)} samples under {base}")
    print(f"[qc] phase-length medians: localize={stats['loc_len'][0]:.0f} grasp={stats['grasp_len'][0]:.0f} "
          f"transport={stats['trans_len'][0]:.0f} total={stats['n'][0]:.0f}")
    from collections import Counter
    cnt = Counter(f.split("(")[0].split(":")[0] for _, _, fl in flagged for f in fl)
    print(f"[qc] FLAGGED {len(flagged)}/{len(paths)} samples. by reason: {dict(cnt)}")
    for p, m, fl in flagged:
        rel = os.path.relpath(p, base)
        print(f"  {rel:32s} n={m.get('n',0):3d} close={m.get('close_f',-1)} "
              f"rel={m.get('release_f',-1)} maxA={m.get('max_alpha_pre',0):.2f} "
              f"objvis={m.get('obj_vis',0):.2f}  FLAGS: {','.join(fl)}")
        print(f"      video: {p[:-4]}.mp4")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
