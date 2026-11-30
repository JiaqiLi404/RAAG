"""Read-only access to the collected memory bank (the memN.npz samples the collector wrote, RelationalObs
fields per frame). Sample paths are indexed up front; each sample is loaded on demand.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np

import raag.core.image as IU

# How a bank's stored ground XY was produced. A pinhole back-projection onto a z = const plane is the only
# estimator `_replace_object_xy_with_centroid` reproduces, so it is the only one it may rewrite; any other is
# kept as stored.
PLANE_BACKPROJECT = "plane_backproject"


class MemoryBank:
    def __init__(self, tag="v1", split="train", root=None):
        if root is None:
            # the dataset-generic layout (RAAG_DATASET selects the benchmark)
            from raag.paths import memory_root
            root = memory_root()
        self.tag, self.split = tag, split
        self.base = os.path.join(root, tag, split)
        # a sample is memN_eidX.npz; the collector writes sidecar arrays (_crop/_mask/_debug.npz) next to it
        _SIDECAR = ("_debug.npz", "_crop.npz", "_mask.npz")
        self.paths = sorted(
            p for p in glob.glob(os.path.join(self.base, "*", "mem*.npz")) if not p.endswith(_SIDECAR)
        )

    def __len__(self):
        return len(self.paths)

    def load(self, i):
        """Per-frame arrays of sample i (obj/tgt 2D, obj_ground_xy, eef_pose, ...), with ``table_z`` attached.

        The relational key is a difference between a memory ground XY and a live one, so both must come from
        the same estimator. The ground XY is rebuilt here from the stored mask centroids by the plane
        back-projection the live ManiSkill/SIMPLER annotation uses, unless the bank says it used another
        estimator: two-view banks (metadata ``two_view``) and banks declaring their own ``ground_estimator``
        (e.g. a distortion model onto a tilted table) keep what they stored."""
        with np.load(self.paths[i], allow_pickle=True) as d:
            out = {k: d[k] for k in d.files}
        try:
            md = json.loads(str(np.asarray(out["metadata"]).item()))
            do_rewrite = (not bool(md.get("two_view", False))
                          and md.get("ground_estimator", PLANE_BACKPROJECT) == PLANE_BACKPROJECT)
        except Exception:   # noqa: BLE001 -- a bank without metadata was made by the plane back-projection
            do_rewrite = True
        self._replace_object_xy_with_centroid(out, rewrite_ground=do_rewrite)
        return out

    @staticmethod
    def _replace_object_xy_with_centroid(data, rewrite_ground=True):
        """Attach ``table_z`` and, when ``rewrite_ground``, rebuild the object and receptacle ground XY from the
        stored full-mask centroids and the camera calibration -- the estimator the live annotation uses."""
        try:
            metadata = json.loads(str(np.asarray(data["metadata"]).item()))
            if "table_z" not in metadata:
                from raag.core.embodiment import profile
                table_z = profile().table_z_default   # a bank that does not record its table height
            else:
                table_z = float(metadata["table_z"])
            # real-robot banks keep their calibrated ground XY and store no camera_K / camera_E
            data["table_z"] = np.asarray(table_z, np.float32)
            if not rewrite_ground:
                return
            K = np.asarray(metadata["camera_K"], np.float64)
            E = np.asarray(metadata["camera_E"], np.float64)
            image_hw = metadata.get("image_hw")
            if image_hw is None:
                image_hw = (2.0 * K[1, 2], 2.0 * K[0, 2])
            h, w = (float(x) for x in image_hw)

            def _centroid_ground(centers):
                xy = [
                    IU.backproject_to_plane(K, E, c[0] * w, c[1] * h, table_z)
                    if np.all(np.isfinite(c)) else None
                    for c in np.asarray(centers, np.float64)
                ]
                return np.asarray([p if p is not None else [np.nan, np.nan] for p in xy], np.float32)

            data["obj_ground_xy"] = _centroid_ground(data["obj_center"])
            if "tgt_center" in data:
                data["tgt_ground_xy"] = _centroid_ground(data["tgt_center"])
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            pass

    def subsample(self, n_cells=None, seed=0):
        """Keep every sample of ``n_cells`` cells drawn by ``seed`` (a cell is a sample's folder: one object/scene
        configuration); None keeps the whole bank. Returns the number of samples kept."""
        if n_cells is None:
            return len(self.paths)
        rng = np.random.default_rng(seed)
        cells = sorted({os.path.dirname(p) for p in self.paths})
        rng.shuffle(cells)
        keep = set(cells[: max(0, int(n_cells))])
        self.paths = sorted(p for p in self.paths if os.path.dirname(p) in keep)
        print(f"[memory] subsample(n_cells={n_cells}, seed={seed}) -> "
              f"{len(self.paths)} samples over {len(self.cells())} cells", flush=True)
        return len(self.paths)

    def per_cell(self, n):
        """Keep the first ``n`` stored successes of every cell (the collector numbers them mem0, mem1, ... in the
        order it found them): ``n=1`` is one successful trajectory per object/scene case. Returns the number of
        samples kept."""
        import re

        def order(p):
            m = re.match(r"mem(\d+)_", os.path.basename(p))
            return (int(m.group(1)) if m else 0, os.path.basename(p))

        by_cell = {}
        for p in self.paths:
            by_cell.setdefault(os.path.dirname(p), []).append(p)
        self.paths = sorted(q for ps in by_cell.values() for q in sorted(ps, key=order)[: max(0, int(n))])
        print(f"[memory] per_cell({n}) -> {len(self.paths)} samples over {len(self.cells())} cells", flush=True)
        return len(self.paths)

    def filter_cells(self, prefix):
        """Keep only the cells whose folder name starts with ``prefix`` (e.g. 'carrot_plate'): a bank shared by
        several tasks (SIMPLER) is scoped to the queried task, whose receptacle and placing motion differ from
        the others'. Returns the number of samples kept."""
        self.paths = sorted(p for p in self.paths
                            if os.path.basename(os.path.dirname(p)).startswith(str(prefix)))
        print(f"[memory] filter_cells('{prefix}') -> {len(self.paths)} samples over {len(self.cells())} cells",
              flush=True)
        return len(self.paths)

    def cells(self):
        from collections import Counter
        return Counter(os.path.basename(os.path.dirname(p)) for p in self.paths)

    def samples_outside(self, cell):
        """Sample ids of every memory not recorded in ``cell``, and how many were left out."""
        keep = {i for i, p in enumerate(self.paths) if os.path.basename(os.path.dirname(p)) != str(cell)}
        return keep, len(self.paths) - len(keep)

    def summary(self):
        return f"MemoryBank({self.tag}/{self.split}): {len(self.paths)} samples over {len(self.cells())} cells"
