"""SAM 3 for RAAG's seg=sam3* perception, shared by the client and the bank tools (raag.envs.libero.bank.sam3): the
SAM 3 server's requests (segment, embed), which entity each planned thing is on the first frame (identify), and the
memory's looks (seg=sam3look: Looks, exemplars_of, choose).

The memory's look of a thing comes from proprioception, never from the simulator's labels: in a memory episode, the
SAM 3 candidate standing where the hand later closed on something it then held (a thing picked), or where it let go
(a destination) - grasp_release, exemplars_of.
"""
from __future__ import annotations

import base64
import itertools
import json
import os
import pickle
import re
import urllib.request

import numpy as np

SAM3_URL = "http://127.0.0.1:18700/segment"     # the SAM 3 server (RAAG_SAM3_URL)
GREY = np.array([124, 116, 104], np.uint8)
DMAX = {"pick": 0.08, "dst": 0.15}              # m: how far the exemplar's middle may be from the grasp / release point
SPECIAL = {"akita_black_bowl": "black bowl", "flat_stove": "stove", "white_yellow_mug": "yellow and white mug"}
# where a task names one of two alike things, the relation its words give: near / between / center / left / right
RELATIONS = {("spatial", 0): {"akita_black_bowl_1": ("between", ["plate", "ramekin"])},
             ("spatial", 1): {"akita_black_bowl_1": ("near", ["ramekin"])},
             ("spatial", 2): {"akita_black_bowl_1": ("center", [])},
             ("spatial", 3): {"akita_black_bowl_1": ("near", ["cookie box"])},
             ("spatial", 4): {"akita_black_bowl_1": ("near", ["wooden cabinet"])},
             ("spatial", 5): {"akita_black_bowl_1": ("near", ["ramekin"])},
             ("spatial", 6): {"akita_black_bowl_1": ("near", ["cookie box"])},
             ("spatial", 7): {"akita_black_bowl_1": ("near", ["stove"])},
             ("spatial", 8): {"akita_black_bowl_1": ("near", ["plate"])},
             ("spatial", 9): {"akita_black_bowl_1": ("near", ["wooden cabinet"])},
             ("10", 4): {"plate_1": ("left", []), "plate_2": ("right", [])}}


def sam3_url() -> str:
    return os.environ.get("RAAG_SAM3_URL", SAM3_URL)


def _post(url: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def segment(img: np.ndarray, phrases: list[str], topk: int, url: str = "", timeout: float = 120) -> list[list]:
    """The SAM 3 server's /segment on one picture: per phrase its instances [(score, mask), ...], best first."""
    im = np.ascontiguousarray(img, np.uint8)
    res = _post(url or sam3_url(), {"image": base64.b64encode(im.tobytes()).decode(), "h": im.shape[0],
                                    "w": im.shape[1], "phrases": phrases, "topk": topk}, timeout)["results"]
    n = im.shape[0] * im.shape[1]
    return [[(float(q["score"]),
              np.unpackbits(np.frombuffer(base64.b64decode(q["mask"]), np.uint8))[:n].reshape(im.shape[:2]).astype(bool))
             for q in r] for r in res]


def embed(crops: list[np.ndarray], url: str = "", dtype=np.float32) -> list[dict]:
    """The SAM 3 server's /embed (sam3_id_server --dino ...) of 224 x 224 crops: per model, the CLS and mean-patch
    embeddings (n, d)."""
    C = np.stack(crops).astype(np.uint8)
    res = _post((url or sam3_url()).rsplit("/", 1)[0] + "/embed",
                {"crops": base64.b64encode(C.tobytes()).decode(), "n": len(C)}, 300)["emb"]
    return [{t: np.frombuffer(base64.b64decode(e[t]), np.float16).reshape(-1, int(e["d"])).astype(dtype)
             for t in ("cls", "mean")} for e in res]


def phrase(name: str) -> str:
    """The words a thing is asked for by: its entity name without the index (and a few names as people say them)."""
    base = re.sub(r"_\d+$", "", name.split("/")[0])
    return SPECIAL.get(base, base.replace("_", " "))


def crops_of(img: np.ndarray, M: np.ndarray, pad: float = 0.15) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """The instance's box at 224 x 224, padded by ``pad`` of its size each way, squared and kept inside the picture.
    Returned twice: as it is, and with everything outside the mask grey."""
    from PIL import Image

    rows, cols = np.nonzero(M)
    r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    side = int(round(max(r1 - r0, c1 - c0) * (1 + 2 * pad)))
    side = max(8, min(side, img.shape[0], img.shape[1]))
    rc, cc = (r0 + r1) / 2, (c0 + c1) / 2
    a = int(np.clip(round(rc - side / 2), 0, img.shape[0] - side))
    b = int(np.clip(round(cc - side / 2), 0, img.shape[1] - side))
    box = img[a:a + side, b:b + side]
    masked = np.where(M[a:a + side, b:b + side, None], box, GREY[None, None])
    f = lambda x: np.asarray(Image.fromarray(np.ascontiguousarray(x)).resize((224, 224), Image.BILINEAR))  # noqa: E731
    return f(box), f(masked), [a, b, side]


def dedupe(inst: list) -> list:
    """SAM 3's instances of one phrase, best first, one per thing: a mask of fewer than 4 pixels is dropped, and so is
    one mostly covered by an instance already kept."""
    keep = []
    for sc, M in inst:
        if M.sum() < 4 or any((M & K).sum() > 0.5 * min(M.sum(), K.sum()) for _, K in keep):
            continue
        keep.append((sc, M))
    return keep


def grasp_release(E: dict) -> tuple[np.ndarray, np.ndarray]:
    """The hand's position where it closed on something it then held, and where it let go of it. A grasp is the close
    command's onset, counted only if the fingers are still more than 6 mm apart 15 steps on; a release is the open
    command's onset after such a grasp."""
    hand, act = np.asarray(E["hand"]), np.asarray(E["act"])
    n = min(len(hand), len(act))
    if n == 0:
        return np.zeros((0, 3)), np.zeros((0, 3))
    p, gap, c = hand[:n, :3], hand[:n, 12], act[:n, 6] > 0
    grasps, releases, holding = [], [], False
    for t in range(1, n):
        if c[t] and not c[t - 1] and gap[min(t + 15, n - 1)] > 0.006:
            grasps.append(p[t])
            holding = True
        elif holding and not c[t] and c[t - 1]:
            releases.append(p[t])
            holding = False
    return np.asarray(grasps, np.float64).reshape(-1, 3), np.asarray(releases, np.float64).reshape(-1, 3)


def _nearest(cands: list, g: np.ndarray, dmax: float):
    best = None
    for j, cd in enumerate(cands):
        m = np.asarray(cd["mid"], np.float64)
        if not np.all(np.isfinite(m)):
            continue
        d = float(np.linalg.norm(m[:2] - g[:2]))
        if d < dmax and (best is None or d < best[0]):
            best = (d, j, cd["score"])
    return best


def exemplars_of(rec: dict, c: int = 0) -> dict:
    """{thing: candidate index} for one memory episode (a bank.sam3 cands record): things picked matched to the hand's
    grasp points and destinations to its release points, jointly - each point to one thing, the assignment with the
    most SAM 3 score."""
    out = {}
    for kind, things, pts in (("pick", [x for x in rec["want"] if x in rec["picks"]], rec.get("grasps")),
                              ("dst", [x for x in rec["want"] if x in rec["dsts"] and x not in rec["picks"]],
                               rec.get("releases"))):
        if pts is None or len(pts) == 0 or not things:
            continue
        pts = np.asarray(pts, np.float64)
        best = None
        for perm in itertools.permutations(range(len(pts)), min(len(things), len(pts))):
            tot, got = 0.0, {}
            for x, gi in zip(things, perm):
                nb = _nearest(rec["things"].get(x, {}).get(c, []), pts[gi], DMAX[kind])
                if nb is not None:
                    tot += nb[2]
                    got[x] = nb[1]
            if best is None or tot > best[0]:
                best = (tot, got)
        out.update(best[1])
    return out


def choose(V: np.ndarray, ex: np.ndarray, scores, P: dict, twin_rule=None) -> int:
    """The candidate (row of V, the candidates' look embeddings) chosen against the exemplars ex under settings P:
    pool (max / top3 / centroid over the exemplars), lam (a SAM 3-score weight), delta (twins: the look margin). For
    twins (twin_rule: kept indices -> one, or None) the candidates within delta of the best look are kept and the
    instruction's relation decides among them."""
    S = V @ ex.T
    if P["pool"] == "max":
        sim = S.max(1)
    elif P["pool"] == "top3":
        sim = np.sort(S, 1)[:, -3:].mean(1)
    else:
        cen = ex.mean(0)
        sim = V @ (cen / (np.linalg.norm(cen) + 1e-9))
    val = sim + P["lam"] * np.asarray(scores, np.float64)
    if twin_rule is not None:
        keep = [j for j in range(len(V)) if sim[j] >= sim.max() - P["delta"]]
        j = twin_rule(keep) if len(keep) >= 2 else None
        return int(np.argmax(val)) if j is None else int(j)
    return int(np.argmax(val))


class Looks:
    """The memory's exemplars (bank.sam3 looks, sam3looks.pkl): settings plus, per (original suite, task, thing), the
    exemplars' initial states and embeddings."""

    def __init__(self, path: str):
        D = pickle.load(open(path, "rb"))
        self.P, self.bank = D["settings"], D["bank"]
        m, crop, token = self.P["key"].split("_")
        self.model, self.crop, self.token = int(m[1:]), crop, token

    def exemplars(self, suite, task, thing: str, skip_init: int | None) -> np.ndarray | None:
        """The thing's exemplars, without those of the initial state skip_init (the test episode's own)."""
        e = self.bank.get(f"{suite}|{int(task)}|{thing}")
        if e is None:
            return None
        keep = np.asarray(e["init"]) != (-1 if skip_init is None else int(skip_init))
        return np.asarray(e["emb"], np.float32)[keep] if keep.any() else None


def identify(img: np.ndarray, ent: np.ndarray, depth=None, cam=None, *, names: list[str], plan, seg: str,
             episode: dict | None, looks: Looks | None = None, url: str = "") -> tuple[np.ndarray, list, dict]:
    """Each planned thing's entity as SAM 3 identifies it, per camera: the best-scored instance of its phrase; with
    sam3rel / sam3look twins told apart by the instruction's relation (RELATIONS); with sam3look the front camera's
    instance that looks most like the memory's. The front camera's choice unless it finds nothing.
    -> (the label permutation, a record per thing, the look similarity per thing looked up)."""
    from raag.envs.libero.things import seen_points

    perm = np.arange(len(names))
    url = url or sam3_url()
    want = []
    for a, b in plan or []:
        for x in (a, b):
            if x is not None and x not in want:
                want.append(x)

    def ask(c, phs, topk=1):
        return [inst or [(0.0, np.zeros(img[c].shape[:2], bool))] for inst in segment(img[c], phs, topk, url)]

    rel = {}
    if seg in ("sam3rel", "sam3look") and episode is not None:
        rel = RELATIONS.get((str(episode.get("base_suite")), int(episode.get("base_task", -1))), {})
    L = looks if seg == "sam3look" else None
    phs = [phrase(names[x]) for x in want]
    anchors = sorted({a for x in want for a in rel.get(names[x], ("", []))[1]})
    found = {c: ask(c, phs + anchors, topk=5 if L is not None else 3 if rel else 1) for c in (0, 1)} if want else {}

    def points(c, M):        # (an instance's seen points, world)
        if depth is None or cam is None or M.sum() < 4:
            return None
        P = seen_points(depth[c], cam[c], M & (depth[c] < 3.0))
        return P[:, :3] if len(P) >= 4 else None

    def middle(c, M):
        P = points(c, M)
        return None if P is None else np.median(P, axis=0)

    def pick(x, c):          # (the instance the task's words single out; else the best scored)
        inst = found[c][phs.index(phrase(names[x]))][:3]
        if names[x] not in rel or len(inst) < 2:
            return inst[0]
        mode, anc = rel[names[x]]
        keep = []
        for sc, M in inst:   # (one instance a thing: masks mostly covering a kept one dropped)
            if all((M & K).sum() <= 0.5 * min(M.sum(), K.sum()) for _, K in keep):
                keep.append((sc, M))
        mids = [(sc, M, middle(c, M)) for sc, M in keep]
        mids = [m for m in mids if m[2] is not None]
        if len(mids) < 2:
            return inst[0]
        ref = [points(c, found[c][len(phs) + anchors.index(a)][0][1]) for a in anc]
        if any(r is None for r in ref):
            return inst[0]
        if mode == "left":
            return min(mids, key=lambda m: m[2][1])[:2]
        if mode == "right":
            return max(mids, key=lambda m: m[2][1])[:2]
        to = np.zeros(2) if mode == "center" else np.mean([np.median(r[:, :2], axis=0) for r in ref], axis=0)
        return min(mids, key=lambda m: float(np.linalg.norm(m[2][:2] - to)))[:2]

    lsim: dict = {}

    def look(x):             # (the front camera's instance that looks most like the memory's x)
        ep = episode or {}
        ex = L.exemplars(ep.get("base_suite"), ep.get("base_task", -1), names[x], ep.get("init"))
        if ex is None:
            return None
        twin = names[x] in rel
        cands = dedupe(found[0][phs.index(phrase(names[x]))])[:max(L.P["k"], 3) if twin else L.P["k"]]
        if not cands:
            return None
        crops = []
        for _, M in cands:
            box, masked, _ = crops_of(img[0], M)
            crops.append(box if L.crop == "box" else masked)
        V = embed(crops, url)[L.model][L.token]

        def twin_rule(keep):
            mode, anc = rel[names[x]]
            mids = [(j, middle(0, cands[j][1])) for j in keep]
            mids = [(j, m) for j, m in mids if m is not None]
            if len(mids) < 2:
                return None
            if mode == "left":
                return min(mids, key=lambda z: z[1][1])[0]
            if mode == "right":
                return max(mids, key=lambda z: z[1][1])[0]
            if mode == "center":
                to = np.zeros(2)
            else:
                ref = [middle(0, found[0][len(phs) + anchors.index(a)][0][1]) for a in anc]
                if not ref or any(r is None for r in ref):
                    return None
                to = np.mean([r[:2] for r in ref], axis=0)
            return min(mids, key=lambda z: float(np.linalg.norm(z[1][:2] - to)))[0]

        j = choose(V, ex, [sc for sc, _ in cands], L.P, twin_rule if twin else None)
        cen = ex.mean(0)
        lsim[names[x]] = float(V[j] @ (cen / (np.linalg.norm(cen) + 1e-9)))
        return cands[j]

    chosen, recs = {}, []
    for i, x in enumerate(want):
        cand = {}
        lk = look(x) if L is not None else None
        for c in (0, 1):
            sc, M = lk if (lk is not None and c == 0) else pick(x, c)
            E = ent[c][M]
            E = E[E >= 0]
            if M.sum() < 4 or len(E) == 0:
                continue
            cnt = np.bincount(E, minlength=len(names))
            y = int(np.argmax(cnt))
            frac = float(cnt[y] / M.sum())
            if frac >= 0.3:
                G = ent[c] == y
                iou = float((M & G).sum() / max(1, (M | G).sum()))
                cand[c] = (y, sc, frac, c, iou)
        best = cand.get(0) or cand.get(1)
        rec = {"name": names[x], "phrase": phs[i], "id": names[best[0]] if best else None,
               "score": round(best[1], 3) if best else None, "frac": round(best[2], 3) if best else None,
               "cam": best[3] if best else None, "iou": round(best[4], 3) if best else None,
               "look": lk is not None, "look_sim": round(lsim[names[x]], 4) if names[x] in lsim else None}
        for c, b in cand.items():
            rec.update({f"id{c}": names[b[0]], f"score{c}": round(b[1], 3), f"iou{c}": round(b[4], 3)})
        recs.append(rec)
        chosen[x] = best[0] if best else -1
    for x, y in chosen.items():                            # (a wrong choice: the two labels swapped)
        if y < 0:
            perm[perm == x] = len(names) + 99              # (nothing found: the thing is not seen)
        elif y != x:
            ix, iy = int(np.nonzero(perm == x)[0][0]), int(np.nonzero(perm == y)[0][0])
            perm[ix], perm[iy] = perm[iy], perm[ix]
    return perm, recs, lsim
