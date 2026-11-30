"""RAAG as a client of the LIBERO harness, on top of the frozen policy's server (same episodes and seeds).

At every request (every replan_steps actions):
 1. the current target and the held thing, from the task's goal predicates (TargetPolicy);
 2. GR: of the task's memory segments for this thing and phase (approach / carry), the row whose relation - the
    target's seen middle in the grip frame - is nearest the current one;
 3. FG: that segment's endpoint moved with the target - its localisation endpoint until the matched row reaches it,
    then its interaction endpoint (where the memory closed / let go); within `delta` of the interaction relation the
    request is in the interaction stage;
 4. CG: g = c_risk c_ret, c_risk = D / (D + tau_emb) over the k nearest successful embeddings, c_ret =
    tau_ret / (d_ret + tau_ret); below `gate` the policy's own chunk runs;
 5. above it, geometric selection: of the policy's chunk and n-1 more draws, the candidate and prefix that bring the
    hand nearest the endpoint.
pull=1 puts FG into the server's sampling instead (fusew blends a deterministic head's chunk); mcontact lets the
memory make the contact itself (servo to its way in and endpoint, close / open, raise).

record=<dir>: nothing is guided; every step's hand and every request's target, embedding and chunk are written per
episode (raag.envs.libero.bank.build's input).

Options ('+'- or ','-separated key=value, a bare key is 1):
  retrieval, gate and selection
    n=3           candidates per request: the policy's chunk and n-1 seeded draws
    gate=0.2      g's threshold (9: never opens)
    k=2           nearest anchors c_risk averages over
    delta=0.04    m: the interaction stage's radius around the interaction endpoint's relation
    ownmem=0      1: retrieval may read the memory of the test episode's own initial layout
    inter=0       1: select in the interaction stage too
    hloc=5 hint=2 longest prefix in the localisation / interaction stage
    sel=pose      prefix score: the memory's hand pose at the endpoint (pose) | predicted relation, position only (rel)
    pick=geo      candidate: by geometry (geo) | the policy's own (own) | a random one (random)
    fixh=0        K > 0: the policy's own chunk with a fixed K-step prefix
  pull
    pull=0        1: sampling pulled toward the endpoint (server GUIDE_N > 0); not within `near` of it nor in the
    near=0.08     interaction stage
    pullgate=0    > 0: pull only where 1 - c_ret >= pullgate and not on the way to another thing the task still wants
    fusew=0       w > 0: a deterministic head's chunk blended toward the endpoint (_fuse_toward)
    rts=0         t0 > 0 (with pull): the matched memory's actions injected at t0 instead (RtS-style control)
  the memory's contact
    mcontact=0    S > 0: after S steps within `mzone` of the memory's interaction endpoint without the task advancing,
    mzone=0.10    the memory makes the contact: up to `mclear` above its way in, over, down to the way in and the
    mclose=10     endpoint, close (open) for `mclose` steps, raise `mlift` (5 cm after a release); at most `mtries`
    mlift=0.08    times a target and phase; the contacting memory: the test's own layout's segment while its thing
    mtries=2      stood within OWN_TOL, else the one whose thing stood nearest
    mclear=0.08
    mfast=0       1: full-speed turns in the open (up, over)
    mreplay=0     1: the memory's own actions replayed while closing / opening
    mcheck=0      1: a grip found empty after the lift is reopened and made again
    mzoner=0      m > 0: the release's own zone, and `mrel` its own wait (0: mzone, mcontact)
    mrel=0
    mevent=0      1: a grasp contact also starts at once when the policy's grip shuts empty or its thing leaves the
    mezone=0.15   hand, the hand within `mezone`
    pplan=0       1: a task with other predicates too keeps its moves as the plan (memory contact only, no pull)
  perception
    calib=auto    the front camera: exact (the simulator's) | stale_pose (the nominal one re-fitted from the robot's
                  parts) | auto (the nominal one while the parts agree with it, else the re-fit)
    lockd=0       m > 0: a standing thing keeps the middle last seen with the hand at least this far
    dmed=0        1: a destination's middle is the median of those seen while carrying to it
    seg=gt        masks: the simulator's (gt) | SAM 3's identification on the first frame, then followed: its best
                  instance per name (sam3id), twins told apart by the instruction's relation (sam3rel), and the
                  memory's looks on the front camera (sam3look)
    lookguard=0   1 (sam3look): an episode whose chosen things look unlike the memory's is the policy's alone
    langgt=0      1: on LIBERO-Plus "language" tasks the target is still read from the task file
  records
    trace=0       1: a diagnostic row per request in the episode's summary
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from raag.envs.libero import GAIN_POS, GAIN_ROT
from raag.envs.libero import HAND as _HAND
from raag.envs.libero.client.calib import KEEP_MAD
from raag.envs.libero.client.target import TargetPolicy
from raag.envs.libero.sim import PolicyObs

LIFT = 0.03                            # m: a free thing this far above its start has been lifted (_watch)
SERVO_KP, SERVO_RMAX = 0.5, 0.5        # the contact's servo: share of the remaining error per step, turn speed cap
STALL_STEPS, STALL_M, STALL_CLOSE = 6, 0.003, 0.03   # a servo moving < 3 mm in 6 steps moves on; in `go` it gives
                                                     # up unless within 3 cm
OWN_TOL = 0.04                         # m (mcontact): the own layout's memory while its thing stood this near
MC_EMPTY = 0.003                       # m: fingers closed to this hold nothing
MC_REOPEN = 6                          # steps (mcheck): the gripper open before the grip is made again
HAND = np.array(_HAND)                 # the gripper's points (pose_dist)
DEFAULTS = {"n": 3, "gate": 0.2, "k": 2, "delta": 0.04, "ownmem": 0, "inter": 0, "hloc": 5, "hint": 2,
            "sel": "pose", "pick": "geo", "fixh": 0,
            "pull": 0, "near": 0.08, "pullgate": 0.0, "fusew": 0.0, "rts": 0.0,
            "mcontact": 0, "mzone": 0.10, "mclose": 10, "mlift": 0.08, "mtries": 2, "mclear": 0.08,
            "mfast": 0, "mreplay": 0, "mcheck": 0, "mzoner": 0.0, "mrel": 0,
            "mevent": 0, "mezone": 0.15, "pplan": 0,
            "calib": "auto", "lockd": 0.0, "dmed": 0, "seg": "gt", "lookguard": 0, "langgt": 0, "trace": 0}
SELF_CALIB = ("stale_pose", "auto")    # calib modes that re-fit the front camera from the robot's parts
AUTO_TOL = KEEP_MAD                    # m (calib=auto): the robot's parts this far off the nominal camera's lift


def parse_opts(s: str) -> dict:
    o = dict(DEFAULTS)
    for kv in [x for x in s.replace(",", "+").split("+") if x]:
        k, v = kv.split("=", 1) if "=" in kv else (kv, "1")
        assert k in DEFAULTS, f"unknown RAAG option {k!r} (known: {sorted(DEFAULTS)})"
        o[k] = type(DEFAULTS[k])(v) if not isinstance(DEFAULTS[k], str) else v
    assert o["seg"] in ("gt", "sam3id", "sam3rel", "sam3look"), f"seg={o['seg']!r}: gt, sam3id, sam3rel or sam3look"
    return o


def exp_so3(w: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(w))
    if th < 1e-9:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def log_so3(R: np.ndarray) -> np.ndarray:
    """exp_so3's inverse: the rotation vector of R."""
    R = np.asarray(R, np.float64)
    th = float(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)))
    if th < 1e-9:
        return np.zeros(3)
    if np.pi - th < 1e-6:                      # (a half turn: R = 2 k k^T - I)
        M = (R + np.eye(3)) / 2.0
        i = int(np.argmax(np.diag(M)))
        k = M[:, i] / np.sqrt(max(M[i, i], 1e-12))
        return th * k / np.linalg.norm(k)
    return th * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2.0 * np.sin(th))


def servo_chunk(p: np.ndarray, R: np.ndarray, gp: np.ndarray, gR: np.ndarray, grip: float, n: int,
                vmax: float = 1.0, kp: float = 1.0, rmax: float = 1.0) -> np.ndarray:
    """n steps of LIBERO's OSC_POSE delta command bringing the grip site from (p, R) toward (gp, gR): per step kp
    times the remaining offset / rotation over the measured gains, capped at vmax / rmax; gripper `grip`."""
    out = np.zeros((int(n), 7))
    p, R = np.asarray(p, np.float64).copy(), np.asarray(R, np.float64).copy()
    gp, gR = np.asarray(gp, np.float64), np.asarray(gR, np.float64)
    for k in range(int(n)):
        u = kp * (gp - p) / GAIN_POS
        m = float(np.abs(u).max())
        if m > vmax:
            u = u * (vmax / m)
        r = kp * log_so3(gR @ R.T) / GAIN_ROT
        mr = float(np.abs(r).max())
        if mr > rmax:
            r = r * (rmax / mr)
        out[k, :3], out[k, 3:6], out[k, 6] = u, r, grip
        p = p + GAIN_POS * u
        R = exp_so3(GAIN_ROT * r) @ R
    return out


def hand_path(chunk: np.ndarray, p0: np.ndarray, R0: np.ndarray, h: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """The grip site's pose after each of a chunk's first h steps (raag.envs.libero.serving.sampling.ChunkToHand)."""
    out, p, R = [], p0.copy(), R0.copy()
    for k in range(min(h, len(chunk))):
        p = p + GAIN_POS * chunk[k, :3]
        R = exp_so3(GAIN_ROT * chunk[k, 3:6]) @ R
        out.append((p, R))
    return out


def pose_dist(p: np.ndarray, R: np.ndarray, gp: np.ndarray, gR: np.ndarray) -> float:
    """Mean distance (m) between the gripper's points at (p, R) and at (gp, gR)."""
    return float(np.linalg.norm((HAND @ R.T + p) - (HAND @ gR.T + gp), axis=1).mean())


class Bank:
    """One suite's memory (raag.envs.libero.bank.build): segment rows, endpoints, actions, anchors, taus."""

    def __init__(self, path: str):
        B = np.load(path, allow_pickle=True)
        self.__dict__.update({k: B[k] for k in B.files})
        self.by_key: dict = {}
        for s in range(len(self.s_task)):
            self.by_key.setdefault((int(self.s_task[s]), str(self.s_obj[s]), str(self.s_dst[s]), int(self.s_phase[s])),
                                   []).append(s)
            self.by_key.setdefault((-1, str(self.s_obj[s]), str(self.s_dst[s]), int(self.s_phase[s])), []).append(s)
        self.rows_of = {s: np.arange(self.s_start[s], self.s_end[s] + 1) for s in range(len(self.s_task))}
        self.anchors_of = {int(t): np.nonzero(self.a_task == t)[0] for t in np.unique(self.a_task)}


class RAAGPolicy(TargetPolicy):
    def __init__(self, host: str, port: int, *, replan_steps: int = 5, bank: str = "", record: str = "",
                 opts: str = "", connect_timeout_s: float = 1800.0):
        TargetPolicy.__init__(self, host, port, replan_steps=replan_steps, connect_timeout_s=connect_timeout_s)
        self.o = parse_opts(opts)
        self.record = Path(record) if record else None
        self._banks: dict[str, Bank] = {}
        self._bank_path = bank                            # (a folder of raag_bank_<suite>.npz, or one file)
        self.exec_len = None
        self.episode = None
        self._trace: dict | None = None
        self.stats: dict = {}

    # ------------------------------------------------------------------ the episode
    def set_episode(self, suite: str, task: int, init: int) -> None:
        from raag.envs.libero.tasks import PLUS, base_suite, base_task, plus_meta

        reworded = suite.endswith(PLUS) and plus_meta(suite)[task]["kind"] == "language"
        self.episode = {"suite": suite, "task": task, "init": init, "base_suite": base_suite(suite),
                        "base_task": base_task(suite, task), "instruction_reworded": reworded}

    def _target(self) -> dict | None:
        """TargetPolicy's target, except on LIBERO-Plus "language" tasks (the policy's instruction reworded, the task
        file not): those are the policy's alone unless langgt=1."""
        if getattr(self, "episode", {}).get("instruction_reworded") and not self.o["langgt"]:
            return None
        return TargetPolicy._target(self)

    def reset(self, instruction: str, seed: int | None = None) -> None:
        TargetPolicy.reset(self, instruction, seed)
        self.exec_len = None
        self.stats = {"req": 0, "guided": 0, "open": 0, "chosen_own": 0, "chosen_draw": 0, "g": [], "phase": [],
                      "dgoal": [], "c_risk": [], "c_ret": [], "d_ret": [], "pulled": 0}
        if self.record is not None:
            self._trace = {"hand": [], "act": [], "dec": []}
        self._calib_said = False
        self._selfcal = None                    # (calib=auto / stale_pose: the re-fit so far)
        self._cal_ready = False
        self._cal_diag: list = []               # (per request: solved, camera error deg / cm, target error cm)
        self._auto_diag: list = []              # (calib=auto, per request: judged moved, residual cm)
        self._Mpair = None
        self._oref: dict = {}                   # (lockd: each thing's held middle)
        self._dmed: dict = {}                   # (dmed: each destination's middles while carrying to it)
        self._lift = None                       # (_watch: the free things' heights; its "n" is the step count)
        self._dtrace: list = []                 # (trace: a row per request)
        self._pull_step = -99                   # (the step of the last pulled request)
        self._cam0 = None                       # (trace: the simulator's front camera, as first seen)
        self._why = None                        # (trace: why this request was not pulled)
        self._perm = None                       # (seg=sam3*: the entity labels as SAM 3 has them)
        self._untrusted = False                 # (lookguard: RAAG off this episode)
        self._lsim: dict = {}
        self._segrec: list = []                 # (seg=sam3*: what SAM 3 chose for each thing)
        self._mc = None                         # (mcontact: the contact under way)
        self._mc_zone: dict = {}                # (steps the hand spent near the contact, per target and phase)
        self._mc_tries: dict = {}               # (contacts made, per target and phase)
        self._mc_shut, self._mc_prevph = False, {}   # (mevent: shut on nothing at the last request; each phase then)
        self._pose0 = ({n: self._true_pose(n) for n in (getattr(self, "_want", None) or [])}
                       if self.o["trace"] and getattr(self, "_sim", None) is not None else {})

    # ------------------------------------------------------------------ the cameras the target is seen with (calib=)
    def _views(self) -> tuple[int, ...]:
        """Both cameras; with calib=auto / stale_pose the wrist camera alone until the front one is ready."""
        wrist = self.o["calib"] in SELF_CALIB and not self._cal_ready
        return (1,) if wrist else (0, 1)

    def _cameras(self, cam: np.ndarray, geom: np.ndarray, depth: np.ndarray) -> np.ndarray:
        """calib=exact: the simulator's front camera; stale_pose: the nominal one re-fitted from the robot's parts
        (raag.envs.libero.client.calib); auto: the nominal one while those parts agree with it, else the re-fit."""
        mode = self.o["calib"]
        if self.o["trace"] and self._cam0 is None:
            self._cam0 = np.asarray(cam[0], np.float64).copy()
        if mode == "exact":
            return cam
        if mode not in SELF_CALIB:
            raise ValueError(f"calib={mode!r}: exact | stale_pose | auto")
        from raag.envs.libero.client.calib import SelfCalib, cam_error

        M0 = cam[0].copy()
        cam = cam.copy()
        M = self._nominal_cam()
        assert M is not None, f"calib={mode} needs raag_nominal_cams.npz beside the bank"
        if self._selfcal is None:
            self._selfcal = SelfCalib(self._robot_anchors())
            self._cal_move = cam_error(M, M0)
        sim = self._sim
        Mf = self._selfcal.update(sim.inner.sim, geom[0], depth[0], M)
        moved = True
        if mode == "auto":
            r0 = self._selfcal.stale_residual()
            moved = r0 is not None and r0 > AUTO_TOL
            self._auto_diag.append([int(moved), None if r0 is None else round(100 * r0, 2)])
        self._cal_ready = Mf is not None or not moved
        cam[0] = Mf if (moved and Mf is not None) else M
        self._Mpair = (cam[0].copy(), M0)
        deg, m = cam_error(cam[0], M0)
        self._cal_diag.append([int(self._cal_ready), round(deg, 2), round(100 * m, 2), None])
        if not self._calib_said:
            from raag.envs.libero.things import camera_centre

            far = np.linalg.norm(camera_centre(cam[0]) - camera_centre(M0))
            print(f"[calib] {mode}: the front camera used is {100 * far:.1f} cm from the simulator's", flush=True)
            self._calib_said = True
        return cam

    def _robot_anchors(self):
        """robot_anchors.npz beside the bank, in its parent folder, or at the top of the harness's memory."""
        from raag import paths
        from raag.envs.libero.client.calib import Anchors

        if getattr(self, "_anch", None) is None:
            b = Path(self._bank_path)
            f = next((p for p in (b / "robot_anchors.npz", b.parent / "robot_anchors.npz",
                                  Path(paths.memory_root("libero")) / "robot_anchors.npz") if p.exists()), None)
            assert f is not None, f"calib={self.o['calib']} needs robot_anchors.npz beside the bank or above it"
            self._anch = Anchors(f)
        return self._anch

    def _nominal_cam(self) -> np.ndarray | None:
        if not hasattr(self, "_nominal"):
            p = Path(self._bank_path) / "raag_nominal_cams.npz" if self._bank_path else None
            self._nominal = dict(np.load(p)) if p is not None and p.exists() else {}
        e = self.episode or {}
        return self._nominal.get(f"{e.get('base_suite')}_{e.get('base_task')}")

    # ------------------------------------------------------------------ perception (seg=)
    def _perceive(self, img: np.ndarray, ent: np.ndarray, depth=None, cam=None) -> np.ndarray:
        """seg=gt: the simulator's segmentation. seg=sam3*: each task thing identified by SAM 3 on the first frame
        and then followed (its simulator mask); a wrong choice swaps the two things' labels for the episode."""
        if self.o["seg"] == "gt" or self._geo is None:
            return ent
        if self._perm is None:
            self._perm = self._sam3_identify(img, ent, depth, cam)
        P = self._perm
        out = ent.copy()
        m = ent >= 0
        out[m] = P[ent[m]]
        return out

    def _looks(self):
        """The memory's looks (sam3looks.pkl at RAAG_LOOKS), loaded once."""
        if getattr(RAAGPolicy, "_looks_cache", None) is None:
            from raag.envs.libero.client.sam3 import Looks

            RAAGPolicy._looks_cache = Looks(os.environ["RAAG_LOOKS"])
        return RAAGPolicy._looks_cache

    def _sam3_identify(self, img: np.ndarray, ent: np.ndarray, depth=None, cam=None) -> np.ndarray:
        """The plan's things as SAM 3 identifies them on this frame (raag.envs.libero.client.sam3.identify), recorded;
        lookguard: an episode whose chosen things look unlike the memory's is the policy's alone. -> the label
        permutation."""
        from raag.envs.libero.client.sam3 import identify

        L = self._looks() if self.o["seg"] == "sam3look" else None
        perm, recs, self._lsim = identify(img, ent, depth, cam, names=[e["name"] for e in self._geo.ents],
                                          plan=self._plan, seg=self.o["seg"], episode=self.episode, looks=L)
        self._segrec.extend(recs)
        if self.o["lookguard"] and L is not None and L.P.get("guard") is not None:
            low = {n: v for n, v in self._lsim.items() if v < float(L.P["guard"])}
            if low:
                self._untrusted = True
                print(f"[sam3] lookguard: RAAG off this episode ({low} below {L.P['guard']})", flush=True)
        print(f"[sam3] {self._segrec}", flush=True)
        return perm

    # ------------------------------------------------------------------ every step
    def observe(self, obs: PolicyObs) -> None:
        mc = self._mc
        if mc is not None and self._sim is not None and mc.get("acts"):   # (the record: a contact's every step)
            a = mc["acts"].pop(0)
            mc.setdefault("steps", []).append([self._lift["n"] if self._lift else -1,
                                               [round(100 * float(x), 2) for x in self._sim.eef_pos()],
                                               [round(float(x), 2) for x in a]])
        if self._trace is not None and self._sim is not None:
            sim = self._sim
            self._trace["hand"].append(np.concatenate([sim.eef_pos(), sim.eef_rotation().reshape(-1),
                                                       [sim.finger_gap()]]).astype(np.float32))
        self._watch()

    def _watch(self) -> None:
        """Counts the steps and records the free things' lifts, slips and releases (simulator poses; records only)."""
        if self._sim is None or self._geo is None:
            return
        if self._lift is None:
            free = [k for k, e in enumerate(self._geo.ents) if e["kind"] == "free"]
            self._lift = {"k": free, "body": [int(self._geo.ents[k]["body"]) for k in free], "first": None, "n": 0}
        L = self._lift
        p = np.asarray(self._sim.inner.sim.data.body_xpos)[L["body"]].astype(np.float64)
        if L["n"] == 0:
            L["p0"], L["zmax"] = p.copy(), p[:, 2].copy()
        L["zmax"] = np.maximum(L["zmax"], p[:, 2])
        L["p"] = p
        rise = p[:, 2] - L["p0"][:, 2]
        if L["first"] is None:
            if rise.max() > LIFT:
                L["first"] = (int(L["k"][int(np.argmax(rise))]), L["n"])
        up = L.setdefault("up", np.zeros(len(L["k"]), bool))
        closed = self._last is not None and float(self._last[6]) > 0
        for j in np.nonzero((rise > LIFT) & ~up)[0]:
            L.setdefault("ev", []).append([L["n"], int(L["k"][j]), "lift", closed, round(float(self._sim.finger_gap()), 4),
                                           L["n"] - self._pull_step <= 10])
        for j in np.nonzero((rise < LIFT / 2) & up)[0]:
            L.setdefault("ev", []).append([L["n"], int(L["k"][j]), "slip" if closed else "release", closed,
                                           round(float(self._sim.finger_gap()), 4),
                                           L["n"] - self._pull_step <= 10])
        up[:] = np.where(rise > LIFT, True, np.where(rise < LIFT / 2, False, up))
        L["n"] += 1

    def attach(self, sim) -> None:
        from raag.envs.libero.client.target import goal_moves

        TargetPolicy.attach(self, sim)
        names = [e["name"] for e in self._geo.ents]
        self._mixed = False
        if self.o["pplan"] and not self._plan:              # (pplan: the moves of a task with other predicates too)
            moves = goal_moves(sim, names)
            if moves:
                self._plan, self._mixed = moves, True
        try:                                                # (the task's things to move: what _watch reports on)
            self._want = sorted({names[o] for o, _ in goal_moves(sim, names)})
        except Exception:                                   # noqa: BLE001 - a goal that names no thing to move
            self._want = []

    # ------------------------------------------------------------------ records (simulator state; observation only)
    def _true_pose(self, name: str):
        """A thing's place (m) and turn in the simulator, or None."""
        try:
            env = self._sim.inner
            bid = env.obj_body_id[name]
            q = np.asarray(env.sim.data.body_xquat[bid], float)          # (w, x, y, z)
            w, x, y, z = q / np.linalg.norm(q)
            R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                          [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                          [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
            return np.asarray(env.sim.data.body_xpos[bid], float).copy(), R
        except Exception:                                   # noqa: BLE001
            return None

    def _moved_since_start(self, name: str) -> list | None:
        """[cm moved, yaw (deg), whole turn (deg)] of a thing since the episode began."""
        a, b = (getattr(self, "_pose0", {}) or {}).get(name), self._true_pose(name)
        if a is None or b is None:
            return None
        Rr = b[1] @ a[1].T
        yaw = float(np.degrees(np.arctan2(Rr[1, 0], Rr[0, 0])))
        ang = float(np.degrees(np.linalg.norm(log_so3(Rr))))
        return [round(100 * float(np.linalg.norm(b[0] - a[0])), 1), round(yaw, 1), round(ang, 1)]

    def _lift_summary(self) -> dict:
        L = self._lift
        if not L or "p0" not in L:
            return {}
        names = [e["name"] for e in self._geo.ents]
        want = getattr(self, "_want", None) or (sorted({names[o] for o, _ in self._plan}) if self._plan else [])
        up = L["zmax"] - L["p0"][:, 2]
        moved = np.linalg.norm(L["p"] - L["p0"], axis=1)
        first = names[L["first"][0]] if L["first"] else None
        ev = [[s, names[k], kind, c, gap, pr] for s, k, kind, c, gap, pr in L.get("ev", [])]
        slips = [e for e in ev if e[2] == "slip"]
        return {"events": ev[:40], "slips": len(slips), "slips_after_pull": sum(1 for e in slips if e[5]),
                "want": want, "first_lift": first, "first_lift_step": L["first"][1] if L["first"] else None,
                "first_lift_ok": (first in want) if (first and want) else None,
                "lifted": [names[k] for k, u in zip(L["k"], up) if u > LIFT],
                "moved": [names[k] for k, m in zip(L["k"], moved) if m > 0.05]}

    def end_episode(self, scene: str, success: bool) -> dict:
        """(after every episode) The recording written (record=); the episode's summary returned."""
        if self._trace is not None and self.episode is not None:
            d = self.record / self.episode["suite"]
            d.mkdir(parents=True, exist_ok=True)
            T = self._trace
            n = len(T["hand"])
            dec = T["dec"]
            np.savez_compressed(
                d / f"{scene}.npz", success=bool(success), suite=self.episode["suite"], task=self.episode["task"],
                init=self.episode["init"], base_suite=self.episode["base_suite"], base_task=self.episode["base_task"],
                hand=np.asarray(T["hand"], np.float32).reshape(n, 13),
                act=np.asarray(T["act"][:n], np.float32).reshape(-1, 7),
                dec_step=np.array([e["step"] for e in dec], np.int32),
                dec_z=np.asarray([e["z"] for e in dec], np.float16),
                dec_pred=np.array([e.get("pred", -1) for e in dec], np.int16),
                dec_phase=np.array([e.get("phase", -1) for e in dec], np.int8),
                dec_obj=np.array([e.get("obj", "") for e in dec]), dec_dst=np.array([e.get("dst", "") for e in dec]),
                dec_o=np.asarray([e.get("o", np.full(3, np.nan)) for e in dec], np.float32).reshape(-1, 3),
                dec_oobj=np.asarray([e.get("o_obj", np.full(3, np.nan)) for e in dec], np.float32).reshape(-1, 3),
                dec_odst=np.asarray([e.get("o_dst", np.full(3, np.nan)) for e in dec], np.float32).reshape(-1, 3))
        s = self.stats
        out = {"req": s["req"], "guided": s["guided"], "open": s["open"], "pulled": s["pulled"], "own": s["chosen_own"],
               "draw": s["chosen_draw"], "g_mean": round(float(np.mean(s["g"])), 3) if s["g"] else None,
               "g_max": round(float(np.max(s["g"])), 3) if s["g"] else None,
               "g_frac": {str(th): round(float(np.mean(np.asarray(s["g"]) >= th)), 3) for th in (0.2, 0.3, 0.4, 0.5)}
               if s["g"] else None,
               "dgoal_last": round(float(s["dgoal"][-1]), 3) if s["dgoal"] else None}
        for f in ("c_risk", "c_ret", "d_ret"):     # (over the episode and over its first 10 requests)
            v = np.asarray(s[f], float)
            v = v[np.isfinite(v)]
            out[f] = [round(float(v.mean()), 4), round(float(v[:10].mean()), 4)] if len(v) else None
        out.update(self._lift_summary())
        if self._mixed:
            out["mixed"] = 1
        if self.o["mcontact"] > 0:                # ([step, phase, segment, episode, init, how, trace rows, steps])
            out["mc"] = s.get("mc", [])
        if self.o["trace"]:
            out["trace"] = self._dtrace
            out["mcpose"] = s.get("mcpose", [])
            out["letgo"] = s.get("letgo", [])
            out["end"] = self._end_state()
            if self._cam0 is not None:
                out["cam0"] = [round(float(x), 6) for x in self._cam0.reshape(-1)]
            out["goal_end"] = self._goal_terms()
        if self._segrec:
            out["seg"] = self._segrec
        if self._cal_diag:
            C = np.asarray([r[:3] for r in self._cal_diag], float)
            o = np.asarray([r[3] for r in self._cal_diag if r[3] is not None], float)
            sol = C[C[:, 0] > 0]
            out["cal"] = {"req": len(C), "solved": int(len(sol)),
                          "first": int(np.argmax(C[:, 0] > 0)) if len(sol) else None,
                          "deg": round(float(np.median(sol[:, 1])), 2) if len(sol) else None,
                          "cm": round(float(np.median(sol[:, 2])), 2) if len(sol) else None,
                          "deg0": round(float(C[0, 1]), 2), "cm0": round(float(C[0, 2]), 2),
                          "move_deg": round(float(self._cal_move[0]), 2), "move_cm": round(100 * float(self._cal_move[1]), 2),
                          "obj_cm": round(float(np.median(o)), 2) if len(o) else None}
        if self._auto_diag:
            r = [x[1] for x in self._auto_diag if x[1] is not None]
            out["cal_auto"] = {"req": len(self._auto_diag), "moved": int(sum(x[0] for x in self._auto_diag)),
                               "first_moved": next((k for k, x in enumerate(self._auto_diag) if x[0]), None),
                               "r0_first_cm": r[0] if r else None, "r0_max_cm": max(r) if r else None,
                               "r0_last_cm": r[-1] if r else None}
        return out

    def _end_state(self) -> dict | None:
        """How the episode ended: the goal predicates, the finger gap (mm), the hand (cm), each task thing's height
        over its start and distance to the grip site (cm)."""
        if self._sim is None:
            return None
        try:
            sim = self._sim
            h = np.asarray(sim.eef_pos(), float)
            out = {"goal": self._goal_terms(), "w": round(1000 * float(sim.finger_gap()), 1),
                   "h": [round(100 * float(x), 1) for x in h]}
            L = self._lift
            if L and "p0" in L:
                names = [e["name"] for e in self._geo.ents]
                want = set(getattr(self, "_want", None) or [])
                out["things"] = {names[k]: [round(100 * float(L["p"][j, 2] - L["p0"][j, 2]), 1),
                                            round(100 * float(np.linalg.norm(L["p"][j] - h)), 1)]
                                 for j, k in enumerate(L["k"]) if names[k] in want}
            return out
        except Exception:                        # noqa: BLE001
            return None

    def _goal_terms(self) -> list | None:
        """The goal predicates as LIBERO checks them now: [predicate, holds, xy distance of the two origins (m), the
        first's height less the second's (m), touching (-1: not asked)]."""
        try:
            env = self._sim.inner
            goal = env.parsed_problem["goal_state"]
        except Exception:                        # noqa: BLE001
            return None

        def xpos(name):
            if name in env.obj_body_id:
                return np.asarray(env.sim.data.body_xpos[env.obj_body_id[name]], float)
            try:
                return np.asarray(env.sim.data.get_site_xpos(name), float)
            except Exception:                    # noqa: BLE001
                return None

        out = []
        for st in goal:
            try:
                row = [" ".join(map(str, st)), int(bool(env._eval_predicate(st)))]
            except Exception:                    # noqa: BLE001
                continue
            if len(st) == 3:
                pa, pb = xpos(st[1]), xpos(st[2])
                if pa is not None and pb is not None:
                    row += [round(float(np.linalg.norm(pa[:2] - pb[:2])), 4), round(float(pa[2] - pb[2]), 4)]
                    try:
                        S = env.object_states_dict
                        row.append(int(bool(S[st[2]].check_contact(S[st[1]]))))
                    except Exception:            # noqa: BLE001
                        row.append(-1)
            out.append(row)
        return out

    def _where(self, t: dict, ret: dict | None) -> dict:
        """A request's trace row: request and step, hand, target middle, goal terms, held thing, moves done, the
        matched row and its endpoint (m)."""
        r4 = lambda v: [round(float(x), 4) for x in np.asarray(v, float).reshape(-1)]   # noqa: E731
        hd = int(t["held"]) if t.get("held") is not None else -1
        out = {"q": int(self.stats["req"]) - 1, "t": int(self._lift["n"]) - 1 if self._lift else -1,
               "hp": r4(t["h"]), "o": r4(t["o"]), "tn": t["dst_name"] if int(t["phase"]) else t["obj_name"],
               "gt": [g[1:] for g in (self._goal_terms() or [])],
               "hd": self._geo.ents[hd]["name"] if hd >= 0 else "", "nd": len(getattr(self, "_done", ()))}
        for k, f in (("oo", "o_obj"), ("od", "o_dst")):
            if f in t and np.all(np.isfinite(np.asarray(t[f], float))):
                out[k] = r4(t[f])
        free, dm = t.get("free") or {}, {}                     # (the done moves' things as seen now)
        for j in sorted(getattr(self, "_done", ())) if free else ():
            P = free.get(self._plan[j][0])
            if P is not None and len(P):
                dm[self._geo.ents[self._plan[j][0]]["name"]] = r4(np.median(P[:, :3], axis=0))
        if dm:
            out["dm"] = dm
        if ret is not None:
            out.update({"seg": int(ret["seg"]), "row": int(ret["row"]), "gr": int(ret["goal_row"]),
                        "gp": r4(ret["goal"][0])})
        return out

    # ------------------------------------------------------------------ the target and its middles
    def _seen(self, i, obj, target, hd, free, pts, h, R, w):
        """TargetPolicy's answer, with both things' middles and names, the phase, the plan's other moves, and the
        target's middle as dmed / lockd take it."""
        from raag.envs.libero.things import SEEN_MIN

        t = TargetPolicy._seen(self, i, obj, target, hd, free, pts, h, R, w)
        if t is None:
            return None
        dst = self._plan[i][1] if 0 <= i < len(self._plan) else None

        def mid(k):
            if k is None:
                return np.full(3, np.nan)
            P = free[k] if k in free else pts(k)
            return np.median(P[:, :3], axis=0) if len(P) >= SEEN_MIN else np.full(3, np.nan)

        names = [e["name"] for e in self._geo.ents]
        t.update({"o_obj": mid(obj), "o_dst": mid(dst), "obj_name": names[obj] if obj is not None else "",
                  "dst_name": names[dst] if dst is not None else "", "phase": int(target == dst)})
        if self.o["trace"]:
            t["others"] = {names[k]: np.median(P[:, :3], axis=0) for k, P in free.items()
                           if k not in (target, hd) and len(P) >= SEEN_MIN}
        # the plan's other moves still to do, while nothing of the task is held: the pull accepts the way to any
        done = getattr(self, "_done", set())
        alt = [(a, b) for j, (a, b) in enumerate(self._plan)
               if j != i and j not in done and target != dst and a != hd] if self._plan else []
        t["alts"] = [(names[a], names[b], mid(a)) for a, b in alt]
        if self.o["dmed"] and self.record is None and t["phase"] == 1 and target != hd:
            o = np.asarray(t["o"], np.float64)
            seen = self._dmed.setdefault(target, [])
            if not seen or float(np.linalg.norm(o - h)) >= self.o["lockd"]:
                seen.append(o)
            t["o"] = np.median(np.asarray(seen), axis=0)
            return t
        if self.o["lockd"] > 0 and self.record is None and target != hd:
            o = np.asarray(t["o"], np.float64)
            if target not in self._oref or float(np.linalg.norm(o - h)) >= self.o["lockd"]:
                self._oref[target] = o
            t["o"] = self._oref[target]
        return t

    # ------------------------------------------------------------------ the memory
    def _bank(self) -> Bank | None:
        if not self._bank_path or self.episode is None:
            return None
        suite = self.episode["base_suite"]
        if suite not in self._banks:
            p = Path(self._bank_path)
            f = p / f"raag_bank_{suite}.npz" if p.is_dir() else p
            self._banks[suite] = Bank(str(f)) if f.exists() else None
        return self._banks[suite]

    def _segs(self, B: Bank, t: dict) -> list:
        """The target's memory segments (this task's, else any task's), without the test's own initial layout
        unless ownmem=1."""
        task = int(self.episode["base_task"])
        key = (task, t["obj_name"], t["dst_name"], int(t["phase"]))
        segs = B.by_key.get(key) or B.by_key.get((-1,) + key[1:]) or []
        if not self.o["ownmem"]:
            segs = [s for s in segs if not (int(B.s_task[s]) == task and int(B.s_init[s]) == int(self.episode["init"]))]
        return segs

    def _retrieve(self, B: Bank, t: dict) -> dict | None:
        """GR + FG for target t: the nearest memory row and its endpoint moved with the target."""
        segs = self._segs(B, t)
        if not segs:
            return None
        task = int(self.episode["base_task"])
        r_now = t["R"].T @ (t["o"] - t["h"])
        rows = np.concatenate([B.rows_of[s] for s in segs])
        d = np.linalg.norm(B.r_rel[rows] - r_now, axis=1)
        j = int(np.argmin(d))
        row, s = int(rows[j]), int(B.r_seg[rows[j]])
        e = int(B.s_end[s])
        inter = float(np.linalg.norm(r_now - B.r_rel[e])) <= self.o["delta"]
        goal_row = e if (inter or row >= int(B.s_loc[s])) else int(B.s_loc[s])
        shift = t["o"] - B.s_o[s]
        gp, gR = B.r_h[goal_row] + shift, B.r_R[goal_row].reshape(3, 3)
        ph = int(t["phase"])
        if hasattr(B, "tau_ret_ds") and np.isfinite(B.tau_ret_ds[ph]):
            tau_ret = float(B.tau_ret_ds[ph])                        # (one per dataset; else the task's)
        elif task < len(B.tau_ret) and np.isfinite(B.tau_ret[task, ph]):
            tau_ret = float(B.tau_ret[task, ph])
        else:
            tau_ret = float(np.nanmedian(B.tau_ret[:, ph]))
        tau_ret = max(tau_ret, 0.005) if np.isfinite(tau_ret) else 0.02
        a0, a1 = int(B.r_aidx[row]), int(B.r_aend[row])
        return {"d_ret": float(d[j]), "tau_ret": tau_ret, "row": row, "seg": s, "inter": inter, "goal": (gp, gR),
                "goal_row": goal_row, "r_star": B.r_rel[goal_row].astype(np.float64), "mem_act": B.e_act[a0:a1]}

    def _risk(self, B: Bank, z: np.ndarray) -> tuple[float, float]:
        """c_risk = D / (D + tau_emb) of the request's embedding z against the task's successful anchors, and D."""
        task = int(self.episode["base_task"])
        idx = B.anchors_of.get(task)
        if idx is not None and hasattr(B, "a_init") and not self.o["ownmem"]:
            idx = idx[B.a_init[idx] != int(self.episode["init"])]
        if idx is None or len(idx) == 0:
            return float("nan"), float("nan")
        A = B.a_z[idx].astype(np.float32)
        d = np.linalg.norm(A - z[None].astype(np.float32), axis=1)
        k = min(int(self.o["k"]), len(d), B.tau_emb.shape[1])
        D = float(np.sort(d)[:k].mean())
        if hasattr(B, "tau_emb_ds") and np.isfinite(B.tau_emb_ds[k - 1]):
            tau = float(B.tau_emb_ds[k - 1])
        else:
            tau = float(B.tau_emb[task, k - 1]) if task < len(B.tau_emb) else float("nan")
        if not np.isfinite(tau):
            tau = float(np.nanmedian(B.tau_emb[:, k - 1]))
        return D / (D + tau), D

    # ------------------------------------------------------------------ the memory's contact (mcontact)
    def _own_chunk(self, chunk: np.ndarray) -> np.ndarray:
        """A chunk of RAAG's own, carried out for its own length and padded to the request's."""
        chunk = np.asarray(chunk, np.float64)
        k = len(chunk)
        if self._mc is not None:
            self._mc["acts"] = [list(r[:7]) for r in chunk]
        self.exec_len = k
        self._last = chunk[k - 1]
        if k < self.replan_steps:
            chunk = np.concatenate([chunk, np.repeat(chunk[-1:], self.replan_steps - k, axis=0)])
        return chunk

    def _contact_seg(self, B: Bank, t: dict) -> int | None:
        """The segment that makes the contact: the test's own layout's while its thing stood within OWN_TOL of the
        target's middle, else the one whose thing stood nearest."""
        segs = self._segs(B, t)
        if not segs:
            return None
        o = np.asarray(t["o"], np.float64)
        task, init = int(self.episode["base_task"]), int(self.episode["init"])
        own = [s for s in segs if int(B.s_task[s]) == task and int(B.s_init[s]) == init
               and float(np.linalg.norm(B.s_o[s] - o)) < OWN_TOL]
        return int(min(own or segs, key=lambda s: float(np.linalg.norm(B.s_o[s] - o))))

    def _contact(self, B: Bank, t: dict) -> np.ndarray | None:
        """The memory's contact: a chunk of it (the one under way, or one that starts now), or None."""
        o = self.o
        if self._mc is not None:
            out = self._contact_step(B, t, self._mc)
            if out is not None:
                return out
            self._mc = None
            return None
        ph = int(t["phase"])
        ev = None
        if o["mevent"]:                                   # (the policy's grip just shut empty, or its thing fell)
            shut = self._last is not None and float(self._last[6]) > 0 and float(t.get("w", 1.0)) <= MC_EMPTY
            name = str(t["obj_name"])
            if ph == 0 and shut and not self._mc_shut:
                ev = "miss"
            elif ph == 0 and self._mc_prevph.get(name) == 1:
                ev = "drop"
            self._mc_shut = shut
            self._mc_prevph[name] = ph
        s = self._contact_seg(B, t)
        if s is None:
            return None
        k = (str(t["obj_name"]), str(t["dst_name"]), ph)
        ep = B.r_h[int(B.s_end[s])] + (np.asarray(t["o"], np.float64) - B.s_o[s])
        de = float(np.linalg.norm(ep - np.asarray(t["h"], np.float64)))
        zone, wait = o["mzone"], o["mcontact"]
        if ph == 1 and o["mzoner"] > 0:
            zone, wait = o["mzoner"], (o["mrel"] or o["mcontact"])
        if ev is not None:
            zone, wait = max(zone, o["mezone"]), -1
        if de > zone:
            return None
        self._mc_zone[k] = self._mc_zone.get(k, 0) + int(self.replan_steps)
        if self._mc_zone[k] <= wait or self._mc_tries.get(k, 0) >= o["mtries"]:
            return None
        self._mc_zone[k] = 0
        self._mc_tries[k] = self._mc_tries.get(k, 0) + 1
        self._mc = {"key": k[:2], "ph": ph, "seg": s, "stage": "up", "n": 0, "h0": None, "zs": None, "tr": [],
                    "steps": []}
        self.stats.setdefault("mc", []).append([self._lift["n"] if self._lift else -1, ph, s, int(B.s_ep[s]),
                                                int(B.s_init[s]), "own" + (f"/{ev}" if ev else ""),
                                                self._mc["tr"], self._mc["steps"]])
        if o["trace"]:
            self.stats.setdefault("mcpose", []).append([self._lift["n"] if self._lift else -1, ph, str(t["obj_name"]),
                                                        self._moved_since_start(str(t["obj_name"]))])
        return self._contact_step(B, t, self._mc)

    def _letgo(self, i: int, Po: np.ndarray, Pd: np.ndarray, h: np.ndarray, placed: bool) -> None:
        """(trace) A let-go: [step, thing, counted done, its seen middle, the destination's, its dmed middle, hand]."""
        if not self.o["trace"] or self.record is not None:
            return
        r4 = lambda v: None if v is None else [round(float(x), 4) for x in np.asarray(v, float).reshape(-1)]  # noqa: E731
        obj, dst = self._plan[i]
        seen = self._dmed.get(dst)
        self.stats.setdefault("letgo", []).append([
            self._lift["n"] if self._lift else -1, self._geo.ents[obj]["name"], bool(placed),
            r4(np.median(Po[:, :3], axis=0)) if len(Po) else None, r4(np.median(Pd[:, :3], axis=0)) if len(Pd) else None,
            r4(np.median(np.asarray(seen), axis=0)) if seen else None, r4(h)])

    def _mc_note(self, mc: dict, st: str, dp: float, da: float, t: dict, gp) -> None:
        """A contact's trace row: [step, stage, cm to the stage's goal, deg off its turn, finger gap mm, phase, the
        hand, the goal and the target's middle (cm)]."""
        r1 = lambda v: [round(100 * float(x), 1) for x in np.asarray(v, float).reshape(-1)[:3]]   # noqa: E731
        mc["tr"].append([self._lift["n"] if self._lift else -1, st, round(100 * dp, 1), round(float(np.degrees(da))),
                         round(1000 * float(t.get("w", np.nan)), 1), int(t["phase"]), r1(t["h"]), r1(gp), r1(t["o"])])

    def _contact_step(self, B: Bank, t: dict, mc: dict) -> np.ndarray | None:
        """One chunk of contact mc, its stage moved on from where the hand is (None: done). Stages: up (to a clear
        height), over (above the way in), pre (down to the way in), go (to the endpoint), grip / open, lift / retreat;
        reopen after an empty grip (mcheck)."""
        o = self.o
        h, R = np.asarray(t["h"], np.float64), np.asarray(t["R"], np.float64)
        n = max(1, min(int(self.replan_steps), 4))
        st, s = mc["stage"], int(mc["seg"])
        carry = 1.0 if mc["ph"] == 1 else -1.0
        if st in ("up", "over", "pre", "go"):
            if (str(t["obj_name"]), str(t["dst_name"])) != mc["key"] or int(t["phase"]) != mc["ph"]:
                return None                                 # (the target or the phase changed: done)
            shift = np.asarray(t["o"], np.float64) - B.s_o[s]
            pre = B.r_h[int(B.s_loc[s])] + shift
            if mc.get("zs") is None:                        # (the clear height, fixed when the contact begins)
                mc["zs"] = max(float(h[2]), float(pre[2]) + float(o["mclear"]))
            row = int(B.s_end[s]) if st == "go" else int(B.s_loc[s])
            gR = B.r_R[row].reshape(3, 3).astype(np.float64)
            fast = bool(o["mfast"]) and st in ("up", "over")
            if st == "up":
                gp, gR = np.array([h[0], h[1], mc["zs"]]), (gR if fast else R)
            elif st == "over":
                gp = np.array([pre[0], pre[1], mc["zs"]])
            else:
                gp = B.r_h[row] + shift
            dp, da = float(np.linalg.norm(gp - h)), float(np.linalg.norm(log_so3(gR @ R.T)))
            self._mc_note(mc, st, dp, da, t, gp)
            tol = {"up": 0.015, "over": 0.02 if o["mfast"] else 0.012, "pre": 0.012, "go": 0.006}[st]
            atol = 0.2 if (o["mfast"] and st == "over") else 0.12
            if st == "up" and float(np.linalg.norm((pre - h)[:2])) < 0.02:
                tol = np.inf                                # (already over the way in: straight down)
            hist = mc.setdefault("hist", [])
            hist.append(h.copy())
            stuck = len(hist) > STALL_STEPS and float(np.linalg.norm(hist[-1] - hist[-1 - STALL_STEPS])) < STALL_M
            if stuck and st == "go" and dp > STALL_CLOSE:
                return None
            if (dp < tol and (st == "up" or da < atol)) or mc["n"] >= 32 or stuck:
                nxt = {"up": "over", "over": "pre", "pre": "go", "go": "grip" if mc["ph"] == 0 else "open"}[st]
                mc["stage"], mc["n"], mc["hist"] = nxt, 0, []
                return self._contact_step(B, t, mc)
            mc["n"] += 1
            return servo_chunk(h, R, gp, gR, carry, 1, kp=SERVO_KP, rmax=1.0 if fast else SERVO_RMAX)
        if st == "reopen":
            self._mc_note(mc, st, 0.0, 0.0, t, h)
            left = MC_REOPEN - mc["n"]
            if left <= 0:
                mc["stage"], mc["n"], mc["zs"], mc["hist"] = "up", 0, None, []
                return self._contact_step(B, t, mc)
            k = min(left, n)
            mc["n"] += k
            out = np.zeros((k, 7))
            out[:, 6] = -1.0
            return out
        if st in ("grip", "open"):
            self._mc_note(mc, st, 0.0, 0.0, t, h)
            left = int(o["mclose"]) - mc["n"]
            if left <= 0:
                mc["stage"], mc["n"], mc["h0"] = ("lift" if st == "grip" else "retreat"), 0, h.copy()
                return self._contact_step(B, t, mc)
            k = min(left, n)
            out = np.zeros((k, 7))
            if o["mreplay"]:                               # (the memory's own actions from its endpoint on)
                e = int(B.s_end[s])
                a0, a1 = int(B.r_aidx[e]) + mc["n"], int(B.r_aend[e])
                mem = np.asarray(B.e_act[a0:min(a0 + k, a1)], np.float64)
                out[: len(mem), :6] = mem[:, :6]
            mc["n"] += k
            out[:, 6] = 1.0 if st == "grip" else -1.0
            return out
        if st in ("lift", "retreat"):
            gp = mc["h0"] + np.array([0.0, 0.0, float(o["mlift"]) if st == "lift" else 0.05])
            self._mc_note(mc, st, float(np.linalg.norm(gp - h)), 0.0, t, gp)
            if float(np.linalg.norm(gp - h)) < 0.01 or mc["n"] >= 16:
                k = (mc["key"][0], mc["key"][1], mc["ph"])
                if (o["mcheck"] and st == "lift" and float(t["w"]) <= MC_EMPTY
                        and self._mc_tries.get(k, 0) < o["mtries"]):
                    self._mc_tries[k] = self._mc_tries.get(k, 0) + 1    # (nothing in the hand: again, now)
                    mc["stage"], mc["n"] = "reopen", 0
                    return self._contact_step(B, t, mc)
                return None
            mc["n"] += 1
            return servo_chunk(h, R, gp, R, 1.0 if st == "lift" else -1.0, 1, kp=SERVO_KP, rmax=SERVO_RMAX)
        return None

    # ------------------------------------------------------------------ the pull (FG in the sampling)
    def _pull_goal(self, B: Bank, t: dict) -> dict | None:
        """pull=1: the poses this request is sampled pulled toward - the hand now and the endpoint moved with the
        target (the hand's turn and opening kept) - or None: no retrieval, within `near` of the endpoint or in the
        interaction stage, or (pullgate) on the memories' way or on the way to another thing the task still wants."""
        o = self.o
        self._why = None
        ret = self._retrieve(B, t)
        if ret is None:
            self._why = "noret"
            return None
        c_ret = ret["tau_ret"] / (ret["d_ret"] + ret["tau_ret"])
        gp, _ = ret["goal"]
        h, R, w = np.asarray(t["h"], float), np.asarray(t["R"], float), float(t["w"])
        far = float(np.linalg.norm(gp - h))
        if ret["inter"] or far < o["near"]:
            self._why = "near"
            return None
        if o["pullgate"] > 0 and 1.0 - c_ret < o["pullgate"]:
            self._why = "gate"
            return None
        if o["pullgate"] > 0:
            for an, dn, ao in t.get("alts") or []:
                if not np.all(np.isfinite(ao)):
                    continue
                ra = self._retrieve(B, {**t, "o": ao, "obj_name": an, "dst_name": dn, "phase": 0})
                if ra is not None and 1.0 - ra["tau_ret"] / (ra["d_ret"] + ra["tau_ret"]) < o["pullgate"]:
                    self._why = "alt"
                    return None
        return {"hand": np.concatenate([h, R.reshape(-1)]).astype(np.float32),
                "goal": np.concatenate([gp, R.reshape(-1), [w]]).astype(np.float32), "c_ret": float(c_ret),
                "far": far, "ret": ret}

    # ------------------------------------------------------------------ a request
    def _seeds(self) -> list[int]:
        own = int((self._seed * 1_000_003 + self._calls) % (2**31 - 1)) if self._seed is not None else 0
        return [own] + [int((own * 7919 + j) % (2**31 - 1)) for j in range(1, int(self.o["n"]))]

    def infer_chunk(self, obs: PolicyObs) -> np.ndarray:
        t = self._target() if self._sim is not None else None
        if t is not None and self._cal_diag and self._cal_diag[-1][0] and self._cal_diag[-1][3] is None:
            from raag.envs.libero.client.calib import point_error
            self._cal_diag[-1][3] = round(100 * point_error(*self._Mpair, t["o"]), 2)
        B = self._bank()
        can_guide = B is not None and t is not None and self.record is None and not self._untrusted
        if self.o["trace"] and t is None and self._sim is not None and self.record is None:
            self._dtrace.append({"q": int(self.stats["req"]), "t": int(self._lift["n"]) - 1 if self._lift else -1,
                                 "none": 1, "nd": len(getattr(self, "_done", ())), "np": len(self._plan or [])})
        element = {"observation/image": np.ascontiguousarray(obs.image, dtype=np.uint8),
                   "observation/wrist_image": np.ascontiguousarray(obs.wrist_image, dtype=np.uint8),
                   "observation/state": obs.state.astype(np.float64), "prompt": str(obs.instruction)}
        if (self.metadata or {}).get("needs_suite") and self.episode is not None:   # (OFT: the suite's action stats)
            element["__suite__"] = str(self.episode["base_suite"])
        if self.o["mcontact"] > 0 and can_guide:
            mchunk = self._contact(B, t)
            if mchunk is not None:
                return self._own_chunk(mchunk)
        pg = self._pull_goal(B, t) if (self.o["pull"] and can_guide and not self._mixed) else None
        if pg is not None:
            element["__noise_seed__"] = self._seeds()[0]
            if self.o["rts"] > 0:                # (the matched memory's own actions injected at t0)
                mem = np.asarray(pg["ret"]["mem_act"], np.float32)
                element["__init_chunk__"] = mem[:, :7] if len(mem) else np.zeros((1, 7), np.float32)
                element["__t0__"] = np.float32(self.o["rts"])
            elif self.o["fusew"] <= 0:
                element["__hand__"], element["__goal__"] = pg["hand"], pg["goal"]
            self._calls += 1
            reply = self._client.infer(element)
            chunk = np.asarray(reply["actions"], np.float64)
            if self.o["fusew"] > 0:
                chunk = self._fuse_toward(chunk, pg["hand"][:3], pg["goal"][:3])
            self.stats["req"] += 1
            self.stats["guided"] += 1
            self.stats["pulled"] += 1
            self._pull_step = self._lift["n"] if self._lift else -99
            if self.o["trace"]:
                self._dtrace.append({"s": len(self.stats["g"]), "ph": int(t["phase"]), "cr": round(pg["c_ret"], 3),
                                     "dt": round(pg["far"], 3), "op": 2, "dr": round(float(pg["ret"]["d_ret"]), 4),
                                     **self._where(t, pg["ret"])})
            self.exec_len = self.replan_steps
            self._last = chunk[self.replan_steps - 1]
            return chunk
        seeds = self._seeds() if can_guide else self._seeds()[:1]
        element["__seeds__"] = np.asarray(seeds, np.int64)
        element["__embed__"] = bool(can_guide or self.record is not None)
        step = len(self._trace["hand"]) - 1 if self._trace is not None else -1
        self._calls += 1
        reply = self._client.infer(element)
        cands = np.asarray(reply["cands"], np.float64)
        z = np.asarray(reply["embed"], np.float32) if "embed" in reply else None
        chunk, n_exec = cands[0], self.replan_steps
        self.stats["req"] += 1
        if can_guide:
            self.stats["guided"] += 1
            chunk, n_exec = self._guided(B, t, cands, z, chunk, n_exec)
        if self._trace is not None:
            e = {"step": step, "z": z if z is not None else np.zeros(1, np.float32)}
            if t is not None:
                e.update({"pred": t["step"], "phase": t["phase"], "obj": t["obj_name"], "dst": t["dst_name"],
                          "o": t["o"], "o_obj": t["o_obj"], "o_dst": t["o_dst"]})
            self._trace["dec"].append(e)
            self._trace["act"].extend(list(chunk[:n_exec, :7]))
        self.exec_len = n_exec
        self._last = chunk[n_exec - 1]
        return chunk

    def _fuse_toward(self, chunk: np.ndarray, p0, gp) -> np.ndarray:
        """fusew=w: each executed step's position command a <- (1 - w) a + w u, u the command that brings the hand
        straight to the endpoint by the chunk's end (taken anew from where the chunk has brought it, scaled within
        [-1, 1]); turning and the gripper stay the policy's."""
        w = float(self.o["fusew"])
        out = np.array(chunk, np.float64, copy=True)
        p, g = np.asarray(p0, np.float64).copy(), np.asarray(gp, np.float64)
        H = min(len(out), int(self.replan_steps))
        for k in range(H):
            u = (g - p) / (GAIN_POS * (H - k))
            m = float(np.abs(u).max())
            if m > 1.0:
                u = u / m
            out[k, :3] = (1.0 - w) * out[k, :3] + w * u
            p = p + GAIN_POS * out[k, :3]
        return out

    def _guided(self, B: Bank, t: dict, cands: np.ndarray, z, chunk: np.ndarray, n_exec: int):
        """CG and geometric selection: the candidate and prefix to carry out."""
        o = self.o
        ret = self._retrieve(B, t)
        if ret is None:
            return chunk, n_exec
        c_ret = ret["tau_ret"] / (ret["d_ret"] + ret["tau_ret"])
        c_risk, _ = self._risk(B, z) if z is not None else (float("nan"), 0.0)
        g = c_risk * c_ret
        self.stats["g"].append(float(g) if np.isfinite(g) else -1.0)
        self.stats["c_risk"].append(float(c_risk))
        self.stats["c_ret"].append(float(c_ret))
        self.stats["d_ret"].append(float(ret["d_ret"]))
        self.stats["phase"].append(int(ret["inter"]))
        rec = None
        if o["trace"]:
            h = np.asarray(t["h"], float)
            oth = t.get("others") or {}
            near = min(((float(np.linalg.norm(v - h)), k) for k, v in oth.items()), default=(float("nan"), ""))
            rec = {"s": len(self.stats["g"]), "ph": int(t["phase"]), "in": int(ret["inter"]),
                   "dr": round(float(ret["d_ret"]), 4), "cr": round(float(c_ret), 3), "ck": round(float(c_risk), 3),
                   "g": round(float(g), 3), "dt": round(float(np.linalg.norm(np.asarray(t["o"], float) - h)), 3),
                   "no": near[1], "dn": round(near[0], 3) if np.isfinite(near[0]) else None,
                   "hz": round(float(h[2]), 3), "op": 0, "pw": self._why, **self._where(t, ret)}
            self._dtrace.append(rec)
        if not np.isfinite(g) or g < o["gate"] or (ret["inter"] and not o["inter"]):
            return chunk, n_exec
        if rec is not None:
            rec["op"] = 1
        self.stats["open"] += 1
        if o["fixh"] > 0:                         # (the policy's own chunk, a fixed prefix)
            self.stats["chosen_own"] += 1
            return chunk, int(max(1, min(o["fixh"], self.replan_steps)))
        pool = [("own", c) if i == 0 else ("draw", c) for i, c in enumerate(cands)]
        hmax = int(o["hint"] if ret["inter"] else o["hloc"])
        hmax = max(1, min(hmax, self.replan_steps, cands.shape[1]))
        gp, gR = ret["goal"]
        p0, R0 = t["h"], t["R"]
        o_now, r_star = np.asarray(t["o"], np.float64), ret["r_star"]
        best = (np.inf, 0, hmax)
        if o["pick"] == "own":
            which = [0]
        elif o["pick"] == "random":
            rng = np.random.default_rng((((self._seed or 0) * 1_000_003 + self._calls) * 7 + 17) % (2**31 - 1))
            which = [int(rng.integers(len(pool)))]
        else:
            which = range(len(pool))
        for i in which:
            path = hand_path(pool[i][1], p0, R0, hmax)
            for h in range(1, len(path) + 1):
                p, R = path[h - 1]
                if o["sel"] == "rel":
                    dd = float(np.linalg.norm(R.T @ (o_now - p) - r_star))
                else:
                    dd = pose_dist(p, R, gp, gR)
                if dd < best[0]:
                    best = (dd, i, h)
        dd, i, h = best
        kind = pool[i][0]
        self.stats["dgoal"].append(dd)
        self.stats["chosen_" + kind] += 1
        if rec is not None:
            rec["ch"], rec["h"] = kind, int(h)
        return np.asarray(pool[i][1], np.float64), int(h)
