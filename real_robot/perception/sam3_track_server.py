"""SAM 3 per-frame tracking service for the simulated benchmarks (RAAG_PERCEPTION=sam3track).

OpenVLA-OFT and SAM 3 need incompatible Transformers versions, so the simulator side posts its frames here
(run this module with the SAM 3 environment, e.g. .venv-gsam2). Nothing here reads the simulator: every mask
comes from SAM 3 on the RGB frame.

One slot per (eval process, environment). A slot holds one SAM 3 video session per role (the object and the
receptacle), opened on the first frame of an episode and seeded with the role's phrase:

  * first frame: SAM 3 detects every instance of the phrase; the highest-scoring one is picked (the presence
    prior of the first-frame identification protocol, no score threshold) and its tracker object id is locked;
  * every later frame is pushed to the same session -- sam3_tracker.Sam3Stream, the streaming path the real robot
    uses -- and the locked instance's mask is returned;
  * if the locked id is not among the frame's instances, the instance covering (else with its mask centroid
    nearest, within --reacquire-frac of the image diagonal) the role's hint or its last seen centroid is taken
    and locked instead; with none the role is reported lost for the frame (mask null), which the simulator side
    treats like an object that is not visible;
  * a hint (pixel) for a role overrides the presence prior at lock time: the caller's own first-frame choice
    among identical copies, or, for a second camera, where the first camera's instance projects;
  * roles are per request: a role first asked for opens its session on that frame, and only the roles asked
    for are pushed (reset drops every role of the slot).

    POST /track  {"slot": str, "reset": bool, "hw": [H, W], "rgb": base64 of the raw uint8 H*W*3 frame,
                  "roles": {"obj": phrase, "tgt": phrase}, "hints": {role: [u, v]} (optional)}
              -> {"obj": {"mask": base64 of np.packbits(mask) | null, "score": float, "id": int | null,
                          "event": "picked" | "kept" | "reacquired" | "lost"}, "tgt": {...}, "ms": float}
    POST /close  {"slot": str}
    GET  /health -> {"ok": true, "model": path, "dtype": str, "slots": int}
    GET  /stats  -> event counts per role

    python -m real_robot.perception.sam3_track_server --model <SAM 3 snapshot> --port 18711
"""

from __future__ import annotations

import argparse
import base64
import json
import threading
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from .sam3_tracker import Sam3Tracker, Sam3TrackerConfig


def _centroid(mask):
    ys, xs = np.nonzero(mask)
    return None if xs.size == 0 else (float(xs.mean()), float(ys.mean()))


def _pack(mask):
    return None if mask is None else base64.b64encode(np.packbits(mask.astype(bool).reshape(-1))).decode("ascii")


class _Role:
    """One role's tracking state in one slot (one episode)."""

    def __init__(self, stream, phrase):
        self.stream = stream
        self.phrase = phrase
        self.locked = None      # tracker object id of the picked instance
        self.last_c = None      # last seen mask centroid of the locked instance (px)


class Sam3TrackService:
    def __init__(self, model_path, device="cuda", dtype="bfloat16", reacquire_frac=0.08):
        self.tracker = Sam3Tracker(Sam3TrackerConfig(model_path=model_path, device=device, dtype=dtype))
        self.model_path = model_path
        self.dtype = dtype
        self.reacquire_frac = float(reacquire_frac)
        self.slots: dict[str, dict[str, _Role]] = {}
        self.events = {"obj": Counter(), "tgt": Counter()}
        self.lock = threading.Lock()

    def close(self, slot):
        with self.lock:
            self.slots.pop(slot, None)

    def _step_role(self, role: _Role, rgb, diag, hint=None):
        cands = list(role.stream.push(rgb).candidates)
        radius = self.reacquire_frac * diag

        def near(pt):
            # the highest-scoring instance whose mask covers the point, else the nearest centroid within radius
            h, w = rgb.shape[:2]
            u, v = int(min(max(pt[0], 0), w - 1)), int(min(max(pt[1], 0), h - 1))
            for c in cands:
                if c.mask[v, u]:
                    return c
            best, bd = None, np.inf
            for c in cands:
                cc = _centroid(c.mask)
                d = np.inf if cc is None else float(np.hypot(cc[0] - pt[0], cc[1] - pt[1]))
                if d < bd:
                    best, bd = c, d
            return best if bd <= radius else None

        if role.locked is None:
            # nothing locked yet: the hint picks the instance, else the best-scoring one (presence prior)
            c = near(hint) if hint is not None else (cands[0] if cands else None)
            if c is None:
                return None, 0.0, None, "lost"
            role.locked, role.last_c = c.object_id, _centroid(c.mask)
            return c.mask, c.score, c.object_id, "picked"
        for c in cands:
            if c.object_id == role.locked:
                cc = _centroid(c.mask)
                if cc is not None:
                    role.last_c = cc
                    return c.mask, c.score, c.object_id, "kept"
        # the locked instance is gone this frame: re-acquire near the hint, else near its last position
        pt = hint if hint is not None else role.last_c
        c = near(pt) if (cands and pt is not None) else None
        if c is not None:
            role.locked, role.last_c = c.object_id, _centroid(c.mask)
            return c.mask, c.score, c.object_id, "reacquired"
        return None, 0.0, role.locked, "lost"

    def track(self, req):
        t0 = time.monotonic()
        h, w = int(req["hw"][0]), int(req["hw"][1])
        rgb = np.frombuffer(base64.b64decode(req["rgb"]), np.uint8)
        if rgb.size != h * w * 3:
            raise ValueError(f"frame has {rgb.size} bytes, expected {h}x{w}x3")
        rgb = rgb.reshape(h, w, 3).copy()
        diag = float(np.hypot(h, w))
        slot = str(req["slot"])
        hints = req.get("hints") or {}
        with self.lock:
            if req.get("reset") or slot not in self.slots:
                self.slots[slot] = {}      # a new episode: every role starts fresh
            roles = self.slots[slot]
            for r, p in req["roles"].items():
                if r not in roles:         # a role first asked for now opens its session on this frame
                    roles[r] = _Role(self.tracker.start_stream(str(p), (h, w)), str(p))
            out = {}
            for r in req["roles"]:
                mask, score, oid, ev = self._step_role(roles[r], rgb, diag, hints.get(r))
                self.events.setdefault(r, Counter())[ev] += 1
                out[r] = {"mask": _pack(mask), "score": float(score),
                          "id": None if oid is None else int(oid), "event": ev}
        out["ms"] = 1000.0 * (time.monotonic() - t0)
        return out


def _handler(service: Sam3TrackService):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):   # quiet: one line per request would flood the job log
            pass

        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {"ok": True, "model": service.model_path, "dtype": service.dtype,
                                 "slots": len(service.slots)})
            elif self.path == "/stats":
                self._send(200, {r: dict(c) for r, c in service.events.items()})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                if self.path == "/track":
                    self._send(200, service.track(req))
                elif self.path == "/close":
                    service.close(str(req["slot"]))
                    self._send(200, {"ok": True})
                else:
                    self._send(404, {"error": "not found"})
            except Exception as e:  # noqa: BLE001 -- the client raises on any error reply
                self._send(500, {"error": f"{type(e).__name__}: {e}"})
    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="SAM 3 snapshot directory (facebook/sam3 layout)")
    ap.add_argument("--port", type=int, default=18711)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--reacquire-frac", type=float, default=0.08,
                    help="re-acquire a lost instance only within this fraction of the image diagonal")
    a = ap.parse_args()
    service = Sam3TrackService(a.model, a.device, a.dtype, a.reacquire_frac)
    srv = ThreadingHTTPServer((a.host, a.port), _handler(service))
    print(f"[sam3track] serving {a.model} ({a.dtype}) on {a.host}:{a.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
