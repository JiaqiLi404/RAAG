"""The robot computer's dashboard of RAAG: the first frame with SAM 3's mask, the recalled memory's frames, each query's
frame with the selected path, and the decision's diagnostics. The inference computer sends what is not here: masks, pixels
and paths (``deploy/rollout``).
"""

from __future__ import annotations

import json
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np

from .deploy.wire import decode_png

_HTML = r"""
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RAAG live view (SO101)</title>
<style>
  :root { color-scheme: dark; font-family: "Segoe UI", "Microsoft YaHei", sans-serif; }
  body { margin: 0; background: #11151b; color: #e8edf3; }
  main { max-width: 1500px; margin: 0 auto; padding: 16px; }
  header { display:flex; align-items:baseline; justify-content:space-between; gap:12px; flex-wrap:wrap; }
  h1 { margin:0 0 4px; font-size:22px; font-weight:600; }
  #status { color:#9eb0c2; font-size:13px; }
  .grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:12px; margin-top:14px; }
  figure, section { margin:0; background:#1a2029; border:1px solid #303946; border-radius:8px; overflow:hidden; }
  figcaption, h2 { margin:0; padding:9px 12px; font-size:14px; font-weight:600; background:#202833; }
  figure img { display:block; width:100%; aspect-ratio:16/9; object-fit:contain; background:#080a0d; }
  .lower { display:grid; grid-template-columns:minmax(0,1.15fr) minmax(300px,.85fr); gap:12px; margin-top:12px; }
  #metrics { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:7px 16px; padding:12px; }
  .metric { min-width:0; }
  .metric span { display:block; color:#8fa2b6; font-size:12px; }
  .metric b { display:block; font-size:14px; font-weight:500; overflow-wrap:anywhere; }
  #geometry { width:100%; height:310px; display:block; background:#11161d; }
  .legend { padding:8px 12px 12px; color:#9eb0c2; font-size:12px; }
  @media (max-width:850px) { .grid,.lower { grid-template-columns:1fr; } }
</style>
</head>
<body><main>
  <header><div><h1>RAAG live view (SO101)</h1><div id="status">Waiting for the first-frame detection...</div></div><div id="clock"></div></header>
  <div class="grid">
    <figure><figcaption>Live first frame · SAM3 detection</figcaption><img id="live_first" alt="SAM3 first-frame mask"></figure>
    <figure><figcaption>Retrieved memory · matched frame</figcaption><img id="memory_match" alt="Retrieved memory matched frame"></figure>
    <figure><figcaption>Current policy query · selected path</figcaption><img id="live_current" alt="Current policy query and selected trajectory"></figure>
    <figure><figcaption>Retrieved memory · pre-contact endpoint</figcaption><img id="memory_endpoint" alt="Retrieved memory endpoint frame"></figure>
  </div>
  <div class="lower">
    <section><h2>This decision</h2><div id="metrics"></div></section>
    <section><h2>Base frame XY (top view)</h2><svg id="geometry" viewBox="0 0 560 310" role="img" aria-label="Object, current gripper, recalled target and selected action path"></svg><div class="legend">● object  ● current gripper  × recalled gripper target  — selected VLA/FK path</div></section>
  </div>
</main>
<script>
let revision = -1;
const metricKeys = [
  ["stage","stage"], ["mode","selection mode"], ["object","object"], ["phrase","SAM3 prompt"],
  ["sam3_score","SAM3 score"], ["sam3_candidates","candidate instances"],
  ["memory_name","retrieved memory"], ["memory_episode","demonstration episode"],
  ["matched_frame","matched frame"], ["endpoint_frame","pre-contact endpoint frame"],
  ["retrieval_distance","retrieval distance"], ["retrieval_confidence","retrieval confidence"],
  ["current_target_xyz_error_m","current XYZ error"], ["current_target_xy_error_m","current XY error"],
  ["current_target_z_error_m","current height error"],
  ["current_target_orientation_error_deg","current orientation error (deg)"],
  ["best_guided_error_m","best guided error"],
  ["actual_guided_improvement_m","geometric improvement"], ["guidance_applied","RAAG action used"],
  ["localization_geometry_reached","pre-contact pose reached"], ["vla_close_ready","OFT close planned"],
  ["vla_close_step","OFT first close step"], ["vla_decisive_close_step","OFT decisive close step"],
  ["interaction_close_extended","extended through the close"],
  ["gripper_control_owner","gripper owner"], ["distant_gripper_close_suppressed","distant close suppressed"],
  ["gripper_release_latched","gripper handed to OFT"], ["gripper_release_distance_m","gripper hand-off distance"],
  ["selected_prefix_len","executed prefix length"], ["constrained_token_count","changed action tokens"],
  ["fallback_reason","fallback reason"],
  ["policy_log_probability","policy log-prob"], ["query_count","policy query"],
  ["memory_action_executed","memory action executed"], ["updated_at","updated at"]
];
function fmt(v,k) {
  if (v === undefined || v === null) return "—";
  if (typeof v === "number") {
    if (k.endsWith("_m")) return (v*1000).toFixed(1)+" mm";
    return Number.isInteger(v) ? String(v) : v.toFixed(4);
  }
  if (typeof v === "boolean") return v ? "yes" : "no";
  return String(v);
}
function metrics(s) {
  const root=document.getElementById("metrics"); root.replaceChildren();
  for (const [key,label] of metricKeys) {
    const d=document.createElement("div"); d.className="metric";
    const a=document.createElement("span"); a.textContent=label;
    const b=document.createElement("b"); b.textContent=fmt(s[key],key);
    d.append(a,b); root.append(d);
  }
}
function geometry(s) {
  const svg=document.getElementById("geometry");
  const obj=s.object_ground_xy, cur=s.current_eef_xyz, tgt=s.target_eef_xyz;
  const path=(s.guided_eef_path||[]).filter(p=>p && p.length>=2);
  const pts=[]; if(obj)pts.push(obj); if(cur)pts.push(cur); if(tgt)pts.push(tgt); pts.push(...path);
  if (!pts.length) { svg.innerHTML='<text x="20" y="35" fill="#9eb0c2">Waiting for calibrated geometry...</text>'; return; }
  let xs=pts.map(p=>p[0]), ys=pts.map(p=>p[1]);
  let xmin=Math.min(...xs), xmax=Math.max(...xs), ymin=Math.min(...ys), ymax=Math.max(...ys);
  const px=Math.max(.035,(xmax-xmin)*.25), py=Math.max(.035,(ymax-ymin)*.25);
  xmin-=px; xmax+=px; ymin-=py; ymax+=py;
  const X=x=>45+(x-xmin)/(xmax-xmin)*485, Y=y=>270-(y-ymin)/(ymax-ymin)*225;
  let out='<rect x="45" y="20" width="485" height="250" fill="none" stroke="#34404d"/>';
  for(let i=0;i<5;i++){const x=45+i*121.25,y=20+i*62.5;out+=`<line x1="${x}" y1="20" x2="${x}" y2="270" stroke="#252e38"/><line x1="45" y1="${y}" x2="530" y2="${y}" stroke="#252e38"/>`;}
  if(path.length){out+=`<polyline points="${path.map(p=>`${X(p[0])},${Y(p[1])}`).join(' ')}" fill="none" stroke="#63c7ff" stroke-width="3"/>`; path.forEach((p,i)=>out+=`<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="4" fill="#63c7ff"><title>action ${i}</title></circle>`);}
  if(obj)out+=`<circle cx="${X(obj[0])}" cy="${Y(obj[1])}" r="9" fill="#ff8b4a"/><text x="${X(obj[0])+12}" y="${Y(obj[1])+4}" fill="#e8edf3">object</text>`;
  if(cur)out+=`<circle cx="${X(cur[0])}" cy="${Y(cur[1])}" r="8" fill="#64d98b"/><text x="${X(cur[0])+11}" y="${Y(cur[1])+4}" fill="#e8edf3">current</text>`;
  if(tgt)out+=`<path d="M${X(tgt[0])-8},${Y(tgt[1])-8} L${X(tgt[0])+8},${Y(tgt[1])+8} M${X(tgt[0])+8},${Y(tgt[1])-8} L${X(tgt[0])-8},${Y(tgt[1])+8}" stroke="#ffdf69" stroke-width="4"/><text x="${X(tgt[0])+11}" y="${Y(tgt[1])+4}" fill="#e8edf3">memory target</text>`;
  out+=`<text x="280" y="300" text-anchor="middle" fill="#9eb0c2">base X/Y · metres</text>`; svg.innerHTML=out;
}
async function tick(){
  try {
    const r=await fetch('/api/state',{cache:'no-store'}); const s=await r.json();
    document.getElementById('status').textContent=s.status||'RAAG running';
    document.getElementById('clock').textContent=s.updated_at||'';
    if(s.revision!==revision){revision=s.revision; for(const id of ['live_first','memory_match','live_current','memory_endpoint']) document.getElementById(id).src=`/image/${id}.png?v=${revision}`; metrics(s); geometry(s);}
  } catch(e) { document.getElementById('status').textContent='Frontend not connected or restarting'; }
}
setInterval(tick,500); tick();
</script></body></html>
"""


def _png_bytes(rgb: np.ndarray) -> bytes:
    import cv2

    ok, encoded = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("failed to encode RAAG debug image")
    return encoded.tobytes()


def _placeholder(text: str, shape: tuple[int, int] = (720, 1280)) -> np.ndarray:
    import cv2

    image = np.full((*shape, 3), 20, dtype=np.uint8)
    cv2.putText(
        image,
        text,
        (45, shape[0] // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (190, 205, 220),
        2,
    )
    return image


def _mask_overlay(image: np.ndarray, mask: np.ndarray, label: str) -> np.ndarray:
    import cv2

    result = np.asarray(image, dtype=np.uint8).copy()
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != result.shape[:2]:
        raise ValueError(f"mask {mask.shape} does not match image {result.shape[:2]}")
    colour = np.asarray([255, 92, 35], dtype=np.float32)
    result[mask] = (0.55 * result[mask] + 0.45 * colour).astype(np.uint8)
    ys, xs = np.where(mask)
    if len(xs):
        centre = (int(np.mean(xs)), int(np.mean(ys)))
        cv2.rectangle(
            result,
            (int(xs.min()), int(ys.min())),
            (int(xs.max()), int(ys.max())),
            (255, 220, 50),
            3,
        )
        cv2.drawMarker(result, centre, (60, 255, 255), cv2.MARKER_CROSS, 28, 3)
    cv2.putText(
        result, label, (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2
    )
    return result


def _point(
    image: np.ndarray, uv: np.ndarray, colour: tuple[int, int, int], label: str
) -> None:
    import cv2

    uv = np.asarray(uv, dtype=np.float64).reshape(2)
    if not np.all(np.isfinite(uv)):
        return
    if np.max(np.abs(uv)) <= 1.5:
        uv = uv * np.asarray([image.shape[1], image.shape[0]])
    x, y = int(round(uv[0])), int(round(uv[1]))
    if not (0 <= x < image.shape[1] and 0 <= y < image.shape[0]):
        return
    cv2.circle(image, (x, y), 10, colour, 3)
    cv2.putText(
        image, label, (x + 12, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.75, colour, 2
    )


def recording_root(recording: str | None) -> Path:
    """The LeRobot dataset a memory was built from: the folder it names among the datasets, else the key SO101_LEROBOT."""
    from raag import paths

    root = Path(paths.path("SO101_OUTPUTS")) / "datasets" / str(recording)
    return root if recording and root.is_dir() else Path(paths.path("SO101_LEROBOT"))


def _extract_episode_frames(
    episode: int, indices: tuple[int, int], recording: str | None = None
) -> dict[int, np.ndarray]:
    from real_robot.perception.lerobot_frames import LeRobotVideoIndex
    from real_robot.so101 import TOP_CAMERA

    wanted = set(indices)
    result: dict[int, np.ndarray] = {}
    videos = LeRobotVideoIndex(recording_root(recording), camera=TOP_CAMERA)
    for index, frame in enumerate(videos.frames(episode)):
        if index in wanted:
            result[index] = frame
        if len(result) == len(wanted):
            break
    missing = wanted - set(result)
    if missing:
        raise IndexError(f"episode {episode} has no memory frames {sorted(missing)}")
    return result


class _ReusableServer(ThreadingHTTPServer):
    allow_reuse_address = True


class RaagDebugView:
    """Thread-safe dashboard state and its localhost HTTP server."""

    def __init__(self, host: str, port: int, auto_open_browser: bool = True):
        self.host = str(host)
        self.port = int(port)
        self.enabled = True
        self._lock = threading.RLock()
        self._state: dict[str, Any] = {
            "revision": 0,
            "status": "Waiting for the first-frame detection...",
            "updated_at": time.strftime("%H:%M:%S"),
        }
        blank = _png_bytes(_placeholder("Waiting for RAAG first frame"))
        self._images = dict.fromkeys(
            ("live_first", "memory_match", "live_current", "memory_endpoint"), blank
        )

        view = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args: object) -> None:
                return

            def _send(self, payload: bytes, content_type: str) -> None:
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(payload)

            def do_GET(self) -> None:  # noqa: N802
                path = urlparse(self.path).path
                if path == "/":
                    self._send(_HTML.encode("utf-8"), "text/html; charset=utf-8")
                    return
                if path == "/api/state":
                    with view._lock:
                        payload = json.dumps(view._state, ensure_ascii=False).encode(
                            "utf-8"
                        )
                    self._send(payload, "application/json; charset=utf-8")
                    return
                if path.startswith("/image/") and path.endswith(".png"):
                    name = Path(path).stem
                    with view._lock:
                        payload = view._images.get(name)
                    if payload is not None:
                        self._send(payload, "image/png")
                        return
                self.send_error(404)

        try:
            self._server = _ReusableServer((self.host, self.port), Handler)
        except OSError as exc:
            self.enabled = False
            print(
                f"[RAAG viz] disabled: cannot bind http://{self.host}:{self.port}: {exc}",
                flush=True,
            )
            return
        self.port = int(self._server.server_address[1])
        threading.Thread(
            target=self._server.serve_forever, name="raag-debug-view", daemon=True
        ).start()
        url = f"http://{self.host}:{self.port}/"
        print(f"[RAAG viz] live dashboard: {url}", flush=True)
        if auto_open_browser:
            threading.Timer(0.4, lambda: webbrowser.open(url)).start()

    def _publish(
        self, state: dict[str, Any], images: dict[str, np.ndarray], output_dir: Path
    ) -> None:
        if not self.enabled:
            return
        now = time.strftime("%H:%M:%S")
        encoded = {key: _png_bytes(value) for key, value in images.items()}
        with self._lock:
            self._images.update(encoded)
            self._state.update(state)
            self._state["updated_at"] = now
            self._state["revision"] = int(self._state.get("revision", 0)) + 1
            snapshot = dict(self._state)
            panels = {key: self._images[key] for key in self._images}
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "raag_debug_state.json").write_text(
            json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self._save_mosaic(panels, output_dir / "raag_debug_latest.png")

    @staticmethod
    def _save_mosaic(encoded: dict[str, bytes], path: Path) -> None:
        import cv2

        labels = {
            "live_first": "LIVE FIRST + SAM3",
            "memory_match": "MEMORY MATCH",
            "live_current": "CURRENT QUERY + SELECTED PATH",
            "memory_endpoint": "MEMORY PRE-CONTACT ENDPOINT",
        }
        tiles = []
        for key in ("live_first", "memory_match", "live_current", "memory_endpoint"):
            bgr = cv2.imdecode(
                np.frombuffer(encoded[key], dtype=np.uint8), cv2.IMREAD_COLOR
            )
            bgr = cv2.resize(bgr, (640, 360), interpolation=cv2.INTER_AREA)
            cv2.rectangle(bgr, (0, 0), (640, 38), (15, 20, 27), -1)
            cv2.putText(
                bgr,
                labels[key],
                (14, 27),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (235, 240, 245),
                2,
            )
            tiles.append(bgr)
        mosaic = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
        cv2.imwrite(str(path), mosaic)

    def show_recall(self, live_image: np.ndarray, recalled: dict[str, Any], output_dir: Path) -> None:
        """The first frame and the recalled success, from the answer that started the rollout (never raises)."""
        try:
            self._show_recall(live_image, recalled["details"], recalled["view"], output_dir)
        except Exception as exc:  # noqa: BLE001 - what is only shown must not stop the arm
            print(f"[RAAG viz] failed to show the recalled memory: {type(exc).__name__}: {exc}", flush=True)

    def _show_recall(
        self, live_image: np.ndarray, details: dict[str, Any], view: dict[str, Any] | None, output_dir: Path
    ) -> None:
        state = dict(details)
        state.update(
            {
                "status": "First-frame detection and retrieval done; waiting for the policy",
                "stage": "localize",
                "mode": "initial_retrieval",
                "guided_eef_path": [],
                "query_count": 0,
                "memory_action_executed": False,
            }
        )
        if view is None:
            self._publish(state, {"live_first": np.asarray(live_image, dtype=np.uint8)}, output_dir)
            return
        first = _mask_overlay(live_image, decode_png(view["mask"]), "SAM3 first-frame object")
        _point(first, view["current_pixel"], (70, 255, 120), "current gripper")
        _point(first, view["target_pixel"], (255, 225, 80), "recalled target")
        panels = {"live_first": first, "live_current": first.copy()}
        state.update(current_eef_xyz=view["current_eef_xyz"], target_eef_xyz=details["target_eef_xyz"])
        if view["memory"] is not None:
            self._memory_panels(view["memory"], live_image.shape, panels, state)
        self._publish(state, panels, output_dir)

    @staticmethod
    def _memory_panels(
        memory: dict[str, Any], live_shape: tuple[int, ...], panels: dict[str, np.ndarray], state: dict[str, Any]
    ) -> None:
        """The recalled memory's matched frame and its endpoint, with the object's mask and the gripper."""
        matched, endpoint = memory["frames"]
        label = f"episode {memory['episode']}"
        if "images" in memory:   # a memory of a simulation brings its frames
            label = f"{memory['source']} {label}"
            images = [decode_png(image) for image in memory["images"]]
        else:
            try:
                frames = _extract_episode_frames(memory["episode"], (matched, endpoint), memory["recording"])
                images = [frames[matched], frames[endpoint]]
            except (FileNotFoundError, ImportError):   # the recording is not on this computer: the masks alone
                images = [np.zeros(live_shape, dtype=np.uint8)] * 2
                label += " (its recording is not on this computer)"
        for name, frame, image, mask, grip in zip(
            ("memory_match", "memory_endpoint"), memory["frames"], images, memory["masks"], memory["grips"], strict=True
        ):
            panels[name] = _mask_overlay(image, decode_png(mask), f"{label} / frame {frame}")
            _point(panels[name], grip, (70, 255, 120), "memory gripper")
        state.update(
            {
                "memory_name": memory["name"],
                "memory_episode": memory["episode"],
                "memory_source": label,
                "memory_endpoint_eef_xyz": memory["endpoint_eef_xyz"],
            }
        )

    def show_decision(self, live_image: np.ndarray, answer: dict[str, Any], output_dir: Path) -> None:
        """The current frame with the path of the selected actions, from an ``/act`` answer (never raises)."""
        try:
            self._show_decision(live_image, dict(answer["diagnostic"]), answer["view"], output_dir)
        except Exception as exc:  # noqa: BLE001 - what is only shown must not stop the arm
            print(f"[RAAG viz] failed to show the decision: {type(exc).__name__}: {exc}", flush=True)

    def _show_decision(
        self, live_image: np.ndarray, diagnostic: dict[str, Any], view: dict[str, Any] | None, output_dir: Path
    ) -> None:
        import cv2

        image = np.asarray(live_image, dtype=np.uint8).copy()
        view = view or {}
        pixels = [view.get("current_pixel", [np.nan, np.nan]), *view.get("path_pixels", [])]
        valid = [np.asarray(p) for p in pixels if np.all(np.isfinite(p))]
        for a, b in zip(valid, valid[1:]):
            cv2.line(
                image,
                tuple(np.rint(a).astype(int).tolist()),
                tuple(np.rint(b).astype(int).tolist()),
                (80, 200, 255),
                4,
            )
        for index, pixel in enumerate(valid[1:]):
            xy = tuple(np.rint(pixel).astype(int).tolist())
            cv2.circle(image, xy, 7, (80, 200, 255), -1)
            cv2.putText(
                image,
                str(index),
                (xy[0] + 8, xy[1] - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (80, 200, 255),
                2,
            )
        if "current_pixel" in view:
            _point(image, view["current_pixel"], (70, 255, 120), "current gripper")
            _point(image, view["target_pixel"], (255, 225, 80), "recalled target")
        cv2.putText(
            image,
            f"query {view.get('query_count', '')}: {diagnostic.get('mode', '')}",
            (24, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
        )

        update = dict(diagnostic)
        update.update(
            {
                "status": (
                    "RAAG linear blend: policy step and servo step toward the recalled endpoint"
                    f" (weight {float(diagnostic.get('blend_weight') or 0.0):.2f})"
                    if diagnostic.get("mode") == "raag_linear_blend"
                    else "Pre-contact pose reached; executing the policy's close"
                    if diagnostic.get("interaction_close_extended")
                    else "Gripper handed to OFT; RAAG still guides the arm"
                    if diagnostic.get("gripper_control_owner") == "oft"
                    and diagnostic.get("stage") == "localize"
                    else "RAAG suppresses distant closes; OFT chooses the opening"
                    if diagnostic.get("distant_gripper_close_suppressed")
                    else "Pre-contact pose reached; OFT re-queries every few steps"
                    if diagnostic.get("stage") == "direct_after_localize"
                    else "No improving RAAG prefix; executing the safe OFT top-1"
                    if diagnostic.get("mode") == "raag_fallback_safe_top1"
                    else "RAAG changed the action selection"
                    if diagnostic.get("guidance_applied")
                    else "In the pre-contact region; the policy acts unchanged"
                ),
            }
        )
        for key in ("query_count", "current_eef_xyz", "target_eef_xyz", "object_ground_xy", "guided_eef_path"):
            if key in view:
                update[key] = view[key]
        self._publish(update, {"live_current": image}, output_dir)


def save_recall(output_dir: Path, live_image: np.ndarray, recalled: dict[str, Any]) -> None:
    """Beside the rollout's log: what RAAG found in the first frame and recalled, and the frame with the mask."""
    import cv2

    output_dir.mkdir(parents=True, exist_ok=True)
    details = dict(recalled["details"])
    view = recalled.get("view")
    if view is not None:
        path = output_dir / "sam3_first_frame_selected.png"
        overlay = _mask_overlay(live_image, decode_png(view["mask"]), "SAM3 first-frame object")
        cv2.imwrite(str(path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        details["overlay"] = str(path)
    (output_dir / "raag_initialization.json").write_text(
        json.dumps(details, ensure_ascii=False, indent=2), encoding="utf-8"
    )


_VIEWS: dict[tuple[str, int], RaagDebugView] = {}
_VIEWS_LOCK = threading.Lock()


def get_raag_debug_view(host: str, port: int, auto_open_browser: bool) -> RaagDebugView:
    """One dashboard per (host, port), reused by every rollout of a session."""
    key = (str(host), int(port))
    with _VIEWS_LOCK:
        if key not in _VIEWS:
            _VIEWS[key] = RaagDebugView(key[0], key[1], auto_open_browser)
        return _VIEWS[key]


def debug_view_from_config(visualization: dict[str, Any] | None) -> RaagDebugView | None:
    """The dashboard a ``raag.visualization`` section asks for, or None when it is disabled."""
    settings = dict(visualization or {})
    if not bool(settings.get("enabled", True)):
        return None
    return get_raag_debug_view(
        str(settings.get("host", "127.0.0.1")),
        int(settings.get("port", 8790)),
        bool(settings.get("auto_open_browser", True)),
    )
