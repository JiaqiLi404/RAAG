"""SAM 3 as RAAG's perception front end (seg=sam3*): which thing each phrase of a task names, from a camera picture -
the fine-tuned SAM 3 (or the stock one), text prompt, instances by score (no floor: the thing the task names is
there). One picture's vision features are computed once and every phrase is asked of them.

Runs in its own environment (SAM 3 needs a newer transformers than openpi's):
    HF_HOME=... HF_HUB_OFFLINE=1 .venv-gsam2/bin/python -m raag.envs.libero.serving.sam3_id_server \\
        --model <snapshot> --port P
(the clients find it at RAAG_SAM3_URL, http://127.0.0.1:P/segment)
POST /segment {"image": base64 of the raw (H, W, 3) uint8 picture, "h": H, "w": W, "phrases": [...], "topk": k}
-> {"results": [[{"score": s, "mask": base64 of np.packbits(mask)}, ...] per phrase, best first]}

With --dino <folder>[,<folder>...] (DINOv2 checkpoints, e.g. the dinov2-small RAAG's grasp memory already embeds its
crops with) it also embeds crops - the memory's look of a task's thing against SAM 3's candidates:
POST /embed {"crops": base64 of raw (N, 224, 224, 3) uint8, "n": N}
-> {"emb": [{"cls": base64 float16 (N, D), "mean": base64 float16 (N, D), "d": D} per model]} (L2-normalised: the CLS
token, the patch tokens' mean; ImageNet normalisation, no resize or centre crop - the crop is the framing)
"""
from __future__ import annotations

import argparse
import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np


class Sam3Segmenter:
    def __init__(self, model_path: str, device: str = "cuda"):
        import torch
        from transformers import Sam3Model, Sam3Processor

        self.torch, self.device = torch, device
        self.dtype = torch.bfloat16
        self.processor = Sam3Processor.from_pretrained(model_path)
        self.model = Sam3Model.from_pretrained(model_path, torch_dtype=self.dtype).to(device).eval()
        self._text: dict = {}
        self.lock = threading.Lock()

    def _text_inputs(self, phrase: str):
        if phrase not in self._text:
            t = self.processor(text=phrase.strip().lower(), return_tensors="pt")
            self._text[phrase] = {k: v.to(self.device) for k, v in t.items() if k in ("input_ids", "attention_mask")}
        return self._text[phrase]

    def segment(self, image: np.ndarray, phrases: list[str], topk: int = 3) -> list[list[tuple[float, np.ndarray]]]:
        from PIL import Image

        torch = self.torch
        h, w = image.shape[:2]
        with self.lock, torch.inference_mode():
            pix = self.processor(images=Image.fromarray(image), return_tensors="pt")["pixel_values"]
            ve = self.model.get_vision_features(pixel_values=pix.to(self.device, self.dtype))
            out = []
            for ph in phrases:
                o = self.model(vision_embeds=ve, **self._text_inputs(ph))
                found = self.processor.post_process_instance_segmentation(o, threshold=0.0, mask_threshold=0.5,
                                                                          target_sizes=[(h, w)])[0]
                sc = found["scores"].detach().float().cpu().numpy()
                ms = found["masks"].detach().cpu().numpy().astype(bool)
                order = np.argsort(-sc)[:topk]
                out.append([(float(sc[i]), ms[i]) for i in order])
        return out


class Dino:
    def __init__(self, path: str, device: str = "cuda"):
        import torch
        from transformers import Dinov2Model

        self.torch, self.device = torch, device
        self.model = Dinov2Model.from_pretrained(path, torch_dtype=torch.float16).to(device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        self.lock = threading.Lock()

    def embed(self, crops: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        torch = self.torch
        cls, mean = [], []
        with self.lock, torch.inference_mode():
            for i in range(0, len(crops), 64):
                x = torch.from_numpy(np.ascontiguousarray(crops[i:i + 64])).to(self.device).permute(0, 3, 1, 2)
                x = ((x.float() / 255.0 - self.mean) / self.std).half()
                h = self.model(pixel_values=x).last_hidden_state.float()
                cls.append(torch.nn.functional.normalize(h[:, 0], dim=-1))
                mean.append(torch.nn.functional.normalize(h[:, 1:].mean(1), dim=-1))
        return (torch.cat(cls).cpu().numpy().astype(np.float16), torch.cat(mean).cpu().numpy().astype(np.float16))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="SAM 3 snapshot (the fine-tuned one, or the stock one)")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--dino", default="", help="DINOv2 checkpoint folder(s), comma separated: POST /embed")
    args = p.parse_args()
    seg = Sam3Segmenter(args.model)
    dinos = [Dino(x) for x in args.dino.split(",") if x]

    class H(BaseHTTPRequestHandler):
        def _json(self, code: int, obj: dict) -> None:
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            self._json(200, {"ok": True, "model": args.model})

        def do_POST(self):  # noqa: N802
            try:
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path.startswith("/embed"):
                    n = int(req["n"])
                    crops = np.frombuffer(base64.b64decode(req["crops"]), np.uint8).reshape(n, 224, 224, 3)
                    out = []
                    for d in dinos:
                        c, m = d.embed(crops) if n else (np.zeros((0, 1), np.float16),) * 2
                        out.append({"cls": base64.b64encode(c.tobytes()).decode(),
                                    "mean": base64.b64encode(m.tobytes()).decode(), "d": int(c.shape[1])})
                    self._json(200, {"emb": out})
                    return
                img = np.frombuffer(base64.b64decode(req["image"]), np.uint8).reshape(int(req["h"]), int(req["w"]), 3)
                res = seg.segment(img, list(req["phrases"]), int(req.get("topk", 3)))
                self._json(200, {"results": [[{"score": s, "mask": base64.b64encode(np.packbits(m)).decode()}
                                              for s, m in r] for r in res]})
            except Exception as exc:  # noqa: BLE001 - the client sees why
                self._json(400, {"error": f"{type(exc).__name__}: {exc}"})

        def log_message(self, *a):
            pass

    print(f"[sam3] serving {args.model} on {args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), H).serve_forever()


if __name__ == "__main__":
    main()
