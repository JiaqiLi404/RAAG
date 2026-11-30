"""OpenVLA-OFT on ManiSkill: the rlinf model build, the action decode and the PolicyAdapter.

The base policy is RLinf-OpenVLAOFT-ManiSkill-Base-Main with Base-Lora merged in memory, once; the RL checkpoints
(PPO, GRPO) load as plain models. Actions are 256-bin tokens per dimension, decoded in one parallel forward;
the gripper is binarized to the WidowX convention {-1 close, +1 open}.
"""
from __future__ import annotations

import os

import numpy as np

from raag import paths
from raag.core.interfaces import PolicyAdapter

# Base = Base-Main + Base-Lora, merged once (the LoRA's own config names a LIBERO base).
OFT_BASE = paths.path("OFT_BASE_MAIN")
OFT_MANISKILL_LORA = paths.path("OFT_BASE_LORA")


def oft_model_cfg(lora_path: str | None = None):
    """The rlinf ``model:`` config of the ManiSkill OFT. rlinf merges the LoRA at ``lora_path`` while it builds the
    model; ``is_lora`` stays off, since rlinf's ``get_model`` would then load the adapter a second time."""
    from omegaconf import OmegaConf

    return OmegaConf.create({
        "tag": "openvla_oft", "model_type": "openvla_oft", "implement_version": "rlinf",
        "model_path": OFT_BASE, "precision": "bf16",
        "value_type": "action_level", "action_dim": 7, "num_action_chunks": 8,
        "use_proprio": False, "use_film": False, "unnorm_key": "bridge_orig",
        "center_crop": True, "max_prompt_length": 30, "vocab_size": 32000,
        "hidden_size": 4096, "add_value_head": False, "image_size": [224, 224],
        "is_lora": False, "lora_rank": 32, "lora_path": lora_path,
        "num_images_in_input": 1,
        "attn_implementation": "sdpa",   # flash_attention_2 corrupts this model's outputs
        "low_cpu_mem_usage": True, "trust_remote_code": True,
        "policy_setup": "widowx_bridge", "load_to_device": True,
    })


def _build_model(cfg):
    """rlinf's model for ``cfg``, on the GPU if there is one, in eval mode."""
    import torch
    from rlinf.models import get_model

    model = get_model(cfg)
    if model is None:
        raise ValueError(f"rlinf.models.get_model returned None for model_type={cfg.get('model_type')}")
    model = model.to("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    return model


def build_oft_base(base_init: str):
    """The frozen OFT named by ``base_init``: oft-base (Base-Main + Base-Lora, merged once) | oft-ppo | oft-grpo."""
    if base_init == "oft-base":
        return _build_model(oft_model_cfg(lora_path=OFT_MANISKILL_LORA))
    if base_init not in {"oft-ppo", "oft-grpo"}:
        raise ValueError(f"unsupported OFT policy: {base_init}")
    cfg = oft_model_cfg()
    cfg.model_path = paths.path("OFT_PPO" if base_init == "oft-ppo" else "OFT_GRPO")
    return _build_model(cfg)


def oft_predict(model, env_obs, do_sample=True, temperature=0.6, top_k=0, logit_bias=None):
    """Action chunks [B, num_action_chunks, 7] in env space; gripper [0, 1] -> {-1 close, +1 open}."""
    import torch

    kw = {} if logit_bias is None else {"logit_bias": logit_bias}
    actions, _ = model.predict_action_batch(
        env_obs=env_obs, do_sample=do_sample, temperature=temperature, top_k=top_k, **kw,
    )
    a = (actions if isinstance(actions, torch.Tensor) else torch.as_tensor(actions)).clone().float()
    a[..., 6] = 2.0 * (a[..., 6] > 0.5).float() - 1.0
    return a


class OFTPolicy(PolicyAdapter):
    chunk_len = 8

    def __init__(self, init="oft-ppo", temperature=0.6, do_sample=True, top_k=0):
        self.init = init
        self.name = init
        self.temperature = temperature
        self.do_sample = do_sample
        self.top_k = top_k
        self.model = None
        self.device = None
        self._bc = None

    def load(self):
        if self.model is not None:   # loaded once, reused across conditions
            return self
        self.model = build_oft_base(self.init)
        self.device = next(self.model.parameters()).device
        return self

    def predict_chunk(self, policy_input):
        import torch

        with torch.no_grad():
            a = oft_predict(self.model, policy_input, do_sample=self.do_sample,
                            temperature=self.temperature, top_k=self.top_k)
        a = a.detach().cpu().numpy() if hasattr(a, "detach") else np.asarray(a)
        return a.reshape(-1, 7).astype(np.float32)

    def predict_chunk_batch(self, policy_input, guides=None):
        """[N, chunk_len, 7] for N rows. ``guides`` (aligned to rows, None = unguided) add the REG energy
        -beta*((bin_delta - target)/range)^2 to the guided positions' bin logits (``_guide_bias``).
        RAAG_TTS_SAMPLES=k > 1: unguided calls return the medoid of k samples (``_sample_and_vote``)."""
        import torch

        env_obs = policy_input
        lb = self._guide_bias(guides) if (guides is not None and any(g is not None for g in guides)) else None
        k = int(os.environ.get("RAAG_TTS_SAMPLES", "0"))
        if k > 1 and lb is None:
            return self._sample_and_vote(env_obs, k)
        with torch.no_grad():
            a = oft_predict(self.model, env_obs, do_sample=self.do_sample,
                            temperature=self.temperature, top_k=self.top_k, logit_bias=lb)
        a = a.detach().cpu().numpy() if hasattr(a, "detach") else np.asarray(a)
        return a.reshape(-1, self.chunk_len, 7).astype(np.float32)

    def _sample_and_vote(self, env_obs, k):
        """RoboMonkey without a verifier: k samples per env, return the medoid."""
        import torch

        imgs = env_obs["main_images"].repeat_interleave(k, dim=0)
        states = env_obs["states"].repeat_interleave(k, dim=0)
        descs = [d for d in env_obs["task_descriptions"] for _ in range(k)]
        mb = 8   # micro-batches of 8 rows
        outs = []
        for s in range(0, imgs.shape[0], mb):
            part = {"main_images": imgs[s:s + mb], "states": states[s:s + mb],
                    "task_descriptions": descs[s:s + mb],
                    "wrist_images": None, "extra_view_images": None}
            with torch.no_grad():
                o = oft_predict(self.model, part, do_sample=True, temperature=self.temperature,
                                top_k=self.top_k, logit_bias=None)
            outs.append(o.detach().cpu().numpy() if hasattr(o, "detach") else np.asarray(o))
        a = np.concatenate([x.reshape(x.shape[0], -1) for x in outs], 0)
        cand = a.reshape(-1, k, self.chunk_len, 7).astype(np.float32)      # [N, k, T, 7]
        flat = cand.reshape(cand.shape[0], k, -1)
        d = np.linalg.norm(flat[:, :, None, :] - flat[:, None, :, :], axis=-1).sum(-1)   # [N, k]
        return cand[np.arange(cand.shape[0]), d.argmin(1)]

    def _bias_consts(self):
        """The action delta each bin column decodes to per dim (rlinf's detokenization: id -> vocab-id-1 ->
        bin center -> q01/q99 unnormalization) and the per-dim range; computed once."""
        if self._bc is not None:
            return self._bc
        m = self.model
        stats = m.get_action_stats(m.unnorm_key)
        q01 = np.asarray(stats["q01"], np.float64)
        q99 = np.asarray(stats["q99"], np.float64)
        vocab, nbins = int(m.vocab_size), int(m.config.n_action_bins)
        ids = np.arange(vocab - nbins, vocab)
        disc = np.clip(vocab - ids - 1, 0, m.bin_centers.shape[0] - 1)
        centers = np.asarray(m.bin_centers, np.float64)[disc]            # [nbins] normalized [-1,1]
        col_delta = 0.5 * (centers[None, :] + 1.0) * (q99[:7, None] - q01[:7, None]) + q01[:7, None]   # [7, nbins]
        rng = np.maximum(q99[:7] - q01[:7], 1e-8)
        self._bc = {"vocab": vocab, "nbins": nbins, "col_delta": col_delta, "range": rng}
        return self._bc

    def _guide_bias(self, guides):
        """[B, chunk_len*7, vocab] logit bias: position (h, d) of a guided row gets
        -beta*dims[d]*((col_delta[d] - t_steps[h, d]) / range[d])^2 over its bin columns; NaN targets and
        unguided rows stay zero."""
        import torch
        c = self._bias_consts()
        B, H = len(guides), self.chunk_len
        bias = np.zeros((B, H * 7, c["vocab"]), np.float32)
        for r, g in enumerate(guides):
            if g is None:
                continue
            ts = np.asarray(g["t_steps"], np.float64).reshape(-1, 7)
            beta = float(g.get("beta", 0.0))
            dims = np.asarray(g["dims"], np.float64).reshape(-1)[:7]
            if beta <= 0.0:
                continue
            for h in range(min(H, len(ts))):
                for d in range(7):
                    if dims[d] <= 0.0 or not np.isfinite(ts[h, d]):
                        continue
                    col = -beta * dims[d] * np.square((c["col_delta"][d] - ts[h, d]) / c["range"][d])
                    bias[r, h * 7 + d, c["vocab"] - c["nbins"]:] = col
        return torch.from_numpy(bias)

    def is_close_cmd(self, action):
        return float(np.asarray(action).reshape(-1)[6]) < 0.0

    def encode_crops(self, crops, batch_size=16):
        """Masked-crop embeddings (2176-d) from the OFT DINOv2+SigLIP backbone, the encoder the banks used."""
        import torch
        model, device = self.model, self.device
        dtype = next(model.parameters()).dtype
        backbone = model.vision_backbone
        crop_list = ([crops[i] for i in range(len(crops))] if isinstance(crops, np.ndarray) and crops.ndim == 4
                     else list(crops))
        if not crop_list:
            return np.zeros((0, backbone.embed_dim), np.float32)
        saved_n = backbone.get_num_images_in_input()
        backbone.set_num_images_in_input(1)
        embs = []
        try:
            with torch.no_grad():
                for b0 in range(0, len(crop_list), batch_size):
                    batch = crop_list[b0:b0 + batch_size]
                    groups = [np.stack(batch, 0)] if len({c.shape for c in batch}) == 1 else [c[None] for c in batch]
                    for arr in groups:
                        imgs = torch.from_numpy(np.ascontiguousarray(arr)).to(device).unsqueeze(1).permute(0, 1, 4, 2, 3)
                        # the prompt is a placeholder: only the vision backbone runs
                        inp = model.input_processor(text=["In: recover\nOut: "] * arr.shape[0],
                                                    images={"images": imgs},
                                                    proprio_states=torch.zeros((arr.shape[0], 8), device=device),
                                                    padding="max_length", max_length=model.max_prompt_length)
                        pv = inp["pixel_values"].to(device=device, dtype=dtype)
                        B, N, C, H, W = pv.shape
                        feats = backbone(pv.reshape(B, N * C, H, W))     # [b, 256, 2176]
                        embs.append(feats.float().mean(1).cpu().numpy())
        finally:
            backbone.set_num_images_in_input(saved_n)
        return np.concatenate(embs, 0).astype(np.float32)
