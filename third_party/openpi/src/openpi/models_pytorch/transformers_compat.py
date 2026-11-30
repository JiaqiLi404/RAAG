"""Runtime compatibility for OpenPI's patched Transformers modules.

OpenPI carries small local replacements for Gemma, PaliGemma, and SigLIP so
PI0/PI0.5 can use the exact model wiring expected by the released checkpoints.
Upstream originally asked users to copy those files into
``site-packages/transformers`` and pin Transformers to 4.53.2. This module
installs the replacements in memory instead, leaving the installed Transformers
package intact.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
import types
from pathlib import Path

import torch


_INSTALLED = False


def _default_rope_parameters(config, device=None, seq_len=None, layer_type=None):
    del seq_len
    if hasattr(config, "standardize_rope_params"):
        config.standardize_rope_params()

    rope_parameters = getattr(config, "rope_parameters", None)
    if isinstance(rope_parameters, dict) and layer_type is not None:
        rope_parameters = rope_parameters[layer_type]
    rope_parameters = rope_parameters or {}

    base = rope_parameters.get(
        "rope_theta",
        getattr(config, "rope_theta", getattr(config, "default_theta", 10000.0)),
    )
    partial_rotary_factor = rope_parameters.get(
        "partial_rotary_factor",
        getattr(config, "partial_rotary_factor", 1.0),
    )
    head_dim = getattr(config, "head_dim", None) or (
        config.hidden_size // config.num_attention_heads
    )
    dim = int(head_dim * partial_rotary_factor)
    inv_freq = 1.0 / (
        base
        ** (
            torch.arange(0, dim, 2, dtype=torch.int64)
            .to(device=device, dtype=torch.float)
            / dim
        )
    )
    return inv_freq, 1.0


def _load_module(module_name: str, source_path: Path) -> types.ModuleType:
    parent_name, attr_name = module_name.rsplit(".", 1)
    parent = importlib.import_module(parent_name)

    spec = importlib.util.spec_from_file_location(module_name, source_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {module_name} from {source_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    setattr(parent, attr_name, module)
    return module


def _install_transformers_symbol_compat() -> None:
    import transformers.utils as transformers_utils

    if not hasattr(transformers_utils, "LossKwargs"):
        transformers_utils.LossKwargs = transformers_utils.TransformersKwargs


def _export_public_symbols(transformers_module, module: types.ModuleType) -> None:
    parent_name, _ = module.__name__.rsplit(".", 1)
    parent = importlib.import_module(parent_name)
    for attr in getattr(module, "__all__", []):
        if hasattr(module, attr):
            value = getattr(module, attr)
            setattr(parent, attr, value)
            setattr(transformers_module, attr, value)


def install_transformers_replace() -> None:
    """Install OpenPI's patched Transformers modules for this process."""

    global _INSTALLED
    if _INSTALLED:
        return

    import transformers
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
    from transformers.models.auto import CONFIG_MAPPING, MODEL_MAPPING

    _install_transformers_symbol_compat()
    ROPE_INIT_FUNCTIONS.setdefault("default", _default_rope_parameters)

    replace_root = Path(__file__).resolve().parent / "transformers_replace"
    module_specs = [
        (
            "transformers.models.gemma.configuration_gemma",
            replace_root / "models/gemma/configuration_gemma.py",
        ),
        (
            "transformers.models.gemma.modeling_gemma",
            replace_root / "models/gemma/modeling_gemma.py",
        ),
        (
            "transformers.models.siglip.modeling_siglip",
            replace_root / "models/siglip/modeling_siglip.py",
        ),
        (
            "transformers.models.siglip.check",
            replace_root / "models/siglip/check.py",
        ),
        (
            "transformers.models.paligemma.modeling_paligemma",
            replace_root / "models/paligemma/modeling_paligemma.py",
        ),
    ]

    loaded_modules = [
        _load_module(module_name, source_path)
        for module_name, source_path in module_specs
    ]
    for module in loaded_modules:
        _export_public_symbols(transformers, module)

    from transformers.models.gemma.configuration_gemma import GemmaConfig
    from transformers.models.gemma.modeling_gemma import GemmaForCausalLM, GemmaModel
    from transformers.models.paligemma.modeling_paligemma import (
        PaliGemmaForConditionalGeneration,
        PaliGemmaModel,
    )
    from transformers.models.siglip.configuration_siglip import SiglipVisionConfig
    from transformers.models.siglip.modeling_siglip import SiglipVisionModel

    CONFIG_MAPPING.register("gemma", GemmaConfig, exist_ok=True)
    MODEL_MAPPING.register(GemmaConfig, GemmaModel, exist_ok=True)
    MODEL_MAPPING.register(SiglipVisionConfig, SiglipVisionModel, exist_ok=True)

    transformers.GemmaConfig = GemmaConfig
    transformers.GemmaModel = GemmaModel
    transformers.GemmaForCausalLM = GemmaForCausalLM
    transformers.PaliGemmaModel = PaliGemmaModel
    transformers.PaliGemmaForConditionalGeneration = PaliGemmaForConditionalGeneration

    _INSTALLED = True
