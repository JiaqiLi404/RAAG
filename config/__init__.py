"""Load named retrieval configs (selected with ``RAAG_CONFIG``).

The method roots live at the top; everything that specialises them sits under the dataset it belongs to::

    default.yaml guided.yaml     the paper's original method: rerank, and REG (beta 30)
    contact.yaml                 the improved method: revised.yaml with the contact split
    revised.yaml                 guided + linear fusion + the policy finishing (the default when RAAG_CONFIG is unset)
    maniskill/ablation|key|sensitivity/   overlays of either method (each file says which)
    simpler/                     the SIMPLER bridge tasks: rerank (original) and revised (improved)
    libero/                      the LIBERO harness's methods (raag.envs.libero.configs), not retrieval configs

:func:`resolve_config_path` accepts the folder path (``maniskill/key/norel``), a bare stem when it
is unambiguous (``norel``), or an explicit file path.
"""

from __future__ import annotations

import os
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

EXTENDS_KEY = "extends"


def _load_merged(path: Path, _seen: tuple[Path, ...] = ()) -> DictConfig:
    """Recursively merge a config with its ``extends:`` parents (unresolved)."""
    path = path.resolve()
    if path in _seen:
        chain = " -> ".join(str(p) for p in (*_seen, path))
        raise ValueError(f"circular extends detected: {chain}")
    if not path.is_file():
        raise FileNotFoundError(f"config not found: {path}")

    raw = OmegaConf.load(str(path))
    if not isinstance(raw, DictConfig):
        raise TypeError(f"configs must be top-level dicts, got {type(raw)}: {path}")

    parents = raw.pop(EXTENDS_KEY, None) or []
    if isinstance(parents, str):
        parents = [parents]

    merged: DictConfig = OmegaConf.create({})
    for parent in parents:
        parent_path = (path.parent / str(parent)).resolve()
        merged = OmegaConf.merge(merged, _load_merged(parent_path, (*_seen, path)))
    return OmegaConf.merge(merged, raw)


def load_config(path: str | Path) -> DictConfig:
    """Load a config, applying ``extends:`` inheritance; interpolations (``${...}``, ``${oc.env:...}``) are
    resolved here, after the merge."""
    cfg = _load_merged(Path(path))
    OmegaConf.resolve(cfg)
    if not isinstance(cfg, DictConfig):
        raise TypeError(f"configs must be top-level dicts, got {type(cfg)}")
    return cfg


# What RAAG_CONFIG means when it is unset; launchers name their config explicitly.
DEFAULT_CONFIG = "revised"

CONFIG_DIR = Path(__file__).resolve().parent
LIBERO_DIR = CONFIG_DIR / "libero"


def _retrieval_files(pattern: str = "*.yaml") -> list[Path]:
    """The retrieval configs matching ``pattern``: every YAML under config/ but config/libero/."""
    return sorted(p for p in CONFIG_DIR.rglob(pattern) if LIBERO_DIR not in p.parents)


def available_configs() -> list[str]:
    """Every config name, as the folder-relative path callers should pass."""
    return [str(p.relative_to(CONFIG_DIR).with_suffix("")).replace(os.sep, "/") for p in _retrieval_files()]


def resolve_config_path(name_or_path: str | os.PathLike | None = None) -> Path:
    """Resolve ``maniskill/key/norel``, a bare stem, or a file path."""
    value = str(name_or_path or os.environ.get("RAAG_CONFIG") or DEFAULT_CONFIG)
    if Path(value).is_file():
        return Path(value).resolve()

    stem = value[:-5] if value.endswith((".yaml", ".yml")) else value
    direct = (CONFIG_DIR / f"{stem}.yaml").resolve()
    if direct.is_file() and LIBERO_DIR not in direct.parents:
        return direct

    # bare stem: a unique match anywhere in the tree (an ambiguous stem is an error)
    hits = _retrieval_files(f"{Path(stem).name}.yaml")
    if len(hits) == 1:
        return hits[0].resolve()
    if len(hits) > 1:
        names = ", ".join(str(h.relative_to(CONFIG_DIR)) for h in hits)
        raise FileNotFoundError(f"config name {value!r} is ambiguous ({names}); pass the folder path")
    raise FileNotFoundError(f"raag config not found: {value!r}. Available: {', '.join(available_configs())}")


def load_retrieval_config(name_or_path: str | os.PathLike | None = None):
    """Load and resolve one retrieval config, returning ``(plain_dict, path)``."""
    path = resolve_config_path(name_or_path)
    cfg = OmegaConf.to_container(load_config(path), resolve=True)
    return cfg, path
