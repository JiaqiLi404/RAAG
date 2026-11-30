"""The LIBERO method configurations, config/libero/<name>.yaml (frozen, paper, improved): RAAG's options, the openpi
server's guidance, the banks and the per-model settings, resolved for one frozen policy (pi05, pi0, oft).

    python -m raag.envs.libero.configs <name> <model> [options]   (print the resolved shell settings)
"""
from __future__ import annotations

import shlex
import sys
from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[3] / "config" / "libero"
MODELS = ("pi05", "pi0", "oft")


def load(name: str) -> dict:
    """config/libero/<name>.yaml, or a file path."""
    path = Path(name) if Path(name).is_file() else CONFIG_DIR / f"{name}.yaml"
    if not path.is_file():
        known = ", ".join(sorted(p.stem for p in CONFIG_DIR.glob("*.yaml")))
        raise FileNotFoundError(f"no LIBERO configuration {name!r} (known: {known})")
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(name: str, model: str, extra: str = "") -> dict:
    """The configuration for one frozen policy: opts (the --raag-opts string: the configuration's, the model's
    additions, then ``extra``), replan, guide_n, guide_step (the model's own where it names them) and banks
    ({suite: bank})."""
    assert model in MODELS, f"model {model!r}: {' | '.join(MODELS)}"
    c = load(name)
    m = (c.get("models") or {}).get(model) or {}
    opts = "+".join(x for x in (str(c["opts"]), str(m.get("add", "")), extra.strip("+")) if x)
    return {"opts": opts, "replan": int(m.get("replan", 5)), "guide_n": int(m.get("guide_n", c.get("guide_n", 0))),
            "guide_step": float(m.get("guide_step", c.get("guide_step", 0.5))),
            "banks": {str(k): str(v) for k, v in c["banks"].items()}}


def main() -> None:
    name, model, extra = sys.argv[1], sys.argv[2], (sys.argv[3] if len(sys.argv) > 3 else "")
    r = resolve(name, model, extra)
    banks = " ".join(f"{s}={b}" for s, b in r["banks"].items())
    for key, value in (("C_OPTS", r["opts"]), ("C_REPLAN", r["replan"]), ("C_GUIDE_N", r["guide_n"]),
                       ("C_GUIDE_STEP", r["guide_step"]), ("C_BANKS", banks)):
        print(f"{key}={shlex.quote(str(value))}")


if __name__ == "__main__":
    main()
