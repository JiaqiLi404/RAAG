"""Import OpenVLA-OFT's embodiment constants as SO101, whatever the process's argv contains.

``prismatic/vla/constants.py`` picks the embodiment from substrings of ``sys.argv`` and caches
it, so the constants are imported under an argv that can only mean SO101 and then checked.
"""

from __future__ import annotations

import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

CONSTANTS_MODULE = "prismatic.vla.constants"

# Values frozen by the SO101 OFT training configs and the
# SO101_CONSTANTS block that scripts/apply_openvla_oft_so101.py writes into the checkout.
SO101_ACTION_DIM = 6
SO101_PROPRIO_DIM = 6
SO101_ACTION_CHUNK = 10


@contextmanager
def _so101_argv() -> Iterator[None]:
    """Run a block with an argv that ``detect_robot_platform`` can only read as SO101."""
    saved = sys.argv
    sys.argv = ["so101_deploy"]
    try:
        yield
    finally:
        sys.argv = saved


def load_so101_constants(openvla_oft_root: str | Path | None = None):
    """Import the OFT constants module as SO101 and check it against our contract.

    Call this before importing anything else from ``prismatic`` or
    ``experiments.robot``; those pull the constants in transitively and whichever
    import lands first decides the embodiment for the whole process.

    Args:
        openvla_oft_root: OpenVLA-OFT checkout to put on ``sys.path``. ``None`` assumes
            it is already importable.

    Returns:
        The imported ``prismatic.vla.constants`` module.

    Raises:
        RuntimeError: if the constants were already imported as another embodiment, or
            if the checkout is missing the SO101 patch.
    """
    if openvla_oft_root is not None:
        root = str(Path(openvla_oft_root).resolve())
        if root not in sys.path:
            sys.path.insert(0, root)

    already_imported = CONSTANTS_MODULE in sys.modules
    with _so101_argv():
        import prismatic.vla.constants as constants  # noqa: PLC0415  (must stay inside the guard)

    platform = getattr(constants, "ROBOT_PLATFORM", "<unknown>")
    if platform != "SO101":
        detail = (
            "the module was already imported earlier in this process under argv "
            f"{' '.join(sys.argv)!r}"
            if already_imported
            else "the checkout is missing the SO101 patch; run "
            "python -m real_robot.openvla_oft.scripts.apply_openvla_oft_so101"
        )
        raise RuntimeError(
            f"OpenVLA-OFT resolved embodiment {platform!r} instead of 'SO101': {detail}. "
            "Import real_robot.openvla_oft.deploy.platform_guard before any prismatic import."
        )

    actual = {
        "ACTION_DIM": constants.ACTION_DIM,
        "PROPRIO_DIM": constants.PROPRIO_DIM,
        "NUM_ACTIONS_CHUNK": constants.NUM_ACTIONS_CHUNK,
    }
    expected = {
        "ACTION_DIM": SO101_ACTION_DIM,
        "PROPRIO_DIM": SO101_PROPRIO_DIM,
        "NUM_ACTIONS_CHUNK": SO101_ACTION_CHUNK,
    }
    if actual != expected:
        raise RuntimeError(f"SO101 constants are {actual}, expected {expected}")
    if "BOUNDS_Q99" not in str(constants.ACTION_PROPRIO_NORMALIZATION_TYPE).upper():
        raise RuntimeError(
            "SO101 anchored action/proprio contracts require BOUNDS_Q99 normalization, got "
            f"{constants.ACTION_PROPRIO_NORMALIZATION_TYPE}"
        )
    return constants


def foreign_platform_tokens(values: list[str]) -> list[str]:
    """Return embodiment tokens that would outrank ``so101`` in ``detect_robot_platform``.

    Used to reject a training command whose paths would flip the constants; the training
    entrypoint runs as a separate ``torchrun`` process, so it cannot use the argv guard.
    """
    joined = " ".join(values).lower()
    return [token for token in ("libero", "aloha", "bridge") if token in joined]
