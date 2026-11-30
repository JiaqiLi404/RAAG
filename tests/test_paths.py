"""Default asset locations and download instructions."""
from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

from raag import paths

CHECKOUT = Path(__file__).resolve().parents[1]


def test_repo_root_is_this_checkout():
    root = Path(paths.REPO_ROOT)
    assert (root / "raag" / "paths.py").is_file(), root
    assert (root / "pyproject.toml").is_file(), root


def test_vendored_maniskill_fork_exists():
    """A wrong root would import the stock ManiSkill, which lacks the fork's tasks."""
    if not (CHECKOUT / "third_party" / "RL4VLA").is_dir():
        pytest.skip("third_party/RL4VLA is fetched separately (docs/INSTALL.md) and is not in this checkout")
    assert os.path.isdir(os.path.join(paths._VENDORED_RL4VLA_MS, "mani_skill")), paths._VENDORED_RL4VLA_MS


def test_default_paths_stay_in_the_checkout():
    root = str(CHECKOUT).replace(os.sep, "/")
    for key, value in paths.DEFAULT.items():
        assert value.replace(os.sep, "/").startswith(root), (key, value)


def test_the_downloads_and_the_docs_put_each_model_where_the_code_reads_it():
    """requirements/download.sh's table of models: each key's default folder is raag/paths.py's, and docs/DATA.md lists
    the key with its source."""
    setup = (CHECKOUT / "requirements" / "download.sh").read_text(encoding="utf-8")
    doc = (CHECKOUT / "docs" / "DATA.md").read_text(encoding="utf-8")
    table = re.search(r'^MODELS="\n(.*?)"$', setup, re.S | re.M).group(1)
    rows = [line.split() for line in table.splitlines()]
    assert len(rows) >= 10
    for _name, key, source, _revision in rows:
        folder = source.rsplit("/", 1)[-1]                 # model_dir's rule
        if source.startswith("gs://"):
            folder += "_pytorch"
        elif key == "OPENPI_DATA_HOME":
            folder = ".openpi"
        assert paths.DEFAULT[key].replace(os.sep, "/").endswith(f"/models/{folder}"), (key, paths.DEFAULT[key], folder)
        assert any(f"`{key}`" in line and source in line for line in doc.splitlines()), (key, source)
