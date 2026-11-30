"""pi0.5's conversion and probe hold out the same episodes: the HDF5 export manifest's val split."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from real_robot.openpi import val_split


def _export(root: Path, val: set[int]) -> None:
    episodes = [{"episode_index": i, "split": "val" if i in val else "train"} for i in range(10)]
    (root / "manifest.json").write_text(json.dumps({"episodes": episodes}), encoding="utf-8")


class ValSplit(unittest.TestCase):
    def test_the_manifest_val_split(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _export(Path(tmp), {7, 3})
            self.assertEqual(val_split(tmp), [3, 7])

    def test_the_converter_leaves_the_val_split_out_unless_told_otherwise(self) -> None:
        from real_robot.openpi import convert_v3_to_v21 as cv

        with tempfile.TemporaryDirectory() as tmp:
            _export(Path(tmp), {2, 5})
            cases = ((["--split-from", tmp], {2, 5}),
                     (["--split-from", tmp, "--exclude-episodes", "1,4"], {1, 4}),
                     (["--split-from", tmp, "--exclude-episodes", "none"], None))
            for extra, expected in cases:
                argv = ["convert_v3_to_v21", "--src", "src", "--dst", "dst", *extra]
                with mock.patch.object(cv, "convert") as convert, mock.patch.object(sys, "argv", argv):
                    cv.main()
                self.assertEqual(convert.call_args.kwargs["exclude"], expected)


if __name__ == "__main__":
    unittest.main()
