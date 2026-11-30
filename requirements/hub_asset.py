"""Install a release file, archive or model folder at the path used by RAAG."""

import argparse
import errno
import shutil
import tempfile
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from huggingface_hub import hf_hub_download, snapshot_download


def install(repo, asset, destination, *, single_file=False):
    if single_file and destination.is_file():
        print(f"Already present: {destination}")
        return
    if not single_file and destination.is_dir() and any(p.name != ".cache" for p in destination.iterdir()):
        print(f"Already present: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        payload = Path(tmp) / "payload"
        if single_file:
            shutil.copyfile(hf_hub_download(repo, asset), payload)
            payload.replace(destination)
            print(f"Installed {asset} at {destination}")
            return
        if asset.endswith(".zip"):
            archive = hf_hub_download(repo, asset)
            with ZipFile(archive) as z:
                for name in z.namelist():
                    path = PurePosixPath(name)
                    if path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
                        raise ValueError(f"Invalid archive member: {name}")
                z.extractall(payload)
        else:
            snapshot = snapshot_download(repo, allow_patterns=[f"{asset}/*"])
            shutil.copytree(Path(snapshot) / asset, payload)
        if not payload.is_dir() or not any(payload.iterdir()):
            raise ValueError(f"Empty release asset: {asset}")
        try:
            payload.rename(destination)
        except OSError as exc:
            if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY) or not destination.is_dir():
                raise
            if any(p.name != ".cache" for p in destination.iterdir()):
                return
            cache = destination / ".cache"
            if cache.is_dir():
                cache.rename(payload / ".cache")
            destination.rmdir()
            payload.rename(destination)
        print(f"Installed {asset} at {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo")
    parser.add_argument("asset")
    parser.add_argument("destination", type=Path)
    parser.add_argument("--file", action="store_true", help="install one file without unpacking it")
    args = parser.parse_args()
    install(args.repo, args.asset, args.destination, single_file=args.file)
