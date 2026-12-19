"""Install the study inputs and the pinned comparator modules, or check a local installation."""
import argparse
import csv
import hashlib
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

from config import PROJECT

ROOT = PROJECT.parent
CACHE = ROOT / "release_assets"
RELEASE = "https://github.com/dada6124357/DRAL_Drug-Response-domain-Adaptation-Learning/releases/download/data-v1"
CHUNK = 1024 * 1024


def copy_verified(stream, path, row):
    """Publish the file only after both the length and the digest match."""
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    expected = int(row["bytes"])
    with TemporaryDirectory(dir=path.parent) as folder:
        temp = Path(folder) / "input.part"
        with temp.open("wb") as out:
            while block := stream.read(CHUNK):
                out.write(block)
                digest.update(block)
                if out.tell() > expected:
                    raise ValueError(f"Unexpected size for {path}")
        if temp.stat().st_size != expected or digest.hexdigest() != row["sha256"]:
            raise ValueError(f"Checksum mismatch for {path}")
        temp.replace(path)


def unpack(archive, entries):
    with ZipFile(archive) as bundle:
        for path, row in entries:
            name = row["path_under_DRAL"]
            if name not in bundle.namelist() or bundle.getinfo(name).file_size != int(row["bytes"]):
                raise ValueError(f"Missing or incorrect archive member {name}")
            with bundle.open(name) as stream:
                copy_verified(stream, path, row)


def install_archive(name, entries):
    archive = CACHE / name
    if archive.is_file():
        print(f"Reading {archive}", flush=True)
        unpack(archive, entries)
        return

    url = f"{RELEASE}/{name}"
    print(f"Downloading {url}", flush=True)
    CACHE.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=CACHE) as folder:
        temp = Path(folder) / "archive.part"
        with urlopen(url, timeout=120) as response, temp.open("wb") as out:
            copyfileobj(response, out, length=CHUNK)
        unpack(temp, entries)
        temp.replace(archive)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify local inputs without downloading files.")
    parser.add_argument("--skip-models", action="store_true", help="Omit the comparator modules for Steps 06-08.")
    args = parser.parse_args()

    with (ROOT / "docs/inputs.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    pending = {}
    problems = []
    count = 0
    for row in rows:
        source = row["source"]
        if args.skip_models and row["path_under_DRAL"].startswith("src/model_prototypes/"):
            continue
        count += 1
        path = PROJECT / row["path_under_DRAL"]
        if path.is_file():
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if path.stat().st_size != int(row["bytes"]) or digest != row["sha256"]:
                problems.append(f"Unexpected file version at {path}. Move it aside before retrying.")
        elif args.check:
            problems.append(f"Missing {path}")
        else:
            pending.setdefault(source, []).append((path, row))
    if problems:
        raise SystemExit("\n".join(problems))

    for source, entries in pending.items():
        try:
            if source.startswith("https://"):
                for path, row in entries:
                    print(f"Downloading {path.relative_to(PROJECT)}", flush=True)
                    with urlopen(source, timeout=120) as stream:
                        copy_verified(stream, path, row)
            else:
                install_archive(source, entries)
        except (OSError, BadZipFile, ValueError) as exc:
            raise SystemExit(f"Could not install {source}. {exc}\nSee docs/DATA_SOURCES.md and rerun Step 00.") from exc

    print(f"Verified {count} files against docs/inputs.csv.")


if __name__ == "__main__":
    main()
