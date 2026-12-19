"""Install the study inputs and the pinned comparator modules, or check a local installation."""
import argparse
import csv
import gzip
import hashlib
import tarfile
from http.client import HTTPException
from io import BytesIO
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

from config import PROJECT

ROOT = PROJECT.parent
CACHE = ROOT / "release_assets"
CHUNK = 1024 * 1024


def study_stream(stream, path, row):
    # Enrichr serves LF. The study's GMT was saved with Windows line endings.
    if path.suffix == ".gmt":
        data = stream.read(int(row["bytes"]) + 1)
        return BytesIO(data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    return stream


def copy_verified(stream, path, row):
    """Publish the file only after both the length and the digest match."""
    stream = study_stream(stream, path, row)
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


def reuse_local_bundles(pending):
    """Accept local copies of the original DRAL bundles when available."""
    for archive in CACHE.glob("DRAL-*.zip"):
        with ZipFile(archive) as bundle:
            for name in pending.keys() & set(bundle.namelist()):
                with bundle.open(name) as stream:
                    copy_verified(stream, PROJECT / name, pending[name])
                del pending[name]


def unpack_visium(archive, entries):
    with ZipFile(archive) as bundle:
        for row in entries:
            name = row["member"]
            if bundle.getinfo(name).file_size != int(row["bytes"]):
                raise ValueError(f"Missing or incorrect archive member {name}")
            with bundle.open(name) as stream:
                copy_verified(stream, PROJECT / row["path_under_DRAL"], row)


def install_visium(url, entries):
    archive = CACHE / url.rsplit("/", 1)[-1]
    if archive.is_file():
        print(f"Reading {archive}", flush=True)
        unpack_visium(archive, entries)
        return

    print(f"Downloading {url}", flush=True)
    CACHE.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=CACHE) as folder:
        temp = Path(folder) / "archive.part"
        with urlopen(url, timeout=120) as response, temp.open("wb") as out:
            copyfileobj(response, out, length=CHUNK)
        unpack_visium(temp, entries)
        temp.replace(archive)


def unpack_geo_images(archive, entries):
    """The same GEO tar supplies the HDF5 count matrices and the tissue images."""
    with tarfile.open(archive) as bundle:
        for row in entries:
            with bundle.extractfile(row["member"]) as member:
                with gzip.GzipFile(fileobj=member) as image:
                    copy_verified(image, PROJECT / row["path_under_DRAL"], row)


def install(pending, files):
    reuse_local_bundles(pending)
    archives = {}
    for name, row in pending.items():
        url = row["source"]
        if row["member"]:
            archives.setdefault(url, []).append(row)
            continue
        print(f"Downloading {url}", flush=True)
        with urlopen(url, timeout=120) as stream:
            copy_verified(stream, PROJECT / name, row)

    for url, entries in archives.items():
        if url in files:
            unpack_geo_images(files[url], entries)
        else:
            install_visium(url, entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify local inputs without downloading files.")
    parser.add_argument("--skip-models", action="store_true", help="Omit the comparator modules for Steps 06-08.")
    args = parser.parse_args()

    with (ROOT / "docs/inputs.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    files = {row["source"]: PROJECT / row["path_under_DRAL"] for row in rows if not row["member"]}
    pending = {}
    problems = []
    count = 0
    for row in rows:
        if args.skip_models and row["path_under_DRAL"].startswith("src/model_prototypes/"):
            continue
        count += 1
        path = PROJECT / row["path_under_DRAL"]
        if path.is_file():
            with path.open("rb") as raw:
                stream = study_stream(raw, path, row)
                size = stream.seek(0, 2)
                stream.seek(0)
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if size != int(row["bytes"]) or digest != row["sha256"]:
                problems.append(f"Unexpected file version at {path}. Move it aside before retrying.")
        elif args.check:
            problems.append(f"Missing {path}")
        else:
            pending[row["path_under_DRAL"]] = row
    if problems:
        raise SystemExit("\n".join(problems))

    if pending:
        try:
            install(pending, files)
        except (OSError, HTTPException, BadZipFile, tarfile.TarError, KeyError, ValueError) as exc:
            raise SystemExit(f"Input preparation failed. {exc}\nSee docs/DATA_SOURCES.md and rerun Step 00.") from exc

    print(f"Verified {count} files against docs/inputs.csv.")


if __name__ == "__main__":
    main()
