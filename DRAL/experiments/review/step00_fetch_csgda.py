"""Fetch only the four CSGDA inputs used in the supplementary experiments."""

import hashlib
from pathlib import Path
from urllib.request import urlopen


REVISION = "fbf1ebef4eb89af2161cb3dbabdd5811dbc41454"
UPSTREAM = f"https://raw.githubusercontent.com/yanfen-git/CSGDA-code/{REVISION}/"
DEST = Path(__file__).resolve().parent / "CSGDA-code"
CHECKSUMS = {
    "GT_drug.py": "dc39a78db77e40b379f5f1cfe24fe86cbe8a633231fece864ed51d698699e201",
    "GTLayer.py": "bae7057593a10b66195f222dce720500e3c5846803f163e1b9523421e8628c7c",
    "overlapLoss.py": "387534ab9048963d30ee1e83f6fba9c271fc49ac17a48e7877c07251b368013f",
    "cellStatusCancerSEA.zip": "61edf485ec25e9cb431a2ce97527957f685e8d8e5aa1bfdcad3089dfb2e1f391",
}


def main():
    DEST.mkdir(exist_ok=True)
    for file, expected in CHECKSUMS.items():
        path = DEST / file
        if path.exists():
            payload = path.read_bytes()
        else:
            with urlopen(UPSTREAM + file, timeout=120) as response:
                payload = response.read()
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError("Checksum mismatch for " + file)
        if not path.exists():
            temp = path.with_suffix(".part")
            temp.write_bytes(payload)
            temp.replace(path)
        print("Verified", file)


if __name__ == "__main__":
    main()
