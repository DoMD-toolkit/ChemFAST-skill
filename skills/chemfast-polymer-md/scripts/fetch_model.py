"""Fetch one model archive over an existing SSH alias and verify it before opening."""
import argparse
import hashlib
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile


def fetch(host, archive, digest, out):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", host):
        raise ValueError("Use a configured SSH alias")
    if not re.fullmatch(r"/[a-zA-Z0-9_./-]+/model\.zip", archive) or ".." in archive.split("/"):
        raise ValueError("Use the absolute archive path without spaces or shell characters")
    if out.exists():
        raise FileExistsError(out)
    with TemporaryDirectory() as temp:
        local = Path(temp) / "model.zip"
        subprocess.run(["scp", "-o", "BatchMode=yes", f"{host}:{archive}", str(local)], check=True)
        if hashlib.sha256(local.read_bytes()).hexdigest() != digest.lower():
            raise ValueError("Archive checksum mismatch")
        with ZipFile(local) as z:
            if "report.html" not in z.namelist() or z.testzip() is not None:
                raise ValueError("Missing or damaged model report")
            out.mkdir(parents=True, exist_ok=False)
            z.extractall(out)
    return out / "report.html"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssh", required=True, help="Configured SSH alias")
    parser.add_argument("--archive", required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(fetch(args.ssh, args.archive, args.sha256, args.out.resolve()))
