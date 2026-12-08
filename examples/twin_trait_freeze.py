"""Verify the exact manifest archived by a trusted signed research tag."""
import hashlib
import json
from pathlib import Path
import subprocess


def file_hash(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def verify_freeze(freeze_path, manifest_path, allowed_signers):
    raw = freeze_path.read_bytes()
    frozen = json.loads(raw)
    tag = frozen["signed_tag"]
    if not tag.startswith("research/") or not allowed_signers.is_file():
        raise ValueError("Need a research tag and an existing trusted signers file.")
    repo = Path(__file__).resolve().parents[1]
    subprocess.run(["git", "-c", "gpg.format=ssh", "-c",
                    f"gpg.ssh.allowedSignersFile={allowed_signers.resolve()}",
                    "verify-tag", tag], cwd=repo, check=True, capture_output=True)
    archive_path = frozen["archive_path"]
    if not archive_path.startswith("research/") or ".." in Path(archive_path).parts:
        raise ValueError("Invalid freeze archive path.")
    blob = subprocess.check_output(["git", "show", f"{tag}:{archive_path}"], cwd=repo)
    if blob.replace(b"\r\n", b"\n") != raw.replace(b"\r\n", b"\n"):
        raise ValueError("Freeze differs from the signed archive.")
    if file_hash(manifest_path) != frozen["manifest_sha256"]:
        raise ValueError("Preflight manifest hash mismatch.")
    for name, digest in frozen["source_sha256"].items():
        path = repo / "examples" / name
        if path.parent != repo / "examples" or not path.is_file():
            raise ValueError("Invalid frozen source path.")
        contents = path.read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(contents).hexdigest() != digest:
            raise ValueError(f"Frozen source changed: {name}.")
    return frozen
