"""Check frozen source, backend identities and optional deployment files without inference."""

import argparse
import hashlib
import json
from pathlib import Path
import tarfile


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(lock_path, root, *, archive=None, models=None, sdk=None, deployment=False):
    lock = json.loads(lock_path.read_text())
    if lock.get("schema") != "sla-final-stack-lock-v1":
        raise ValueError("Unknown final stack lock")
    archive = archive or lock_path.parent / "training-source.tgz"
    models = models or lock_path.parent / "models-gguf.json"
    for path, expected in ((archive, lock["training_archive_sha256"]),
                           (models, lock["models_spec_sha256"])):
        if sha(path) != expected:
            raise ValueError(f"Frozen input changed: {path.name}")
    if json.loads(models.read_text()) != lock["backends"]:
        raise ValueError("Frozen backend identity changed")
    with tarfile.open(archive) as frozen:
        for name, expected in lock["training_files"].items():
            if (hashlib.sha256(frozen.extractfile(name).read()).hexdigest() != expected
                    or sha(root / name) != expected):
                raise ValueError(f"Training code changed: {name}")
        if json.loads(frozen.extractfile("execution-profile.json").read()) != lock["execution_profile"]:
            raise ValueError("Frozen execution profile changed")
    if deployment:
        for name, expected in lock["deployment_files"].items():
            if sha(root / name) != expected:
                raise ValueError(f"Deployment code changed: {name}")
        sdk = sdk or root / "starter"
        actual = {str(path.relative_to(sdk)): sha(path) for path in (sdk / "altruagent").rglob("*.py")}
        if actual != lock["sdk_files"]:
            raise ValueError("SDK Python sources changed")
    return {"status": "frozen_sources_match", "training_files": len(lock["training_files"]),
            "deployment_checked": deployment, "training_archive_sha256": lock["training_archive_sha256"],
            "model_inference_performed": False, "training_completion_verified": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--sdk", type=Path)
    parser.add_argument("--deployment", action="store_true")
    args = parser.parse_args()
    print(json.dumps(check(args.lock, args.root, archive=args.archive, models=args.models,
                           sdk=args.sdk, deployment=args.deployment), indent=2))


if __name__ == "__main__":
    main()
