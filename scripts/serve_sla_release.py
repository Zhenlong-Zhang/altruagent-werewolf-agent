"""Serve the frozen SLA backend and run inference for assigned Werewolf seats."""

import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from urllib.request import ProxyHandler, build_opener
from uuid import uuid4

from check_final_sla_stack import check, sha
from run_sla_services import free_port, service_command, wait_ready


DEPLOYMENT_SETTINGS = {"profile": "target", "mode": "sample", "seed": 71623, "chat_cap": 1,
                       "request_budget_seconds": 105, "cpu_threads": 2, "device": "cpu"}
ENDPOINTS = {"endpoint": "env:SLA_CHAT_ENDPOINT", "embedding_endpoint": "env:SLA_EMBED_ENDPOINT"}


def freeze_check(lock_path, root, archive, spec_path, sdk):
    raw = lock_path.read_bytes()
    lock = json.loads(raw)
    if lock.get("deployment_settings") != DEPLOYMENT_SETTINGS:
        raise ValueError("Final stack lock disagrees with the frozen release configuration")
    receipt = check(lock_path, root, archive=archive, models=spec_path, sdk=sdk, deployment=True)
    if lock_path.read_bytes() != raw:
        raise ValueError("Final stack lock changed during verification")
    return lock, receipt


def affinity_split(cpus):
    cpus = sorted(cpus)
    if len(cpus) < 16:
        raise ValueError("Allocate at least 16 CPUs for the two frozen language services")
    decision_n = min(8, len(cpus) // 8)
    embed_n = max(4, len(cpus) // 4)
    return {"chat": cpus[:-(embed_n + decision_n)], "embedding": cpus[-(embed_n + decision_n):-decision_n],
            "decision": cpus[-decision_n:]}


def model_identities(spec):
    chat, embed = spec["chat"], spec["embedding"]
    return {"model": chat["alias"], "model_revision": chat["revision"] + ":" + chat["sha256"],
            "embedding_model": embed["alias"], "embedding_revision": embed["revision"] + ":" + embed["sha256"]}


def check_backend(source, backend):
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(source), "status", "--porcelain",
                                     "--untracked-files=no"], text=True)
    if revision != backend["revision"] or dirty:
        raise ValueError("llama.cpp source does not match the clean pinned backend revision")
    server = source / "build" / "bin" / "llama-server"
    version = subprocess.check_output([str(server), "--version"], text=True, stderr=subprocess.STDOUT)
    if not any(revision.startswith(token) for token in re.findall(r"\b[0-9a-f]{7,40}\b", version)):
        raise ValueError("llama-server binary does not report the pinned backend revision")
    return server


def verify_run_files(args, spec):
    driver = json.loads(args.training_driver_config.read_bytes())
    identities = model_identities(spec)
    if (driver.get("rules") != "altruagent" or driver.get("precision") != "GGUF-Q4_K_M"
            or driver.get("backend_revision") != spec["backend"]["revision"]
            or any(driver.get(key) != value for key, value in identities.items())):
        raise ValueError("Driver configuration does not match the frozen target-training frontend")
    if sha(args.checkpoint) != args.checkpoint_sha256:
        raise ValueError("Selected policy checkpoint digest differs from the package receipt")
    model_paths = {kind: (args.models / spec[kind]["filename"]).resolve(strict=True)
                   for kind in ("chat", "embedding")}
    if any(sha(path) != spec[kind]["sha256"] for kind, path in model_paths.items()):
        raise ValueError("A staged GGUF model differs from its frozen digest")
    return model_paths, identities


def deployment_config(settings, identities, checkpoint, checkpoint_sha256, driver, journal_dir):
    return {**settings, **identities, **ENDPOINTS, "checkpoint": str(checkpoint),
            "checkpoint_sha256": checkpoint_sha256, "training_driver_config": str(driver),
            "journal_dir": str(journal_dir)}


def release_command(python, config, affinity, testing_seat):
    command = ["taskset", "-c", ",".join(map(str, affinity)), str(python),
               "-m", "werewolf_agent.sla_release_runner", "--config", str(config)]
    return command + (["--testing-seat", testing_seat] if testing_seat else ["--tournament"])


def verify_alias(port, alias):
    opener = build_opener(ProxyHandler({}))
    with opener.open(f"http://127.0.0.1:{port}/v1/models", timeout=5) as response:
        data = json.load(response)
    if not isinstance(data, dict) or alias not in {item.get("id") for item in data.get("data", [])}:
        raise ValueError("A loopback service did not expose its frozen model alias")


def stop_child(process, supervisor=False):
    if process.poll() is not None:
        return
    if supervisor:
        process.send_signal(signal.SIGINT)
    else:
        process.terminate()
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        if supervisor:
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
        process.wait()


def serve(args, lock, receipt):
    spec = lock["backends"]
    affinities = affinity_split(os.sched_getaffinity(0))
    model_paths, identities = verify_run_files(args, spec)
    server = check_backend(args.backend_source, spec["backend"])
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    if args.out.stat().st_mode & 0o077:
        raise ValueError("Release output directory must be private")
    launch = args.out / ("release-" + uuid4().hex)
    launch.mkdir(mode=0o700)
    config = launch / "live.json"
    config.write_text(json.dumps(deployment_config(
        lock["deployment_settings"], identities, args.checkpoint, args.checkpoint_sha256,
        args.training_driver_config, launch / "journals",
    ), indent=2) + "\n")
    ports = {"chat": free_port(), "embedding": free_port()}
    while ports["chat"] == ports["embedding"]:
        ports["embedding"] = free_port()
    endpoints = {"SLA_CHAT_ENDPOINT": f"http://127.0.0.1:{ports['chat']}/v1",
                 "SLA_EMBED_ENDPOINT": f"http://127.0.0.1:{ports['embedding']}/v1"}
    release = None
    children = {}

    def interrupted(*_):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        for role, port in ports.items():
            cpus = affinities[role]
            command = service_command(server, role, model_paths[role], spec[role]["alias"], cpus, port)
            env = {name: value for name, value in os.environ.items()
                   if not name.startswith(("ALTRUAGENT_", "LLAMA_ARG_"))}
            env.update(OPENBLAS_NUM_THREADS=str(len(cpus)), OMP_NUM_THREADS=str(len(cpus)))
            with (launch / (role + ".log")).open("xb") as log:
                children[role] = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        for role, process in children.items():
            wait_ready(process, ports[role])
            verify_alias(ports[role], spec[role]["alias"])
        evidence = {"frozen_stack": receipt, "config_sha256": sha(config),
                    "checkpoint_sha256": args.checkpoint_sha256, "backend_revision": spec["backend"]["revision"],
                    "server_binary_sha256": sha(server), "affinity": affinities, "ports": ports}
        (launch / "runtime.json").write_text(json.dumps(evidence, indent=2) + "\n")
        command = release_command(sys.executable, config, affinities["decision"], args.testing_seat)
        env = {**os.environ, **endpoints,
               "PYTHONPATH": os.pathsep.join(filter(None, (str(args.root), str(args.sdk),
                                                           os.environ.get("PYTHONPATH")))),
               "OPENBLAS_NUM_THREADS": str(len(affinities["decision"])),
               "OMP_NUM_THREADS": str(len(affinities["decision"]))}
        release = subprocess.Popen(command, cwd=args.root, env=env, start_new_session=True)
        while release.poll() is None:
            if any(process.poll() is not None for process in children.values()):
                raise RuntimeError("A frozen model service exited while the release was active")
            time.sleep(.5)
        return release.returncode
    except KeyboardInterrupt:
        return 130
    finally:
        try:
            if release is not None:
                stop_child(release, supervisor=True)
        finally:
            for process in children.values():
                stop_child(process)
            signal.signal(signal.SIGTERM, previous)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--archive", type=Path, help="Frozen training source archive")
    parser.add_argument("--spec", type=Path, help="Frozen GGUF backend manifest")
    parser.add_argument("--sdk", type=Path, help="Frozen SDK source directory")
    parser.add_argument("--backend-source", type=Path, help="Pinned llama.cpp checkout and existing build")
    parser.add_argument("--models", type=Path, help="Directory containing both pinned GGUFs")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--checkpoint-sha256")
    parser.add_argument("--training-driver-config", type=Path)
    parser.add_argument("--out", type=Path, help="Private persistent directory for the release receipts")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check", action="store_true", help="Verify frozen source and spec metadata offline")
    modes.add_argument("--testing-seat", metavar="SEAT_ID")
    modes.add_argument("--tournament", action="store_true")
    args = parser.parse_args(argv)
    args.root = args.root.resolve()
    args.sdk = (args.sdk or args.root / "starter").resolve()
    if not args.check:
        if not os.environ.get("SLURM_JOB_ID"):
            parser.error("Model inference requires a UCLA Slurm allocation")
        if args.root != Path(__file__).resolve().parents[1]:
            parser.error("Serving must invoke the launcher inside the same frozen source tree it verifies")
        for field in ("backend_source", "models", "checkpoint", "training_driver_config", "out"):
            path = getattr(args, field)
            if path is None:
                parser.error(f"Serving requires --{field.replace('_', '-')}")
            setattr(args, field, path.resolve())
        if not args.checkpoint_sha256 or not re.fullmatch(r"[a-f0-9]{64}", args.checkpoint_sha256):
            parser.error("Serving requires --checkpoint-sha256")
    lock, receipt = freeze_check(args.lock, args.root, args.archive, args.spec, args.sdk)
    if args.check:
        print(json.dumps({**receipt, "deployment_settings": lock["deployment_settings"]}, sort_keys=True))
        return 0
    return serve(args, lock, receipt)


if __name__ == "__main__":
    raise SystemExit(main())
