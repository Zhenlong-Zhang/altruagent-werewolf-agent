"""Own two loopback llama.cpp services and a resumable SLA learning process."""
import argparse
import hashlib
import importlib.metadata
import math
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_ready(process, port, timeout=900):
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        if process.poll() is not None:
            raise RuntimeError("A llama.cpp service exited before readiness; inspect its own log")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as result:
                if result.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(1)
    raise TimeoutError("Model service did not become ready")


def service_command(server, kind, model_path, alias, affinity, port, gpu_layers="99", chat_slots=2):
    """Shared immutable model-serving settings for training and competition."""
    command = ["taskset", "-c", ",".join(map(str, affinity)), str(server), "--host", "127.0.0.1",
               "--port", str(port), "--model", str(model_path), "--alias", alias,
               "--n-gpu-layers", str(gpu_layers), "--threads", str(len(affinity)),
               "--threads-batch", str(len(affinity)), "--metrics"]
    if kind == "chat":
        command += ["--parallel", str(chat_slots), "--ctx-size", str(8192 * chat_slots),
                    "--batch-size", "1024", "--ubatch-size", "512", "--cont-batching", "--jinja"]
    elif kind == "embedding":
        command += ["--embedding", "--pooling", "last", "--parallel", "1", "--ctx-size", "8192",
                    "--batch-size", "8192", "--ubatch-size", "8192"]
    else:
        raise ValueError("Unknown SLA model service")
    return command


def allocation_end_time(job):
    """Use the actual allocation end, including a backfill-reduced time limit."""
    value = os.environ.get("SLURM_JOB_END_TIME")
    if value:
        deadline = float(value)
    else:
        value = subprocess.check_output(["squeue", "-h", "-j", job, "-o", "%e"], text=True).strip()
        deadline = time.mktime(time.strptime(value, "%Y-%m-%dT%H:%M:%S"))
    if not math.isfinite(deadline) or deadline <= time.time():
        raise ValueError("Cannot verify a future Slurm allocation end time")
    return deadline


def execution_budget(requested_seconds, directory, job):
    """Allow an explicit job-scoped clock override for an already queued batch."""
    path = directory / "execution-budgets" / (job + ".json")
    if not path.exists():
        return requested_seconds, None
    raw = path.read_bytes()
    record = json.loads(raw)
    seconds = record.get("max_training_seconds")
    if (set(record) != {"version", "slurm_job_id", "max_training_seconds"}
            or record["version"] != 1 or record["slurm_job_id"] != job
            or type(seconds) not in (int, float) or not math.isfinite(seconds)
            or not 0 < seconds <= 86400):
        raise ValueError("Invalid job-scoped execution budget")
    return seconds, {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), **record}


def execution_profile(job):
    """Read the explicit single-allocation profile shipped with a frozen archive."""
    path = Path(__file__).resolve().parents[1] / "execution-profile.json"
    if not path.exists():
        return None
    raw = path.read_bytes()
    record = json.loads(raw)
    name = record.get("run_name", "")
    if (set(record) != {"version", "slurm_job_id", "rules", "run_name"}
            or record["version"] != 1 or record["slurm_job_id"] != job
            or record["rules"] not in {"source", "altruagent"}
            or not isinstance(name, str) or not name.isascii() or len(name) > 80
            or not name.replace("-", "").replace("_", "").isalnum()):
        raise ValueError("Frozen execution profile disagrees with its allocated job")
    return {**record, "sha256": hashlib.sha256(raw).hexdigest()}


def final_stack_preflight(spec_path, job):
    """Require the frozen training/deployment stack before collecting experience."""
    root = Path(__file__).resolve().parents[1]
    base = spec_path.resolve().parent
    lock = base / "final-stack-lock.json"
    archive = base / "runs" / job / "source.tgz"
    captured_spec = base / "runs" / job / "models-gguf.json"
    captured_bytes = captured_spec.read_bytes()
    model_spec_sha = hashlib.sha256(captured_bytes).hexdigest()
    if model_spec_sha != json.loads(lock.read_bytes())["models_spec_sha256"]:
        raise ValueError("Captured model manifest differs from the frozen stack")
    if captured_bytes != spec_path.read_bytes():
        raise ValueError("Model manifest changed after the batch captured its inputs")
    command = [sys.executable, "scripts/check_final_sla_stack.py", "--lock", str(lock),
               "--root", str(root), "--archive", str(archive), "--models", str(captured_spec),
               "--sdk", str(root / "starter"), "--deployment"]
    env = {**os.environ, "PYTHONPATH": str(root) + os.pathsep + str(root / "starter")
           + os.pathsep + os.environ.get("PYTHONPATH", "")}
    subprocess.run(command, check=True, env=env, cwd=root)
    subprocess.run([sys.executable, "scripts/check_sla_live.py"], check=True, env=env, cwd=root)
    return {"lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest(),
            "models_spec_sha256": model_spec_sha, "model_spec": json.loads(captured_bytes),
            "offline_sdk_launcher_passed": True}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--server", type=Path, required=True)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--spec", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rules", choices=("source", "altruagent"), default="source")
    p.add_argument("--max-seconds", type=float, default=20 * 3600)
    p.add_argument("--bc-games", type=int, default=64)
    p.add_argument("--bc-validation-games", type=int, default=16)
    p.add_argument("--parallel-games", type=int, default=8)
    p.add_argument("--chat-slots", type=int, default=4)
    p.add_argument("--gpu-layers", default="0")
    p.add_argument("--warm-start", type=Path, help="Initialize a separate target run from frozen source weights")
    p.add_argument("--skip-bc", action="store_true", help="Use the transferred policy directly as the target PPO starting point")
    a = p.parse_args()
    if a.skip_bc and a.warm_start is None:
        p.error("--skip-bc requires --warm-start")
    if a.warm_start is not None and (not a.warm_start.is_file() or (a.out / "train/latest.pt").exists()):
        p.error("Use an existing frozen warm-start checkpoint for a new run; omit transfer flags when resuming")
    if not os.environ.get("SLURM_JOB_ID"):
        p.error("Run on a UCLA compute allocation")
    job = os.environ["SLURM_JOB_ID"]
    cli_rules, cli_out = a.rules, a.out
    profile_receipt = execution_profile(job)
    if profile_receipt is not None:
        a.rules = profile_receipt["rules"]
        a.out = a.out.parent / profile_receipt["run_name"]
    a.out.mkdir(parents=True, exist_ok=True)
    frozen_stack = final_stack_preflight(a.spec, job) if profile_receipt is not None else None
    spec = frozen_stack["model_spec"] if frozen_stack is not None else json.loads(a.spec.read_text())
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) < 16:
        raise ValueError("Allocate at least 16 CPUs for the two real language services")
    train_n = min(8, len(cpus) // 8)
    embed_n = max(4, len(cpus) // 4)
    chat_cpus, embed_cpus, train_cpus = cpus[:-(embed_n + train_n)], cpus[-(embed_n + train_n):-train_n], cpus[-train_n:]
    ports = [free_port(), free_port()]
    while ports[1] == ports[0]:
        ports[1] = free_port()
    os.environ["SLA_CHAT_ENDPOINT"] = f"http://127.0.0.1:{ports[0]}/v1"
    os.environ["SLA_EMBED_ENDPOINT"] = f"http://127.0.0.1:{ports[1]}/v1"
    requested_seconds, budget_receipt = execution_budget(a.max_seconds, cli_out, job)
    logs = a.out / ("services-" + job)
    logs.mkdir(exist_ok=True)
    processes, streams = [], []
    try:
        for kind, port, affinity in (("chat", ports[0], chat_cpus), ("embedding", ports[1], embed_cpus)):
            record = spec[kind]
            path = a.models / record["filename"]
            command = service_command(a.server, kind, path, record["alias"], affinity, port,
                                      a.gpu_layers, a.chat_slots)
            stream = (logs / (kind + ".log")).open("wb")
            streams.append(stream)
            env = {name: value for name, value in os.environ.items()
                   if not name.startswith(("LLAMA_ARG_", "ALTRUAGENT_"))}
            env.update(OPENBLAS_NUM_THREADS=str(len(affinity)), OMP_NUM_THREADS=str(len(affinity)))
            processes.append(subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, env=env))
        for process, port in zip(processes, ports):
            wait_ready(process, port)
        allocation_end = allocation_end_time(job)
        # Installation and model loading have already used allocation time.
        # Keep a reserve for cloning, a batch boundary and checkpoint writes.
        reserve_seconds = 1200
        training_seconds = min(requested_seconds, allocation_end - time.time() - reserve_seconds)
        if not math.isfinite(training_seconds) or training_seconds <= 0:
            raise RuntimeError("Insufficient allocation time left for a resumable training chunk")
        # Endpoints and transient cache stay out of immutable training configuration.
        config = {
            "endpoint": "env:SLA_CHAT_ENDPOINT", "embedding_endpoint": "env:SLA_EMBED_ENDPOINT",
            "model": spec["chat"]["alias"], "model_revision": spec["chat"]["revision"] + ":" + spec["chat"]["sha256"],
            "embedding_model": spec["embedding"]["alias"], "embedding_revision": spec["embedding"]["revision"] + ":" + spec["embedding"]["sha256"],
            "backend_revision": spec["backend"]["revision"], "precision": "GGUF-Q4_K_M",
            "cache_dir": None, "audit_dir": str(a.out / "audit"), "parallel_games": a.parallel_games,
            "max_concurrency": max(8, 2 * a.chat_slots), "request_timeout": 900,
            "gamma": .95, "rules": a.rules, "reward_mode": "paper", "max_rounds": 100,
        }
        config_path = a.out / "driver.json"
        encoded = json.dumps(config, indent=2) + "\n"
        if config_path.exists() and config_path.read_text() != encoded:
            raise ValueError("Resume changes the frozen frontend or environment configuration")
        config_path.write_text(encoded)
        receipt = {"job": job, "spec": spec, "ports": ports, "rules": a.rules, "frozen_stack": frozen_stack,
            "cli_rules": cli_rules, "output_directory": str(a.out), "execution_profile": profile_receipt, "affinity": {"chat": chat_cpus,
            "embedding": embed_cpus, "trainer": train_cpus}, "gpu_layers": a.gpu_layers,
            "allocation_end_time_unix": allocation_end, "training_seconds_budget": training_seconds,
            "requested_training_seconds": requested_seconds, "cli_training_seconds": a.max_seconds,
            "execution_budget": budget_receipt, "finish_reserve_seconds": reserve_seconds,
            "python": sys.version, "packages": {name: importlib.metadata.version(name)
                for name in ("torch", "httpx", "safetensors")}}
        with a.server.open("rb") as stream:
            receipt["server_binary_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        (logs / "runtime.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps({"event": "real_language_services_ready", "job": job, "profile": receipt}), flush=True)
        run = a.out / "train"
        command = ["taskset", "-c", ",".join(map(str, train_cpus)), sys.executable, "scripts/train_sla.py",
            "--driver", "werewolf_agent.sla_driver:factory", "--driver-config", str(config_path),
            "--out", str(run), "--device", "cpu", "--torch-threads", str(train_n),
            "--compact-checkpoints", "--max-seconds", str(training_seconds),
            "--bc-games", str(a.bc_games), "--bc-validation-games", str(a.bc_validation_games),
            "--bc-epochs", "10", "--games-per-iteration", "8", "--iterations", "100000",
            "--target-environment-steps", "10000000", "--minibatch", "64"]
        if (run / "latest.pt").exists():
            command += ["--resume", str(run / "latest.pt")]
        elif a.warm_start is not None:
            command += ["--warm-start", str(a.warm_start.resolve())]
            if a.skip_bc:
                command += ["--skip-bc"]
        result = subprocess.run(command)
        if result.returncode:
            raise RuntimeError(f"SLA trainer failed with exit {result.returncode}")
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        for stream in streams:
            stream.close()


if __name__ == "__main__":
    main()
