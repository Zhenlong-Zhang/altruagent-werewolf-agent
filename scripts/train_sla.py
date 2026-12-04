"""Train the SLA actor-critic on generated demonstrations and fresh population games."""

import argparse
from contextlib import contextmanager
from dataclasses import asdict
import fcntl
import hashlib
from importlib import import_module
import json
import math
import os
from pathlib import Path
import signal
from tempfile import TemporaryDirectory
from time import perf_counter


MILESTONES = (100, 200, 500, 1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000, 200_000, 500_000,
              1_000_000, 2_000_000, 5_000_000, 10_000_000)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--driver", help="Importable simulator/frontend factory as module:function")
    parser.add_argument("--driver-config", type=Path, help="Frontend configuration passed to the factory")
    parser.add_argument("--out", type=Path, required=True)
    initialize = parser.add_mutually_exclusive_group()
    initialize.add_argument("--resume", type=Path)
    initialize.add_argument("--warm-start", type=Path, help="Initialize a fresh experiment from another policy's weights")
    parser.add_argument("--skip-bc", action="store_true", help="Begin a warm-started run directly with PPO")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=71623)
    parser.add_argument("--width", type=int, default=1536)
    parser.add_argument("--heads", type=int, default=12)
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--embedding-width", type=int, default=1536)
    parser.add_argument("--bc-games", type=int, default=24)
    parser.add_argument("--bc-validation-games", type=int, default=8)
    parser.add_argument("--bc-epochs", type=int, default=2)
    parser.add_argument("--games-per-iteration", type=int, default=32)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--target-environment-steps", type=int)
    parser.add_argument("--population-window", type=int, default=0, help="0 keeps every historical generation")
    parser.add_argument("--compact-checkpoints", action="store_true")
    parser.add_argument("--previous-checkpoint", action="store_true", help="Keep one extra compact resume backup")
    parser.add_argument("--max-seconds", type=float, help="Bound teacher collection and stop starting rollout batches")
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--ppo-epochs", type=int, default=10)
    parser.add_argument("--minibatch", type=int, default=64)
    parser.add_argument("--reward-scale", type=float, default=1.)
    parser.add_argument("--value-profile", choices=("source", "raw-mse"), default="source",
                        help="Source uses ValueNorm and clipped Huber. Raw MSE is for legacy checkpoints.")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        parser.error("Submit SLA training and neural checks within a UCLA Slurm compute allocation")
    if not args.self_check and (not args.driver or ":" not in args.driver):
        parser.error("--driver must provide module:function")
    counts = (args.iterations, args.games_per_iteration, args.bc_games, args.bc_validation_games, args.bc_epochs)
    if (any(value < 1 for value in counts) or args.population_window < 0
            or args.target_environment_steps is not None and args.target_environment_steps < 1):
        parser.error("Expected positive rollout/BC counts and a nonnegative population window")
    if args.previous_checkpoint and not args.compact_checkpoints:
        parser.error("--previous-checkpoint requires --compact-checkpoints")
    if args.skip_bc and args.warm_start is None:
        parser.error("--skip-bc requires --warm-start")
    if args.max_seconds is not None and (not math.isfinite(args.max_seconds) or args.max_seconds <= 0):
        parser.error("--max-seconds must be finite and positive")
    return args


def checkpoint_digest(path):
    with path.open("rb") as stream:
        checksum = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def report(path, event):
    value = json.dumps(event, sort_keys=True, allow_nan=False)
    with path.open("a") as stream:
        stream.write(value + "\n")
    print(value, flush=True)


def start_or_restart_bootstrap(events, settings, plan, device):
    """Restart only an exactly identified pre-checkpoint teacher bootstrap."""
    if not events.exists():
        report(events, {"event": "started", "settings": settings, "bootstrap": plan, "device": device,
                        "job": os.environ["SLURM_JOB_ID"]})
        return
    payload = events.read_bytes()
    complete_length = payload.rfind(b"\n") + 1
    rows = [json.loads(line) for line in payload[:complete_length].splitlines()]
    partial = complete_length < len(payload)
    trailing_record = None
    if partial:
        try:
            trailing_record = json.loads(payload[complete_length:])
        except (json.JSONDecodeError, UnicodeDecodeError):
            pass
        else:
            if not isinstance(trailing_record, dict):
                raise ValueError("Invalid terminal audit line in bootstrap log")
            rows.append(trailing_record)
    starts = [row for row in rows if row["event"] == "started"]
    has_policy = ((events.parent / "latest.pt").exists() or (events.parent / "previous.pt").exists()
                  or any(events.parent.glob("policy-*.pt")) or any(events.parent.glob("snapshot-*.pt")))
    if (has_policy or len(starts) != 1 or any(row["event"] not in {"started", "bc_restarted", "bc_interrupted"}
                                             for row in rows)):
        raise ValueError("This output already has training state. Resume its checkpoint or use a new directory.")
    if starts[0].get("settings") != settings or starts[0].get("bootstrap") != plan or starts[0].get("device") != device:
        raise ValueError("Cannot restart behavior cloning with changed or unverifiable source and bootstrap settings")
    if partial and trailing_record is None:
        # Only repair a partial last audit write after verifying its prefix.
        with events.open("rb+") as stream:
            stream.truncate(complete_length)
    elif partial:
        with events.open("ab") as stream:
            stream.write(b"\n")
    report(events, {"event": "bc_restarted", "job": os.environ["SLURM_JOB_ID"],
                    "previous_job": rows[-1].get("job"), "repaired_partial_event": partial})


class BootstrapBudgetReached(BaseException):
    pass


@contextmanager
def teacher_deadline(deadline):
    """Interrupt only teacher collection, preserving previously committed game caches."""
    if deadline is None:
        yield
        return
    remaining = deadline - perf_counter()
    if remaining <= 0.:
        raise BootstrapBudgetReached
    if signal.getitimer(signal.ITIMER_REAL)[0]:
        raise RuntimeError("An existing process alarm conflicts with the teacher deadline")

    def interrupted(*_):
        raise BootstrapBudgetReached

    handler = signal.signal(signal.SIGALRM, interrupted)
    try:
        signal.setitimer(signal.ITIMER_REAL, remaining)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.)
        signal.signal(signal.SIGALRM, handler)


def milestones_crossed(previous, current):
    return [step for step in MILESTONES if previous < step <= current]


def write_latest(path, model, optimizer, previous, **metadata):
    from werewolf_agent.sla_mappo import save_checkpoint

    if previous and path.is_file():
        with TemporaryDirectory(dir=path.parent, prefix=".sla-backup-") as directory:
            temporary = Path(directory) / "checkpoint"
            os.link(path, temporary)
            os.replace(temporary, path.with_name("previous.pt"))
    save_checkpoint(path, model, optimizer, **metadata)
    return checkpoint_digest(path)


def ensure_snapshot(directory, snapshot, model, latest_sha256, settings):
    if snapshot is None:
        return
    import torch
    from werewolf_agent.sla_mappo import save_checkpoint

    path = directory / snapshot["name"]
    metadata = {"source_checkpoint_sha256": latest_sha256, "iteration": snapshot["iteration"],
                "milestones": snapshot["milestones"], "settings": settings}
    if path.exists():
        payload = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        if payload["metadata"] != metadata or payload["optimizer"] is not None:
            raise ValueError("Immutable population snapshot disagrees with committed training state")
    else:
        save_checkpoint(path, model, None, immutable=True, **metadata)


def source_hashes(driver_module):
    package = Path(__file__).resolve().parents[1] / "werewolf_agent"
    sources = {
        "trainer": Path(__file__), "driver": Path(driver_module.__file__),
        **{name: package / name for name in ("sla_policy.py", "sla_mappo.py", "sla_environment.py",
                                            "sla_language.py", "vendor/event_ppo.py",
                                            "vendor/sla_environment_original.py")},
    }
    return {label: checkpoint_digest(path) for label, path in sources.items()}


def load_warm_start(path, config, device):
    from werewolf_agent.sla_mappo import load_checkpoint

    source_sha = checkpoint_digest(path)
    model, payload = load_checkpoint(path, device)
    if model.config != config:
        raise ValueError("Warm start requires compatible policy dimensions and value profile")
    if checkpoint_digest(path) != source_sha:
        raise ValueError("Warm-start source changed while it was being loaded")
    metadata = payload["metadata"]
    source_settings = metadata.get("settings", {})
    lineage = {"checkpoint_sha256": source_sha, "checkpoint_name": path.name,
               "iteration": metadata.get("iteration"), "environment_steps": metadata.get("environment_steps"),
               "source_rules": source_settings.get("provenance", {}).get("rules")}
    return model, lineage


def check_bootstrap_restart(directory):
    from time import sleep

    settings = {"seed": 71623, "driver_config_sha256": "fixture"}
    plan = {"train_games": 64, "validation_games": 16, "source_sha256": {"trainer": "fixture"}}
    with TemporaryDirectory(dir=directory, prefix="bootstrap-fixture-") as temporary:
        events = Path(temporary) / "events.jsonl"
        start_or_restart_bootstrap(events, settings, plan, "cpu")
        try:
            with teacher_deadline(perf_counter() + .02):
                sleep(.1)
        except BootstrapBudgetReached:
            report(events, {"event": "bc_interrupted", "phase": "train", "reason": "time_budget"})
        else:
            raise AssertionError("Teacher deadline did not interrupt ongoing collection")
        with events.open("ab") as stream:
            stream.write(b'{"event":"bc_restar')
        start_or_restart_bootstrap(events, settings, plan, "cpu")
        rows = [json.loads(line) for line in events.read_text().splitlines()]
        assert [row["event"] for row in rows] == ["started", "bc_interrupted", "bc_restarted"]
        assert rows[-1]["repaired_partial_event"]
        for changed_settings, changed_plan in (({**settings, "seed": 1}, plan),
                                               (settings, {**plan, "train_games": 65}),
                                               (settings, {**plan, "source_sha256": {"trainer": "drift"}})):
            try:
                start_or_restart_bootstrap(events, changed_settings, changed_plan, "cpu")
            except ValueError:
                pass
            else:
                raise AssertionError("Bootstrap accepted changed seed, teacher plan or source")
        with events.open("a") as stream:
            # A complete commit event without its final newline still counts.
            stream.write('{"event":"behavior_cloning"}')
        try:
            start_or_restart_bootstrap(events, settings, plan, "cpu")
        except ValueError:
            pass
        else:
            raise AssertionError("Missing checkpoint was conflated with uncommitted teacher data")


def self_check(args, torch, device):
    from werewolf_agent.sla_mappo import (
        Demonstration, JointRollout, PPOConfig, SeatTrace, Transition, advantages_for, clone,
        flatten, load_checkpoint, optimizer_for, save_checkpoint, update,
    )
    from werewolf_agent.sla_policy import PolicyConfig, SLAActorCritic, SLAInput, act, collate
    from werewolf_agent.vendor.event_ppo import masked_distribution

    check_bootstrap_restart(args.out)
    rng = torch.Generator().manual_seed(args.seed)
    action_rng = torch.Generator(device=device).manual_seed(args.seed)
    model = SLAActorCritic(PolicyConfig(4, 8, 12, 3, 2)).to(device)
    config = PPOConfig(epochs=2, minibatch=4)
    optimizer = optimizer_for(model, config)
    state = SLAInput(torch.rand(4, generator=rng), torch.rand(8, generator=rng),
                     torch.rand((3, 8), generator=rng), [True, False, True])
    model.eval()
    slate = collate([state], model.config, device)
    logits, _ = model(*slate)
    assert masked_distribution(logits, slate[-1]).probs[0, 1] == 0
    permutation = torch.tensor([2, 0, 1], device=device)
    swapped = (slate[0], slate[1], slate[2][:, permutation], slate[3][:, permutation])
    with torch.inference_mode():
        original_logits, original_value = model(*slate)
        swapped_logits, swapped_value = model(*swapped)
        assert torch.allclose(original_logits[:, permutation], swapped_logits, atol=1e-6, rtol=0)
        assert torch.allclose(original_value, swapped_value, atol=1e-6, rtol=0)
    trace = SeatTrace((Transition(state, 0, -.3, 3., 1., 2),
                       Transition(state, 2, -.5, 5., 100. * config.gamma**3, 4)))
    values = advantages_for(trace, config)
    last = 100 * config.gamma**3 - 5
    first = 1 + config.gamma**2 * 5 - 3 + (config.gamma * config.lam)**2 * last
    assert abs(values[0][1] - first) < 1e-9 and abs(values[1][1] - last) < 1e-9
    cut = SeatTrace((Transition(state, 0, -.3, 3., 2., 3),), False, 4.)
    assert abs(advantages_for(cut, config)[0][1] - (2 + config.gamma**3 * 4 - 3)) < 1e-9
    frozen_mean, frozen_std = 2., 3.
    normalized_cut = advantages_for(cut, config, (frozen_mean, frozen_std))[0][1]
    assert abs(normalized_cut - (2 + config.gamma**3 * 14 - 11)) < 1e-9
    normalized_terminal = advantages_for(trace, config, (frozen_mean, frozen_std))[-1][1]
    assert abs(normalized_terminal - (100 * config.gamma**3 - 17)) < 1e-9
    before = next(model.parameters()).detach().clone()
    bc = clone(model, optimizer, [Demonstration("train", state, 2)] * 4,
               [Demonstration("evaluation", state, 2)], config, device, 2, rng)
    assert not torch.equal(before, next(model.parameters()))
    history = []
    for iteration in range(2):
        game_id, policy_id = f"game-{iteration}", f"policy-{iteration}"
        peers = {4: "style", 5: "style", 6: "past" if iteration else "style"}
        picks = [act(model, state, device, action_rng) for _ in range(4)]
        traces = {seat: SeatTrace((Transition(state, pick.action, pick.log_prob, pick.value,
                                             2. if seat < 2 else -2.),))
                  for seat, pick in enumerate(picks)}
        rollout = JointRollout(game_id, policy_id, (0, 1, 2, 3), traces, 3, peers)
        if iteration == 0:
            duplicate_seat = JointRollout(game_id, policy_id, (0, 1, 2, 2), traces, 3, peers)
            try:
                flatten([duplicate_seat], config, policy_id)
            except ValueError:
                pass
            else:
                raise AssertionError("Duplicate learner seats accepted")
            try:
                update(model, optimizer, [rollout], "stale", config, device, rng)
            except ValueError:
                pass
            else:
                raise AssertionError("Stale rollout policy accepted")
        before = next(model.parameters()).detach().clone()
        history.append(update(model, optimizer, [rollout], policy_id, config, device, rng))
        assert not torch.equal(before, next(model.parameters()))
    checkpoint = args.out / "self-check.pt"
    save_checkpoint(checkpoint, model, optimizer, self_check=True)
    restored, payload = load_checkpoint(checkpoint, device)
    restored_optimizer = optimizer_for(restored, config)
    restored_optimizer.load_state_dict(payload["optimizer"])
    with torch.inference_mode():
        assert all(torch.equal(a, b) for a, b in zip(model(*slate), restored(*slate)))
    assert len(restored_optimizer.state) == len(optimizer.state)
    warm_model, lineage = load_warm_start(checkpoint, model.config, device)
    warm_optimizer = optimizer_for(warm_model, config)
    assert not warm_optimizer.state and lineage["checkpoint_sha256"] == checkpoint_digest(checkpoint)
    with torch.inference_mode():
        assert all(torch.equal(a, b) for a, b in zip(model(*slate), warm_model(*slate)))
        assert all(torch.equal(a, b) for a, b in zip(model.value_normalizer.stats(),
                                                    warm_model.value_normalizer.stats()))
    if args.compact_checkpoints:
        directory = args.out / "compact"
        directory.mkdir()
        latest = directory / "latest.pt"
        settings = {"checkpoint_profile": "milestone-snapshots-v1"}
        snapshot = {"name": "snapshot-bc.pt", "iteration": 0, "milestones": []}
        first = write_latest(latest, model, optimizer, False, iteration=0, current_snapshot=snapshot)
        # Simulate an interrupted write at the point where the latest state
        # exists and its expected population snapshot has yet to be created.
        resumed, payload = load_checkpoint(latest, device)
        ensure_snapshot(directory, payload["metadata"]["current_snapshot"], resumed, first, settings)
        immutable = directory / snapshot["name"]
        original_snapshot = checkpoint_digest(immutable)
        ensure_snapshot(directory, snapshot, resumed, first, settings)
        archived, frozen = load_checkpoint(immutable, device)
        assert frozen["optimizer"] is None
        with torch.inference_mode():
            assert all(torch.equal(a, b) for a, b in zip(resumed(*slate), archived(*slate)))
        crossed = milestones_crossed(9_999, 20_100)
        assert crossed == [10_000, 20_000] and not milestones_crossed(20_100, 25_000)
        second = write_latest(latest, model, optimizer, True, iteration=1, current_snapshot=None)
        assert first != second and checkpoint_digest(directory / "previous.pt") == first
        assert checkpoint_digest(immutable) == original_snapshot
        assert load_checkpoint(latest, device)[1]["optimizer"] is not None
    report(args.out / "events.jsonl", {"event": "self_check", "bc": bc, "ppo": history,
                                      "terminal_and_truncated_gae": True, "restore_passed": True,
                                      "candidate_permutation_passed": True,
                                      "compact_checkpoint_passed": args.compact_checkpoints,
                                      "warm_start_weights_and_fresh_optimizer": True,
                                      "interrupted_bootstrap_restart_passed": True,
                                      "job": os.environ["SLURM_JOB_ID"]})


def train(args, torch, device):
    from werewolf_agent.sla_mappo import PPOConfig, clone, load_checkpoint, optimizer_for, save_checkpoint, update
    from werewolf_agent.sla_policy import PolicyConfig, SLAActorCritic

    run_started = perf_counter()
    compact, snapshot = args.compact_checkpoints, None
    module, name = args.driver.split(":", 1)
    driver_module = import_module(module)
    driver = getattr(driver_module, name)(args)
    config = PolicyConfig(width=args.width, heads=args.heads, blocks=args.blocks,
                          embedding_width=args.embedding_width, value_normalization=args.value_profile == "source")
    ppo = PPOConfig(learning_rate=args.learning_rate, epochs=args.ppo_epochs,
                    minibatch=args.minibatch, reward_scale=args.reward_scale, value_profile=args.value_profile)
    provenance = getattr(driver, "provenance", {})
    settings = {"seed": args.seed, "model_config": asdict(config), "ppo": asdict(ppo),
                "driver": args.driver, "provenance": provenance,
                "driver_config_sha256": checkpoint_digest(args.driver_config) if args.driver_config else None}
    latest = args.out / "latest.pt"
    if compact:
        settings.update(checkpoint_profile="milestone-snapshots-v1", milestone_steps=list(MILESTONES),
                        source_sha256=source_hashes(driver_module))
    events = args.out / "events.jsonl"
    if args.resume:
        if args.resume.resolve().parent != args.out.resolve():
            raise ValueError("Resume within the original output directory")
        if compact and args.resume.resolve() != latest.resolve():
            raise ValueError("Resume the compact run with its latest.pt checkpoint")
        model, payload = load_checkpoint(args.resume, device)
        if payload["optimizer"] is None:
            raise ValueError("An inference-only population snapshot is not resumable")
        metadata = payload["metadata"]
        saved = metadata["settings"]
        if "value_profile" not in saved["ppo"]:
            saved = {**saved, "ppo": {**saved["ppo"], "value_profile": "raw-mse", "huber_delta": 10.},
                     "model_config": {**saved["model_config"], "value_normalization": False}}
        if "warm_start" in saved:
            settings["warm_start"] = saved["warm_start"]
        if saved != settings:
            raise ValueError("Resume changes the model, trainer or frontend identity")
        optimizer = optimizer_for(model, ppo)
        optimizer.load_state_dict(payload["optimizer"])
        iteration, total_steps = metadata["iteration"], metadata["environment_steps"]
        history = list(metadata["population"])
        game_ids = set(metadata["training_game_ids"])
        policy_path = args.resume
        policy_sha = checkpoint_digest(policy_path)
        if compact:
            snapshot = metadata["current_snapshot"]
            ensure_snapshot(args.out, snapshot, model, policy_sha, settings)
        report(events, {"event": "resumed", "iteration": iteration, "environment_steps": total_steps,
                        "job": os.environ["SLURM_JOB_ID"]})
    else:
        started = perf_counter()
        model = None
        if args.warm_start:
            if args.warm_start.resolve().parent == args.out.resolve():
                raise ValueError("Warm start must write to a directory separate from the source run")
            model, lineage = load_warm_start(args.warm_start, config, device)
            settings["warm_start"] = {**lineage, "skip_bc": args.skip_bc}
        plan = {"train_games": args.bc_games, "validation_games": args.bc_validation_games,
                "epochs": args.bc_epochs, "torch_threads": args.torch_threads,
                "source_sha256": settings.get("source_sha256") or source_hashes(driver_module)}
        start_or_restart_bootstrap(events, settings, plan, str(device))
        if model is None:
            torch.manual_seed(args.seed)
            model = SLAActorCritic(config).to(device)
        optimizer = optimizer_for(model, ppo)
        if args.skip_bc:
            bc, game_ids = None, set()
        else:
            deadline = None if args.max_seconds is None else run_started + args.max_seconds
            phase = "train"
            try:
                with teacher_deadline(deadline):
                    examples = sorted(driver.demonstrations("train", args.bc_games, args.seed),
                                      key=lambda row: row.game_id)
                    phase = "validation"
                    validation = sorted(driver.demonstrations("validation", args.bc_validation_games, args.seed + 1),
                                        key=lambda row: row.game_id)
            except BootstrapBudgetReached:
                report(events, {"event": "bc_interrupted", "phase": phase, "reason": "time_budget",
                                "elapsed_seconds": perf_counter() - run_started, "job": os.environ["SLURM_JOB_ID"]})
                return
            rng = torch.Generator().manual_seed(args.seed + 2)
            bc = clone(model, optimizer, examples, validation, ppo, device, args.bc_epochs, rng)
            game_ids = {row.game_id for row in [*examples, *validation]}
        iteration, total_steps, history = 0, 0, []
        metadata = dict(settings=settings, iteration=0, environment_steps=0, population=history,
                        training_game_ids=sorted(game_ids))
        if compact:
            policy_path = latest
            initial_snapshot = "snapshot-transfer.pt" if args.skip_bc else "snapshot-bc.pt"
            snapshot = {"name": initial_snapshot, "iteration": 0, "milestones": []}
            policy_sha = write_latest(policy_path, model, optimizer, args.previous_checkpoint,
                                      current_snapshot=snapshot, **metadata)
            ensure_snapshot(args.out, snapshot, model, policy_sha, settings)
        else:
            policy_path = args.out / "policy-000000.pt"
            save_checkpoint(policy_path, model, optimizer, **metadata)
            policy_sha = checkpoint_digest(policy_path)
        event = "warm_start_without_bc" if args.skip_bc else "behavior_cloning"
        report(events, {"event": event, "result": bc, "checkpoint": policy_path.name,
                        "checkpoint_sha256": policy_sha, "population_snapshot": snapshot,
                        "teacher_receipts": getattr(driver, "demonstration_metrics", {}),
                        "seconds": perf_counter() - started})
    for current in range(iteration + 1, iteration + args.iterations + 1):
        if args.target_environment_steps is not None and total_steps >= args.target_environment_steps:
            break
        if args.max_seconds is not None and perf_counter() - run_started >= args.max_seconds:
            report(events, {"event": "time_budget_stop", "next_iteration": current,
                            "environment_steps": total_steps, "checkpoint_sha256": policy_sha,
                            "elapsed_seconds": perf_counter() - run_started})
            break
        next_path = latest if compact else args.out / f"policy-{current:06d}.pt"
        if not compact and next_path.exists():
            raise ValueError("New policy would overwrite an immutable population checkpoint")
        collection_seed = args.seed + 1000 * current
        selected = history[-args.population_window:] if args.population_window else history
        population = tuple(args.out / name for name in selected)
        if any(not checkpoint.is_file() for checkpoint in population):
            raise ValueError("Missing a historical population checkpoint")
        policy_id = policy_sha
        report(events, {"event": "collecting", "iteration": current, "seed": collection_seed,
                        "checkpoint_sha256": policy_id, "population": selected})
        started = perf_counter()
        model.eval()
        rollouts = list(driver.collect(model, args.games_per_iteration, collection_seed,
                                       policy_id, population, device))
        if len(rollouts) != args.games_per_iteration:
            raise ValueError("Population rollout driver returned a different number of games")
        fresh_ids = {rollout.game_id for rollout in rollouts}
        if len(fresh_ids) != len(rollouts) or fresh_ids & game_ids:
            raise ValueError("A training generation reused a BC, validation or rollout game ID")
        rollout_seconds = perf_counter() - started
        report(events, {"event": "collected", "iteration": current, "games": len(rollouts),
                        "seconds": rollout_seconds})
        rng = torch.Generator().manual_seed(collection_seed + 1)
        result = update(model, optimizer, rollouts, policy_id, ppo, device, rng)
        game_ids.update(fresh_ids)
        previous_steps = total_steps
        total_steps += result["environment_steps"]
        if compact:
            if snapshot is not None:
                history.append(snapshot["name"])
            crossed = milestones_crossed(previous_steps, total_steps)
            snapshot = ({"name": f"snapshot-step-{crossed[-1]:09d}.pt", "iteration": current,
                         "milestones": crossed} if crossed else None)
        else:
            history.append(policy_path.name)
        policy_path = next_path
        metadata = dict(settings=settings, iteration=current, environment_steps=total_steps,
                        population=history, training_game_ids=sorted(game_ids))
        if compact:
            policy_sha = write_latest(policy_path, model, optimizer, args.previous_checkpoint,
                                      current_snapshot=snapshot, **metadata)
            ensure_snapshot(args.out, snapshot, model, policy_sha, settings)
        else:
            save_checkpoint(policy_path, model, optimizer, **metadata)
            policy_sha = checkpoint_digest(policy_path)
        report(events, {"event": "updated", "iteration": current, "result": result,
                        "environment_steps": total_steps, "checkpoint": policy_path.name,
                        "checkpoint_sha256": policy_sha, "population_snapshot": snapshot,
                        "rollout_seconds": rollout_seconds, "total_seconds": perf_counter() - started})


def main():
    args = arguments()
    import torch

    if args.torch_threads < 1:
        raise ValueError("Expected positive Torch thread count")
    torch.set_num_threads(args.torch_threads)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.self_check:
            self_check(args, torch, device)
        else:
            train(args, torch, device)


if __name__ == "__main__":
    main()
