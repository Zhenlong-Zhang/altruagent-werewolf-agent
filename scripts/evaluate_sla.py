"""Compare frozen SLA BC and PPO checkpoints on fresh paired simulator scenarios."""

import argparse
import asyncio
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import random
from statistics import median
from time import perf_counter


ARMS = ("bc", "ppo")
PROFILES = {
    "source": ("Werewolf", "Werewolf", "Seer", "Doctor", "Villager", "Villager", "Villager"),
    "altruagent": ("Werewolf", "Werewolf", "Seer", "Villager", "Villager", "Villager", "Villager"),
}
BACKEND_FIELDS = ("model", "model_revision", "embedding_model", "embedding_revision")
BOOTSTRAP_DRAWS = 20_000


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def key(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_new(path, value):
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    path.chmod(0o600)


def training_lineage(events, metadata, checkpoint_hashes):
    """Bind the two artifacts to one uninterrupted sequence of policy updates."""
    starts = [row for row in events if row["event"] == "started"]
    cloning = [row for row in events if row["event"] == "behavior_cloning"]
    if len(starts) != 1 or len(cloning) != 1 or starts[0]["settings"] != metadata["bc"]["settings"]:
        raise ValueError("Training ledger does not identify one matching BC run")
    end = metadata["ppo"]["iteration"]
    updates, collections = {}, defaultdict(set)
    for row in events:
        iteration = row.get("iteration", 0)
        if row["event"] == "collecting" and 1 <= iteration <= end:
            collections[iteration].add(row["checkpoint_sha256"])
        if row["event"] == "updated" and 1 <= iteration <= end:
            if iteration in updates:
                raise ValueError("Training ledger has duplicate committed generations")
            updates[iteration] = row
    parent = cloning[0]["checkpoint_sha256"]
    for iteration in range(1, end + 1):
        if iteration not in updates or collections[iteration] != {parent}:
            raise ValueError("PPO checkpoint has no complete BC-to-PPO ledger chain")
        parent = updates[iteration]["checkpoint_sha256"]
    receipts = {}
    for arm, row in zip(ARMS, (cloning[0], updates[end]), strict=True):
        saved = metadata[arm]
        source = saved.get("source_checkpoint_sha256")
        if source is not None:
            snapshot = row.get("population_snapshot") or {}
            if (source != row["checkpoint_sha256"] or snapshot.get("iteration") != saved["iteration"]
                    or snapshot.get("milestones") != saved.get("milestones")):
                raise ValueError(f"{arm} snapshot cannot be bound to the training ledger")
        elif checkpoint_hashes[arm] != row["checkpoint_sha256"]:
            raise ValueError(f"{arm} checkpoint digest differs from the training ledger")
        receipts[arm] = {"iteration": saved["iteration"], "artifact_sha256": checkpoint_hashes[arm],
                         "training_checkpoint_sha256": row["checkpoint_sha256"]}
    return receipts


def scenarios(number, seed, rules, bc_peers):
    distribution = PROFILES[rules]
    scheduled_roles = []
    for block in range((number + 6) // 7):
        roles = list(distribution)
        random.Random(key(["sla-eval-focal-role-v1", seed, block, rules])).shuffle(roles)
        scheduled_roles.extend(roles)
    result = []
    for index, focal_role in enumerate(scheduled_roles[:number]):
        scenario_id = key(["sla-evaluation-r11-v1", rules, seed, index])
        focal = int(key(["focal-seat", scenario_id])[:16], 16) % 7
        others = [i for i in range(7) if i != focal]
        roles = list(distribution)
        roles.remove(focal_role)
        random.Random(key(["other-roles", scenario_id])).shuffle(roles)
        roles.insert(focal, focal_role)
        rng = random.Random(key(["peers", scenario_id]))
        fixed_bc = set(rng.sample(others, bc_peers))
        peers = {}
        for seat in others:
            styles = ("quiet", "active", "aggressive") if roles[seat] == "Werewolf" else (
                "secretive", "proactive", "default")
            peers[str(seat)] = "checkpoint:bc" if seat in fixed_bc else "style:" + rng.choice(styles)
        arm_order = sorted(ARMS, key=lambda arm: key(["launch-order", scenario_id, arm]))
        result.append({"scenario_id": scenario_id, "index": index, "focal": focal, "focal_role": focal_role,
                       "roles": roles, "environment_seed": int(key(["environment", scenario_id])[:8], 16),
                       "peer_labels": peers, "arm_order": arm_order})
    return result


def frontend(config, seed):
    from werewolf_agent.sla_language import LanguageFrontend

    def endpoint(name):
        value = config[name]
        return os.environ[value[4:]] if value.startswith("env:") else value

    return LanguageFrontend(endpoint("endpoint"), config["model"], config["embedding_model"], None,
                            embedding_endpoint=endpoint("embedding_endpoint"), seed=seed,
                            timeout=float(config.get("request_timeout", 180)),
                            max_concurrency=int(config.get("max_concurrency", 24)),
                            model_revision=config["model_revision"], embedding_revision=config["embedding_revision"],
                            embedding_dimensions=config.get("embedding_dimensions"),
                            chat_options=config.get("chat_options"), embedding_width=1536)


@dataclass
class Game:
    scenario: dict
    arm: str
    environment: object
    observations: list
    counts: Counter = field(default_factory=Counter)
    started: float = field(default_factory=perf_counter)


def call_counts(game, receipt):
    for call in (receipt or {}).get("calls", ()):
        game.counts[f"call/{call.get('kind')}/{call.get('status')}"] += 1
        for name in ("prompt_tokens", "completion_tokens"):
            game.counts[name] += call.get(name, 0)


async def run_games(args, config, declared, models, checkpoint_hashes, device, journal, decisions):
    import torch
    from werewolf_agent.sla_environment import SLAEnvironment
    from werewolf_agent.sla_policy import collate
    from werewolf_agent.vendor.event_ppo import masked_distribution

    outcomes = {}

    def record(game, status, error=None):
        spec, env = game.scenario, game.environment
        row = {"scenario_id": spec["scenario_id"], "arm": game.arm, "status": status,
               "focal_role": spec["focal_role"], "raw_events": env.tick,
               "elapsed_seconds": perf_counter() - game.started, "counts": dict(game.counts)}
        if status == "complete":
            if env.winner not in {"wolf", "village"}:
                raise ValueError("Completed scenario lacks a faction winner")
            row.update(winner=env.winner, win=(env.winner == "wolf") == (spec["focal_role"] == "Werewolf"))
        if error is not None:
            row["error_type"] = type(error).__name__
        identity = (spec["scenario_id"], game.arm)
        if identity in outcomes:
            raise ValueError("Scenario-arm outcome was already recorded")
        outcomes[identity] = row
        journal.write(canonical(row) + "\n")
        journal.flush()
        os.fsync(journal.fileno())

    async with frontend(config, args.seed) as bc, frontend(config, args.seed) as ppo:
        clients = {"bc": bc, "ppo": ppo}
        for offset in range(0, len(declared), args.parallel_pairs):
            active = []
            for spec in declared[offset:offset + args.parallel_pairs]:
                for arm in spec["arm_order"]:
                    env = SLAEnvironment(seed=spec["environment_seed"], rules=args.rules,
                                         reward_mode=args.reward, max_rounds=args.max_rounds,
                                         discussion_passes=args.discussion_passes)
                    active.append(Game(spec, arm, env, env.reset(roles=spec["roles"])))
            while active:
                requests, owners = [], []
                actions = {id(game): [None] * 7 for game in active}
                for game in active:
                    spec, env = game.scenario, game.environment
                    scenario_id = spec["scenario_id"]
                    client = clients[game.arm]
                    for seat, observation in enumerate(game.observations):
                        if observation is None:
                            continue
                        if observation["id"] != seat:
                            raise ValueError("Simulator changed acting-seat ownership")
                        view = {**observation, "owner": {"game_id": scenario_id, "seat": seat},
                                "inference_seed": int(key([scenario_id, env.tick, seat])[:8], 16)}
                        label = ("checkpoint:" + game.arm if seat == spec["focal"] else spec["peer_labels"][str(seat)])
                        method, identity = label.split(":", 1)
                        game.counts[f"requests/{'focal' if seat == spec['focal'] else 'peer'}/{view['phase']}"] += 1
                        requests.append(client.choose(view, style=identity) if method == "style" else client.prepare(view))
                        owners.append((game, seat, method, identity))
                if not requests:
                    raise ValueError("An active evaluation scenario has no legal request")
                responses = await asyncio.gather(*requests, return_exceptions=True)
                failures, groups = {}, defaultdict(list)
                for (game, seat, method, identity), response in zip(owners, responses, strict=True):
                    game_key = id(game)
                    if isinstance(response, Exception):
                        failures.setdefault(game_key, response)
                        call_counts(game, getattr(response, "receipt", None))
                        game.counts[f"request_errors/{type(response).__name__}"] += 1
                    elif method == "style":
                        actions[game_key][seat] = response["action"]
                    else:
                        call_counts(game, response.receipt)
                        groups[identity].append((game, seat, response))
                for identity, group in groups.items():
                    for game, seat, prepared in group:
                        if id(game) in failures:
                            continue
                        try:
                            # Singleton scoring keeps the arithmetic independent of companion slates.
                            model = models[identity]
                            with torch.inference_mode():
                                inputs = collate([prepared.state], model.config, device)
                                logits, _ = model(*inputs)
                                distribution = masked_distribution(logits, inputs[-1])
                                raw_mass = distribution.probs[0].tolist()
                                total = math.fsum(raw_mass)
                                probabilities = [probability / total for probability in raw_mass]
                                scenario_id, tick = game.scenario["scenario_id"], game.environment.tick
                                draw_key = key(["sla-eval-policy-draw-v1", args.seed, scenario_id, tick, seat])
                                uniform = (int(draw_key[:16], 16) >> 11) / 2**53 if args.mode == "sample" else None
                                if uniform is None:
                                    chosen = int(logits[0].argmax())
                                else:
                                    # Accumulate the explicitly masked legal mass without choosing padding.
                                    cumulative = 0.
                                    chosen = max(i for i, probability in enumerate(probabilities) if probability > 0.)
                                    for i, probability in enumerate(probabilities):
                                        cumulative += probability
                                        if uniform < cumulative:
                                            chosen = i
                                            break
                                action = prepared.candidates[chosen]["action"]
                                actions[id(game)][seat] = action
                                if seat == game.scenario["focal"]:
                                    entropy = -math.fsum(probability * math.log(probability)
                                                         for probability in probabilities if probability > 0.)
                                    row = {"scenario_id": scenario_id, "arm": game.arm, "seat": seat, "tick": tick,
                                           "phase": game.observations[seat]["phase"], "mode": args.mode,
                                           "temperature": 1., "draw_key": draw_key, "uniform": uniform,
                                           "inference_seed": int(key([scenario_id, tick, seat])[:8], 16),
                                           "seed": args.seed, "checkpoint_sha256": checkpoint_hashes[identity],
                                           "choice_index": chosen, "slate_sha256": key(prepared.candidates),
                                           "log_probability": math.log(probabilities[chosen]),
                                           "entropy": entropy, "probabilities": probabilities}
                                    decisions.write(canonical(row) + "\n")
                        except Exception as exc:
                            failures[id(game)] = exc
                remaining = []
                for game in active:
                    client = clients[game.arm]
                    game_key = id(game)
                    if game_key in failures:
                        record(game, "failed", failures[game_key])
                    else:
                        try:
                            observations, _, terminal, info = game.environment.step(actions[game_key])
                        except Exception as exc:
                            record(game, "failed", exc)
                        else:
                            if terminal:
                                record(game, "complete")
                            elif info.get("truncated"):
                                record(game, "truncated")
                            else:
                                game.observations = observations
                                remaining.append(game)
                                continue
                    client.discard_game(game.scenario["scenario_id"])
                active = remaining
            decisions.flush()
            os.fsync(decisions.fileno())
            print(canonical({"event": "batch_finished", "issued_scenarios": min(offset + args.parallel_pairs, len(declared)),
                             "recorded_arm_games": len(outcomes)}), flush=True)
    return outcomes


def exact_p(better, worse):
    discordant = better + worse
    return min(1., 2 * sum(math.comb(discordant, i) for i in range(min(better, worse) + 1)) / 2**discordant)


def read_outcomes(path, declared):
    expected = {spec["scenario_id"]: spec["focal_role"] for spec in declared}
    outcomes = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        identity = (row["scenario_id"], row["arm"])
        status = row["status"]
        if (identity in outcomes or identity[0] not in expected or identity[1] not in ARMS
                or expected[identity[0]] != row["focal_role"] or status not in {"complete", "failed", "truncated"}):
            raise ValueError("Unissued, duplicate or malformed outcome row")
        if status == "complete":
            winner, win = row["winner"], row["win"]
            if (winner not in {"wolf", "village"} or type(win) is not bool
                    or win != ((winner == "wolf") == (row["focal_role"] == "Werewolf"))):
                raise ValueError("Completion does not match the declared focal faction")
        elif "win" in row or "winner" in row:
            raise ValueError("An incomplete game cannot carry an outcome")
        outcomes[identity] = row
    return outcomes


def summarize(declared, outcomes, seed):
    arms = {arm: Counter() for arm in ARMS}
    role_stats = {role: {arm: Counter() for arm in ARMS} for role in sorted({s["focal_role"] for s in declared})}
    requests = {arm: Counter() for arm in ARMS}
    comparisons = defaultdict(list)
    clocks = {arm: [] for arm in ARMS}
    bounds = [0, 0]
    for spec in declared:
        role = spec["focal_role"]
        scores = []
        for arm in ARMS:
            row = outcomes.get((spec["scenario_id"], arm), {"status": "unrecorded"})
            status = row["status"]
            arms[arm][status] += 1
            role_stats[role][arm][status] += 1
            requests[arm].update(row.get("counts", {}))
            if "elapsed_seconds" in row:
                clocks[arm].append(row["elapsed_seconds"])
            score = int(row["win"]) if status == "complete" else None
            if score is not None:
                arms[arm]["wins"] += score
                role_stats[role][arm]["wins"] += score
            scores.append(score)
        bc, ppo = scores
        if bc is not None and ppo is not None:
            comparisons[role].append(ppo - bc)
        bounds[0] += (ppo if ppo is not None else 0) - (bc if bc is not None else 1)
        bounds[1] += (ppo if ppo is not None else 1) - (bc if bc is not None else 0)
    differences = [difference for role in sorted(comparisons) for difference in comparisons[role]]
    n = len(differences)
    better, worse = differences.count(1), differences.count(-1)
    interval = None
    if n:
        rng = random.Random(key(["paired-role-bootstrap-v1", seed]))
        by_role = [comparisons[role] for role in sorted(comparisons)]
        bootstrap = sorted(sum(sum(rng.choices(values, k=len(values))) for values in by_role) / n
                           for _ in range(BOOTSTRAP_DRAWS))
        interval = [bootstrap[BOOTSTRAP_DRAWS // 40 - 1], bootstrap[BOOTSTRAP_DRAWS * 39 // 40 - 1]]
    effect = (better - worse) / n if n else None
    p = exact_p(better, worse) if n else None
    return {"status": "complete" if n == len(declared) else "incomplete",
            "issued_pairs": len(declared), "matched_pairs": n, "ppo_only_wins": better, "bc_only_wins": worse,
            "paired_difference": effect, "paired_stratified_bootstrap_95": interval,
            "primary_exact_two_sided_p": p, "all_issued_difference_bounds": [value / len(declared) for value in bounds],
            "passes_simulator_gain_gate": n == len(declared) and effect > 0 and p < .05,
            "arms": {arm: dict(arms[arm]) for arm in ARMS},
            "by_focal_role": {role: {**{arm: dict(rows[arm]) for arm in ARMS},
                "matched_pairs": len(comparisons[role]), "win_difference_cases": sum(comparisons[role])}
                for role, rows in role_stats.items()},
            "requests": {arm: dict(requests[arm]) for arm in ARMS},
            "game_seconds": {arm: {"observations": len(clocks[arm]), "max": max(clocks[arm], default=None),
                                   "median": median(clocks[arm]) if clocks[arm] else None}
                             for arm in ARMS}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bc", type=Path, required=True)
    parser.add_argument("--ppo", type=Path, required=True)
    parser.add_argument("--driver-config", type=Path, required=True, help="Exact training driver JSON")
    parser.add_argument("--training-events", type=Path, help="Training events.jsonl, defaults beside the BC checkpoint")
    parser.add_argument("--out", type=Path, required=True, help="Unused output directory")
    parser.add_argument("--seed", type=int, required=True, help="Fresh evaluation RNG seed")
    parser.add_argument("--pairs", type=int, default=210)
    parser.add_argument("--parallel-pairs", type=int, default=4)
    parser.add_argument("--bc-peers", type=int, choices=range(7), default=0)
    parser.add_argument("--rules", choices=tuple(PROFILES), default="source")
    parser.add_argument("--reward", choices=("source", "paper"), default="paper")
    parser.add_argument("--max-rounds", type=int, default=100)
    parser.add_argument("--discussion-passes", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--mode", choices=("sample", "greedy"), default="sample")
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        parser.error("Run SLA evaluation inside a UCLA Slurm allocation")
    if args.pairs < 1 or args.parallel_pairs < 1 or args.max_rounds < 3 or not 0 <= args.seed < 2**32:
        parser.error("Expected positive pairs and concurrency, a valid round limit, and a 32-bit seed")
    import torch
    from werewolf_agent.sla_mappo import load_checkpoint

    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    device = torch.device(args.device)
    config_hash = sha(args.driver_config)
    config = json.loads(args.driver_config.read_text())
    if sha(args.driver_config) != config_hash:
        raise ValueError("Driver configuration changed while reading it")
    models, metadata, checkpoint_hashes = {}, {}, {}
    for arm in ARMS:
        path = getattr(args, arm)
        checkpoint_hashes[arm] = sha(path)
        models[arm], checkpoint = load_checkpoint(path, device)
        metadata[arm] = checkpoint["metadata"]
        if sha(path) != checkpoint_hashes[arm]:
            raise ValueError("Frozen checkpoint changed while loading")
        del checkpoint
    settings = metadata["bc"]["settings"]
    if (metadata["bc"]["iteration"] != 0 or metadata["ppo"]["iteration"] < 1
            or settings.get("warm_start", {}).get("skip_bc") or metadata["ppo"]["settings"] != settings
            or models["bc"].config != models["ppo"].config
            or checkpoint_hashes["bc"] == checkpoint_hashes["ppo"]
            or config_hash != settings["driver_config_sha256"]
            or args.seed == settings["seed"]):
        raise ValueError("Expected one BC snapshot and a later PPO snapshot from the same frozen training setup")
    pinned_backend = {name: config[name] for name in BACKEND_FIELDS}
    if any(not value or value != settings["provenance"].get(name) for name, value in pinned_backend.items()):
        raise ValueError("Chat and embedding identities differ from training")
    events_path = args.training_events or args.bc.parent / "events.jsonl"
    events = events_path.read_bytes()
    ledger = training_lineage([json.loads(line) for line in events.splitlines()], metadata, checkpoint_hashes)
    args.out.mkdir(parents=True, exist_ok=False, mode=0o700)
    with (args.out / "training-events.jsonl").open("xb") as stream:
        stream.write(events)
        stream.flush()
        os.fsync(stream.fileno())
    (args.out / "training-events.jsonl").chmod(0o600)
    declared = scenarios(args.pairs, args.seed, args.rules, args.bc_peers)
    write_new(args.out / "scenarios.json", declared)
    package = Path(__file__).resolve().parents[1] / "werewolf_agent"
    files = ("sla_environment.py", "sla_language.py", "sla_policy.py", "sla_mappo.py",
             "vendor/event_ppo.py", "vendor/sla_environment_original.py")
    source_hashes = {name: sha(package / name) for name in files}
    source_hashes["evaluate_sla.py"] = sha(Path(__file__))
    if any(name in settings.get("source_sha256", {}) and settings["source_sha256"][name] != source_hashes[name]
           for name in files):
        raise ValueError("Evaluation source changed from the frozen training snapshot")
    planned = {"protocol": "sla-bc-ppo-paired-simulator-v1", "seed": args.seed, "pairs": args.pairs,
               "slurm_job": os.environ["SLURM_JOB_ID"], "selection": args.mode, "temperature": 1.,
               "policy_key": "sla-eval-policy-draw-v1 (same seed, scenario, engine tick and seat across arms)",
               "rules": args.rules, "reward_mode": args.reward, "max_rounds": args.max_rounds,
               "discussion_passes": args.discussion_passes, "parallel_pairs": args.parallel_pairs,
               "training_rules": settings["provenance"].get("rules"), "backend": pinned_backend,
               "checkpoint_sha256": checkpoint_hashes, "driver_config_sha256": config_hash,
               "training_events_sha256": hashlib.sha256(events).hexdigest(), "training_lineage": ledger,
               "source_sha256": source_hashes, "scenario_sha256": sha(args.out / "scenarios.json"),
               "checkpoint_iteration": {arm: metadata[arm]["iteration"] for arm in ARMS},
               "device": str(device), "bc_peers_per_arm_game": args.bc_peers,
               "primary_test": "two-sided exact paired discordances, positive effect and p<0.05",
               "bootstrap": {"seed": key(["paired-role-bootstrap-v1", args.seed]), "draws": BOOTSTRAP_DRAWS},
               "frontend_cache": "disabled; only scoped in-memory evidence is retained during play",
               "call_accounting": "Prepared-slate call status/token counts and request errors are logged. Successful style calls expose only their decision.",
               "missing": "No replacements. Report all-issued bounds and withhold a gain claim on incomplete runs."}
    write_new(args.out / "protocol.json", planned)
    outcomes_path, decisions_path = args.out / "outcomes.jsonl", args.out / "focal-decisions.jsonl"
    run_error = None
    with outcomes_path.open("x", encoding="utf-8") as journal, decisions_path.open("x", encoding="utf-8") as decisions:
        try:
            asyncio.run(run_games(args, config, declared, models, checkpoint_hashes, device, journal, decisions))
        except Exception as exc:
            run_error = exc
    outcomes = read_outcomes(outcomes_path, declared)
    summary = summarize(declared, outcomes, args.seed)
    summary["protocol_sha256"] = sha(args.out / "protocol.json")
    summary["outcomes_sha256"] = sha(outcomes_path)
    summary["focal_decisions_sha256"] = sha(decisions_path)
    if run_error is not None:
        summary["run_error_type"] = type(run_error).__name__
        summary["passes_simulator_gain_gate"] = False
    write_new(args.out / "summary.json", summary)
    print(canonical(summary), flush=True)
    if run_error is not None:
        raise RuntimeError("Evaluation failed. See persisted outcome accounting.") from None


if __name__ == "__main__":
    main()
