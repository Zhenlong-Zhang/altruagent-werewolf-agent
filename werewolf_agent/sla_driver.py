"""Parallel local Werewolf trajectories for BC and population MAPPO.

There are four immutable-current-policy learner seats per game. Three frozen
peers independently draw a role-appropriate language style or past checkpoint.
Raw audit information and other-seat private facts never enter ``prepare``.
"""
import asyncio
from collections import Counter
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import random
from time import perf_counter
import uuid

from .sla_environment import SLAEnvironment
from .sla_language import LanguageError, LanguageFrontend, VERSION as LANGUAGE_VERSION
from .sla_mappo import Demonstration, JointRollout, SeatTrace, Transition, load_checkpoint
from .sla_policy import act_many


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass
class Game:
    game_id: str
    env: object
    observations: list
    learners: tuple
    peers: dict
    labels: dict
    pending: dict = field(default_factory=dict)
    traces: dict = field(default_factory=dict)
    demonstrations: list = field(default_factory=list)
    phase_roles: Counter = field(default_factory=Counter)
    teacher_matches: int = 0
    raw_steps: int = 0
    outer_steps: int = 0
    decisions: int = 0


class CollectionIncomplete(RuntimeError):
    """At least one prescribed game reached no verified terminal state."""


class PopulationDriver:
    def __init__(self, config):
        self.config = config
        self.parallel_games = int(config.get("parallel_games", 8))
        self.gamma = float(config.get("gamma", .95))
        if self.parallel_games < 1 or self.gamma != .95:
            raise ValueError("Invalid trajectory configuration")
        self.audit_dir = Path(config["audit_dir"])
        self.audit_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.demonstration_metrics = Counter()
        self.peer_digests = {}
        self.provenance = {"version": "sla-parallel-population-v1", "language": LANGUAGE_VERSION,
            **{key: config.get(key) for key in ("model", "model_revision", "embedding_model",
                "embedding_revision", "rules", "reward_mode", "gamma", "max_rounds", "parallel_games")},
            "learner_seats": 4, "frozen_seats": 3, "counted_steps": "learner-bearing-engine-events",
            "discount_intervals": "all-raw-engine-events", "terminal_reward": "team-even-after-death"}

    def _frontend(self, seed):
        def endpoint(name):
            value = self.config[name]
            if value.startswith("env:"):
                return os.environ[value[4:]]
            return value
        return LanguageFrontend(endpoint("endpoint"), self.config["model"], self.config["embedding_model"],
            self.config["cache_dir"], embedding_endpoint=endpoint("embedding_endpoint"),
            max_concurrency=int(self.config.get("max_concurrency", 24)), seed=seed,
            timeout=float(self.config.get("request_timeout", 180)),
            model_revision=self.config["model_revision"], embedding_revision=self.config["embedding_revision"],
            chat_options=self.config.get("chat_options"), embedding_width=1536)

    def _game(self, split, seed, index, population):
        game_id = digest(["sla-local-r11", split, seed, index, self.provenance])
        rng = random.Random(int(game_id[:16], 16))
        env = SLAEnvironment(seed=int(game_id[16:24], 16), rules=self.config.get("rules", "source"),
            reward_mode=self.config.get("reward_mode", "paper"),
            max_rounds=int(self.config.get("max_rounds", 100)))
        observations = env.reset()
        learners = tuple(sorted(rng.sample(range(7), 4)))
        peers, labels = {}, {}
        for seat in set(range(7)) - set(learners):
            styles = ("quiet", "active", "aggressive") if env.roles[seat] == "Werewolf" else ("secretive", "proactive", "default")
            inventory = [("style", name) for name in styles] + [("checkpoint", str(path)) for path in population]
            kind, identity = rng.choice(inventory)
            peers[seat] = kind, identity
            labels[seat] = (f"checkpoint:{self.peer_digests[identity]}:{Path(identity).name}"
                            if kind == "checkpoint" else f"style:{identity}")
        return Game(game_id, env, observations, learners, peers, labels,
                    traces={seat: [] for seat in learners})

    def _finalize(self, game, seat):
        pending = game.pending.pop(seat, None)
        if pending is not None:
            elapsed = game.env.tick - pending["start"]
            if elapsed < 1:
                raise ValueError("A learner decision has no subsequent environment event")
            game.traces[seat].append(Transition(pending["state"], pending["choice"].action,
                pending["choice"].log_prob, pending["choice"].value, pending["reward"], elapsed))

    async def _games(self, split, count, seed, model, policy_id, population, device, teacher):
        import torch
        started = perf_counter()
        results = []
        attempt_id = uuid.uuid4().hex
        generator = torch.Generator(device=device).manual_seed(seed)
        checkpoint_cache = {}
        metrics = Counter()
        async with self._frontend(seed) as frontend:
            for offset in range(0, count, self.parallel_games):
                games = [self._game(split, seed, i, population) for i in range(offset, min(count, offset + self.parallel_games))]
                bc_dir = self.audit_dir / "demonstrations"
                if teacher:
                    bc_dir.mkdir(exist_ok=True, mode=0o700)
                    remaining = []
                    for game in games:
                        saved = bc_dir / (game.game_id + ".pt")
                        if not saved.exists():
                            remaining.append(game)
                            continue
                        payload = torch.load(saved, map_location="cpu", weights_only=True)
                        if payload["provenance"] != digest(self.provenance) or payload["game_id"] != game.game_id:
                            raise ValueError("BC game cache changed identity")
                        from .sla_policy import SLAInput
                        results.extend(Demonstration(game.game_id, SLAInput(**row["state"]), row["action"])
                                       for row in payload["examples"])
                        metrics["games"] += 1
                        metrics["reused_teacher_games"] += 1
                        metrics["teacher_decisions"] += len(payload["examples"])
                        metrics["teacher_native_match"] += payload["teacher_matches"]
                        metrics["environment_steps"] += payload.get("environment_steps", 0)
                        metrics["raw_events"] += payload.get("raw_events", 0)
                    games = remaining
                active = list(games)
                unresolved = set()
                while active:
                    requests = []
                    owners = []
                    for game in active:
                        if any(row is not None and seat in game.learners for seat, row in enumerate(game.observations)):
                            game.outer_steps += 1
                        for seat, observation in enumerate(game.observations):
                            if observation is None:
                                continue
                            view = dict(observation)
                            view["owner"] = {"game_id": game.game_id, "seat": seat}
                            view["inference_seed"] = int(digest([game.game_id, game.env.tick, seat])[:8], 16)
                            if seat in game.learners:
                                requests.append(frontend.prepare(view, teacher=teacher))
                                owners.append((game, seat, "learner", None))
                            else:
                                kind, identity = game.peers[seat]
                                if kind == "style":
                                    requests.append(frontend.choose(view, style=identity))
                                else:
                                    requests.append(frontend.prepare(view))
                                owners.append((game, seat, kind, identity))
                    responses = await asyncio.gather(*requests, return_exceptions=True)
                    blocked = self._record_failed_owners(owners, responses, split, seed, policy_id, attempt_id)
                    if blocked:
                        unresolved.update(blocked)
                        active = [game for game in active if game.game_id not in blocked]
                        healthy = [(owner, row) for owner, row in zip(owners, responses) if owner[0].game_id not in blocked]
                        owners = [owner for owner, _ in healthy]
                        responses = [row for _, row in healthy]
                        if callable(getattr(frontend, "discard_game", None)):
                            for game_id in blocked:
                                frontend.discard_game(game_id)
                    actions = {game.game_id: [None] * 7 for game in active}
                    live_rows = [(i, prepared) for i, (owner, prepared) in enumerate(zip(owners, responses))
                                 if owner[2] == "learner"]
                    if teacher:
                        choices = None
                    elif live_rows:
                        choices = act_many(model, [prepared.state for _, prepared in live_rows], device, generator)
                    else:
                        choices = []
                    current = iter(choices or [])
                    peer_groups = {}
                    for index, (owner, prepared) in enumerate(zip(owners, responses)):
                        if owner[2] == "checkpoint":
                            peer_groups.setdefault(owner[3], []).append((index, prepared.state))
                    peer_choices = {}
                    for identity, rows in peer_groups.items():
                        if identity not in checkpoint_cache:
                            if len(checkpoint_cache) >= 16:
                                checkpoint_cache.pop(next(iter(checkpoint_cache)))
                            checkpoint_cache[identity] = load_checkpoint(Path(identity), device)[0].eval()
                        picked = act_many(checkpoint_cache[identity], [state for _, state in rows], device, generator)
                        peer_choices.update((index, choice) for (index, _), choice in zip(rows, picked))
                    for row_index, ((game, seat, kind, identity), prepared) in enumerate(zip(owners, responses)):
                        if kind == "style":
                            selected_action = prepared["action"]
                        elif kind == "learner" and teacher:
                            if prepared.teacher_index < 0:
                                raise ValueError("BC teacher decision is missing")
                            game.demonstrations.append(Demonstration(game.game_id, prepared.state, prepared.teacher_index))
                            selected_action = prepared.candidates[prepared.teacher_index]["action"]
                            metrics["teacher_native_match"] += bool(prepared.receipt["teacher_native_match"])
                            game.teacher_matches += bool(prepared.receipt["teacher_native_match"])
                            metrics["teacher_decisions"] += 1
                        else:
                            if kind == "learner":
                                self._finalize(game, seat)
                                choice = next(current)
                                game.pending[seat] = {"state": prepared.state, "choice": choice,
                                                     "start": game.env.tick, "reward": 0.}
                            else:
                                choice = peer_choices[row_index]
                            selected_action = prepared.candidates[choice.action]["action"]
                        actions[game.game_id][seat] = selected_action
                        observation = game.observations[seat]
                        game.phase_roles[f"{observation['phase']}:{observation['role']}"] += 1
                        game.decisions += 1
                    survivors = []
                    for game in active:
                        before = game.env.tick
                        observations, rewards, terminal, info = game.env.step(actions[game.game_id])
                        game.raw_steps += 1
                        for seat, pending in game.pending.items():
                            pending["reward"] += self.gamma ** (before - pending["start"]) * rewards[seat]
                        game.observations = observations
                        if info.get("truncated"):
                            # Complete-game mode never fabricates a terminal or zero bootstrap.
                            raise ValueError("Increase the declared game horizon; source game did not finish")
                        if terminal:
                            for seat in game.learners:
                                self._finalize(game, seat)
                            report = {"event": "game_completed", "attempt_id": attempt_id, "game_id": game.game_id, "split": split,
                                "seed": seed, "policy_id": policy_id, "rules": game.env.rules,
                                "reward_mode": game.env.reward_mode, "learner_seats": game.learners,
                                "peer_labels": game.labels, "roles_for_audit_only": game.env.roles,
                                "winner": game.env.winner, "environment_steps": game.outer_steps,
                                "raw_events": game.raw_steps, "all_seat_decisions": game.decisions,
                                "phase_roles": dict(game.phase_roles)}
                            with (self.audit_dir / "games.jsonl").open("a") as stream:
                                stream.write(json.dumps(report, allow_nan=False) + "\n")
                            metrics["games"] += 1
                            metrics["fresh_games"] += 1
                            metrics["environment_steps"] += game.outer_steps
                            metrics["raw_events"] += game.raw_steps
                            metrics["fresh_environment_steps"] += game.outer_steps
                            if callable(getattr(frontend, "discard_game", None)):
                                frontend.discard_game(game.game_id)
                            if teacher:
                                examples = [{"state": {"player": row.state.player, "observation": row.state.observation,
                                    "candidates": row.state.candidates, "legal": row.state.legal}, "action": row.action}
                                    for row in game.demonstrations]
                                path = bc_dir / (game.game_id + ".pt")
                                pending = path.with_suffix(".next")
                                torch.save({"game_id": game.game_id, "provenance": digest(self.provenance),
                                    "teacher_matches": game.teacher_matches, "examples": examples,
                                    "environment_steps": game.outer_steps, "raw_events": game.raw_steps}, pending)
                                pending.replace(path)
                                results.extend(game.demonstrations)
                            else:
                                results.append(JointRollout(game.game_id, policy_id, game.learners,
                                    {seat: SeatTrace(tuple(rows)) for seat, rows in game.traces.items()},
                                    game.outer_steps, game.labels, raw_env_steps=game.raw_steps))
                        else:
                            survivors.append(game)
                    active = survivors
                if unresolved:
                    raise CollectionIncomplete(
                        f"{split} cohort {attempt_id}: {len(unresolved)} prescribed games unresolved; "
                        f"{metrics['games']} of {count} verified terminal; no partial cohort returned")
        metrics["seconds"] = perf_counter() - started
        print(json.dumps({"event": "driver_complete", "split": split, "metrics": dict(metrics)}, allow_nan=False), flush=True)
        if teacher:
            self.demonstration_metrics.update(metrics)
        return results

    def _record_failed_owners(self, owners, responses, split, seed, policy_id, attempt_id):
        blocked = set()
        for (game, seat, kind, _), response in zip(owners, responses):
            if isinstance(response, BaseException) and not isinstance(response, LanguageError):
                raise response
            if isinstance(response, LanguageError):
                blocked.add(game.game_id)
                observation = game.observations[seat]
                failure = {"event": "collection_failure", "split": split, "seed": seed, "policy_id": policy_id,
                           "attempt_id": attempt_id, "game_id": game.game_id, "seat": seat, "owner_kind": kind,
                           "phase": observation.get("phase"), "tick": game.env.tick,
                           "error_type": type(response).__name__, "frontend_receipt": response.receipt}
                with (self.audit_dir / "failures.jsonl").open("a") as stream:
                    stream.write(json.dumps(failure, allow_nan=False) + "\n")
        return blocked

    def demonstrations(self, split, games, seed):
        return asyncio.run(self._games(f"bc-{split}", games, seed, None, "deduction-teacher", (), "cpu", True))

    def collect(self, model, games, seed, policy_id, population, device):
        self.peer_digests = {}
        for path in population:
            with Path(path).open("rb") as stream:
                self.peer_digests[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
        return asyncio.run(self._games("rollout", games, seed, model, policy_id, population, device, False))


def factory(args):
    config = json.loads(Path(args.driver_config).read_text())
    return PopulationDriver(config)
