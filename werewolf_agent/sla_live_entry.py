"""Opt-in SLA entry point for the official synchronous Werewolf seat SDK."""

import asyncio
import hashlib
import json
import math
import os
from pathlib import Path
import time
from urllib.parse import urlsplit
from uuid import uuid4

from altruagent import SendMessage, TERMINATE_MESSAGING
from altruagent.errors import AltruAgentError
from altruagent.official import SeatLeaseLost

from .sla_platform_observation import native_actions, platform_observation, visible_messages
from .strategy_state import fingerprint, legal_record


VERSION = "sla-altruagent-entry-v1"
BACKEND_FIELDS = ("model", "model_revision", "embedding_model", "embedding_revision")


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def local_endpoint(value):
    if value.startswith("env:"):
        value = os.environ[value[4:]]
    parsed = urlsplit(value)
    if (parsed.scheme not in {"http", "https"} or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}
            or parsed.username or parsed.password or parsed.query or parsed.fragment
            or parsed.path.rstrip("/") not in {"", "/v1"}):
        raise ValueError("SLA inference endpoints must be pinned loopback services")
    return value


def training_frontend_options(config, training):
    """Recover actual generation options from the digest-pinned rollout driver."""
    path = config.get("training_driver_config")
    expected = training.get("driver_config_sha256")
    if not path and expected:
        raise ValueError("SLA live use requires the digest-pinned training driver configuration")
    driver = {}
    if path:
        raw = Path(path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("SLA live training driver configuration digest mismatch")
        driver = json.loads(raw)
    # The frozen PopulationDriver passes chat_options but never asks the
    # backend to truncate embeddings. The frontend selects the first 1,536.
    options = {"chat_options": driver.get("chat_options"), "embedding_dimensions": None}
    if any(key in config and config[key] != value for key, value in options.items()):
        raise ValueError("SLA live generation settings differ from the audited training driver")
    runtime = {key: driver[key] for key in ("backend_revision", "precision") if key in driver}
    return options, runtime


def audit_terminal(state, context):
    final = state.final_result
    official = isinstance(final, dict) and bool(final)
    score = final.get("your_return") if official else None
    origin = "final_result.your_return" if score is not None else None
    if score is None and isinstance(state.returns, dict) and context.agent_id in state.returns:
        score = state.returns[context.agent_id]
        origin = "state.returns[context.agent_id]"
    score = score if type(score) in (int, float) and math.isfinite(score) else None
    consistent = state.session_id == context.session_id and (
        not official or final.get("session_id", state.session_id) == state.session_id)
    return {"score": score, "score_source": origin, "official_result_present": official,
            "session_consistent": consistent, "termination_reason": state.termination_reason,
            "verified": bool(official and state.is_terminal and consistent and score in {-1, 1}
                             and state.termination_reason == "completed")}


class SLALiveSeat:
    def __init__(self, table, owner):
        self.table, self.owner = table, owner
        self.instance = uuid4().hex
        self.journal = table.journal_dir / f"{owner['session_hash']}_seat{owner['seat']}.jsonl"
        self.runner = asyncio.Runner()
        self.frontend = None
        self.messages = {}
        self.window_days = {}
        self.transcript_reader = None
        self.transcript_cursor = -1
        self.prepared_message_days = {}
        self.action_records = []
        self.serial = 0
        self.day = None
        self.speech_attempts = 0
        self.pending = None
        self.record("seat_started", **table.receipt)

    def record(self, event, **details):
        row = {"event": event, "owner": self.owner, "process_instance": self.instance, **details}
        descriptor = os.open(self.journal, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        with os.fdopen(descriptor, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def check_owner(self, context):
        if self.table.owner(context) != self.owner:
            raise ValueError("SLA seat callback changes ownership")

    def refresh_transcript(self, state, day):
        """Fill holes from the existing assigned-seat reader, never a second login."""
        move = getattr(state, "move_count", None)
        if type(day) is not int or day < 1:
            return False
        if state.phase == "messaging" and type(move) is int:
            self.window_days[move] = day
        if self.transcript_reader is None:
            self.record("transcript_refresh", decision_id=self.serial, coverage="delta_only")
            return False
        try:
            result = self.transcript_reader(since=self.transcript_cursor)
            if (not isinstance(result, dict) or not isinstance(result.get("messages"), list)
                    or result.get("session_id", state.session_id) != state.session_id
                    or any(not isinstance(row, dict) for row in result["messages"])):
                raise ValueError("Malformed or foreign assigned-seat transcript")
            rows = result["messages"]
            visible_messages(self.owner["seat"], self.messages, rows, day, self.window_days)
            # Keep an independent full-read cursor. A newer SDK delta may
            # have arrived despite skipping a distinct, lower visible sequence.
            sequences = [row.get("seq", row.get("index")) for row in rows]
            self.transcript_cursor = max([self.transcript_cursor, *sequences])
        except SeatLeaseLost:
            raise
        except (ValueError, TypeError, KeyError, OSError, RuntimeError, AltruAgentError) as exc:
            self.record("transcript_refresh", decision_id=self.serial, coverage="delta_fallback",
                        error_type=type(exc).__name__)
            return False
        self.record("transcript_refresh", decision_id=self.serial, coverage="authorized_refresh",
                    cursor=self.transcript_cursor, received=len(rows))
        return True

    def reconcile_cited_history(self):
        changed = sum(self.messages[sequence]["day"] != previous_day
                      for sequence, previous_day in self.prepared_message_days.items())
        if changed and self.frontend is not None:
            # The frozen frontend includes round in its claim fingerprint.
            # Rebuild rather than carrying the old and corrected claim twice.
            self.frontend.discard_game(self.owner["session_hash"])
            self.prepared_message_days.clear()
            self.record("evidence_memory_reset", decision_id=self.serial,
                        reason="transcript_round_corrected", corrected_claims=changed)

    async def prepare(self, view, seconds):
        import httpx
        from .sla_language import LanguageFrontend

        config = self.table.config
        async with asyncio.timeout(seconds):
            if self.frontend is None:
                frontend = LanguageFrontend(
                    self.table.chat_endpoint, config["model"], config["embedding_model"], config.get("cache_dir"),
                    embedding_endpoint=self.table.embedding_endpoint, max_concurrency=1,
                    seed=config.get("seed", 71623), timeout=seconds,
                    model_revision=config["model_revision"], embedding_revision=config["embedding_revision"],
                    **self.table.frontend_options)
                # Use the identical frontend and memory logic. Its network
                # client cannot consult proxy environment variables.
                await frontend.client.aclose()
                frontend.client = httpx.AsyncClient(timeout=seconds, trust_env=False, limits=httpx.Limits(
                    max_connections=1, max_keepalive_connections=1))
                self.frontend = frontend
            return await self.frontend.prepare(view)

    def initialize_request(self, state, task, day, phase):
        if self.pending is not None:
            self.record("request_receipt_missing", decision_id=self.pending["decision_id"],
                        task=self.pending["task"])
        self.serial += 1
        self.pending = {"decision_id": self.serial, "task": task, "day": day, "phase": phase}
        self.record("decision_started", **self.pending, state_version=state.state_version,
                    latest_message_sequence=max(self.messages, default=-1))

    def select(self, view, state, seconds):
        import torch
        from .sla_policy import act

        seed_key = fingerprint([VERSION, self.table.seed, self.table.receipt["checkpoint_sha256"],
                                self.owner, self.serial, state.state_version])
        view["inference_seed"] = int(seed_key[:8], 16)
        prepared = self.runner.run(self.prepare(view, seconds))
        self.prepared_message_days = {sequence: row["day"] for sequence, row in self.messages.items()
                                      if row["type"] == "chat"}
        generator = torch.Generator(device=self.table.device).manual_seed(int(seed_key[:16], 16))
        pick = act(self.table.model, prepared.state, self.table.device, generator,
                   greedy=self.table.mode == "greedy-validation")
        return prepared, pick, seed_key

    def choose_action(self, state, context):
        self.check_owner(context)
        if state.session_id != context.session_id:
            raise ValueError("SDK request refers to another game")
        game = state.raw.get("game_state") or {}
        day, phase = game.get("day"), game.get("phase")
        self.initialize_request(state, "action", day, phase)
        started = time.monotonic()
        transcript = self.refresh_transcript(state, day)
        try:
            view, legal = platform_observation(state, context, self.owner, self.messages, self.action_records,
                                               self.table.chat_cap - self.speech_attempts, self.window_days)
            self.reconcile_cited_history()
            remaining = self.table.seconds - (time.monotonic() - started)
            if remaining <= 0.:
                raise TimeoutError("Transcript refresh used the action decision budget")
            prepared, chosen, seed_key = self.select(view, state, remaining)
            target = prepared.candidates[chosen.action]["action"]
            if type(target) is not int or target not in legal:
                raise ValueError("SLA policy selected an unavailable engine action")
        except (ValueError, KeyError, TypeError, RuntimeError, TimeoutError, OSError) as exc:
            self.record("policy_fallback", decision_id=self.serial, task="action", elapsed_seconds=time.monotonic()-started,
                        error_type=type(exc).__name__, language_receipt=getattr(exc, "receipt", None))
            legal = native_actions(state, phase, [legal_record(action, phase) for action in state.legal_actions])
            if not legal:
                raise ValueError("No legal engine fallback for SLA action")
            target = 7 if 7 in legal else min(legal)
            self.record("request_returned", decision_id=self.serial, task="action", target=target, fallback=True,
                        transcript_verified=transcript)
        else:
            self.learned_action(prepared, chosen, seed_key, started, "action", target, transcript)
        self.pending["target"] = target
        return legal[target]

    def learned_action(self, prepared, chosen, seed_key, started, task, action, transcript):
        self.record("request_returned", decision_id=self.serial, task=task, fallback=False,
                    seed_key=seed_key, selected_index=chosen.action, selected_log_probability=chosen.log_prob,
                    candidate_count=len(prepared.candidates), slate_sha256=fingerprint(prepared.candidates),
                    observation_sha256=hashlib.sha256(prepared.observation_text.encode()).hexdigest(),
                    action_sha256=fingerprint(action), target=action if task == "action" else None,
                    transcript_verified=transcript,
                    elapsed_seconds=time.monotonic()-started, language_receipt=prepared.receipt)

    def choose_message(self, state, context):
        self.check_owner(context)
        if state.session_id != context.session_id:
            raise ValueError("SDK request refers to another game")
        game = state.raw.get("game_state") or {}
        day = game.get("day")
        if day != self.day:
            self.day, self.speech_attempts = day, 0
        self.initialize_request(state, "speech", day, "discussion")
        reason = None
        if self.speech_attempts >= self.table.chat_cap or self.owner["seat"] in state.terminated_messaging:
            reason = "discussion_cap_or_previously_terminated"
        engine_seconds = state.raw.get("messaging_seconds_left")
        seconds = self.table.seconds
        if type(engine_seconds) in (int, float) and math.isfinite(engine_seconds):
            seconds = min(seconds, engine_seconds - 2.)
        if seconds <= 0.:
            reason = "discussion_deadline"
        if reason is not None:
            if type(day) is int and day >= 1:
                try:
                    visible_messages(self.owner["seat"], self.messages, state.new_messages, day, self.window_days)
                except ValueError as exc:
                    self.record("transcript_error", decision_id=self.serial, error_type=type(exc).__name__)
            self.record("request_returned", decision_id=self.serial, task="speech", terminate_reason=reason)
            return TERMINATE_MESSAGING
        started = time.monotonic()
        transcript = self.refresh_transcript(state, day)
        try:
            view, _ = platform_observation(state, context, self.owner, self.messages, self.action_records,
                                           self.table.chat_cap - self.speech_attempts, self.window_days)
            self.reconcile_cited_history()
            remaining = seconds - (time.monotonic() - started)
            if remaining <= 0.:
                raise TimeoutError("Transcript refresh used the discussion decision budget")
            prepared, chosen, seed_key = self.select(view, state, remaining)
            action = prepared.candidates[chosen.action]["action"]
            text, recipients = (action, []) if isinstance(action, str) else (action["text"], action["recipients"])
            if (not isinstance(text, str) or not 1 <= len(text.split()) <= 50 or text.strip() == "__PASS__"
                    or not isinstance(recipients, list) or len(recipients) > 1
                    or any(type(seat) is not int or seat not in view["private_recipients"] for seat in recipients)):
                raise ValueError("SLA policy produced invalid speech or audience")
        except (ValueError, KeyError, TypeError, RuntimeError, TimeoutError, OSError) as exc:
            self.record("policy_fallback", decision_id=self.serial, task="speech", terminate_reason="failed_decision",
                        elapsed_seconds=time.monotonic()-started, error_type=type(exc).__name__,
                        language_receipt=getattr(exc, "receipt", None))
            self.record("request_returned", decision_id=self.serial, task="speech", fallback=True,
                        terminate_reason="failed_decision", transcript_verified=transcript)
            return TERMINATE_MESSAGING
        self.speech_attempts += 1
        self.learned_action(prepared, chosen, seed_key, started, "speech", action, transcript)
        return SendMessage(text, recipients=recipients)

    def result(self, result, context, task):
        self.check_owner(context)
        pending = self.pending
        if pending is None or pending["task"] != task:
            self.record("unpaired_request_result", task=task)
            return
        self.pending = None
        accepted = result.get("accepted")
        error = result.get("error")
        self.record("request_result", decision_id=pending["decision_id"], task=task,
                    accepted=accepted if type(accepted) is bool else None,
                    error=error if isinstance(error, str) and error.isascii() and
                    error.replace("_", "").isalnum() and len(error) < 80 else None)
        if task == "action" and error is None and (accepted is True or isinstance(result.get("state"), dict)):
            self.action_records.append({key: pending[key] for key in ("day", "phase", "target")})
        if task == "speech" and type(pending["day"]) is int and pending["day"] >= 1:
            rows = list(result.get("new_messages") or [])
            if isinstance(result.get("message"), dict):
                rows.append(result["message"])
            try:
                visible_messages(self.owner["seat"], self.messages, rows, pending["day"], self.window_days)
            except ValueError as exc:
                self.record("transcript_error", decision_id=pending["decision_id"], error_type=type(exc).__name__)

    def terminal(self, state, context):
        self.check_owner(context)
        if self.pending is not None:
            self.record("request_receipt_missing", decision_id=self.pending["decision_id"], task=self.pending["task"])
        self.record("terminal", **audit_terminal(state, context))

    def close(self):
        try:
            if self.frontend is not None:
                self.runner.run(self.frontend.aclose())
        finally:
            self.runner.close()


class SLALiveTable:
    def __init__(self, config_path):
        import torch
        from .sla_mappo import load_checkpoint

        config_path = Path(config_path)
        self.config = config = json.loads(config_path.read_text())
        self.profile = config.get("profile", "target")
        self.mode = config.get("mode", "sample")
        self.seed = config.get("seed", 71623)
        self.chat_cap = config.get("chat_cap", 1)
        self.seconds = config.get("request_budget_seconds", 30.)
        if (self.profile not in {"target", "source-testing"} or self.mode not in {"sample", "greedy-validation"}
                or type(self.seed) is not int or not 0 <= self.seed < 2**32
                or type(self.chat_cap) is not int or self.chat_cap not in range(1, 6)
                or type(self.seconds) not in (int, float) or not 0 < self.seconds <= 105):
            raise ValueError("Invalid SLA live mode, key or decision budget")
        checkpoint = Path(config["checkpoint"])
        checkpoint_digest = sha256(checkpoint)
        if checkpoint_digest != config["checkpoint_sha256"]:
            raise ValueError("SLA live artifact digest mismatch")
        self.device = torch.device(config.get("device", "cpu"))
        torch.set_num_threads(int(config.get("cpu_threads", 4)))
        self.model, payload = load_checkpoint(checkpoint, self.device)
        if sha256(checkpoint) != checkpoint_digest:
            raise ValueError("SLA checkpoint changed while loading")
        training = payload["metadata"]["settings"]
        provenance = training["provenance"]
        expected_rules = "altruagent" if self.profile == "target" else "source"
        if provenance.get("rules") != expected_rules:
            raise ValueError("Checkpoint rules do not match the deployment profile")
        if any(not isinstance(config[key], str) or not config[key] or config[key] != provenance.get(key)
               for key in BACKEND_FIELDS):
            raise ValueError("SLA chat or embedding identity differs from training")
        if self.model.config.player_width != 246 or self.model.config.embedding_width != 1536:
            raise ValueError("SLA live checkpoint must accept the paper input dimensions")
        self.frontend_options, backend_runtime = training_frontend_options(config, training)
        self.chat_endpoint = local_endpoint(config["endpoint"])
        self.embedding_endpoint = local_endpoint(config["embedding_endpoint"])
        self.journal_dir = Path(config["journal_dir"])
        self.journal_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self.journal_dir.stat().st_mode & 0o077:
            raise ValueError("SLA live journal directory must be private")
        package = Path(__file__).parent
        filenames = ("sla_live_entry.py", "sla_platform_observation.py", "sla_language.py", "sla_policy.py",
                     "sla_mappo.py", "strategy_state.py")
        hashes = {name: sha256(package / name) for name in filenames}
        for name in ("sla_language.py", "sla_policy.py", "sla_mappo.py"):
            digest = training.get("source_sha256", {}).get(name)
            if digest is not None and digest != hashes[name]:
                raise ValueError(f"SLA live source drift in {name}")
        self.receipt = {"release": VERSION, "checkpoint_sha256": checkpoint_digest,
                        "runtime_config_sha256": sha256(config_path), "profile": self.profile, "mode": self.mode,
                        "training_rules": expected_rules, "source_sha256": hashes,
                        "training_driver_config_sha256": training.get("driver_config_sha256"),
                        "backend_runtime": backend_runtime,
                        "backend": {key: config[key] for key in BACKEND_FIELDS}}
        self.tables = {}

    def owner(self, context):
        if context.game_type != "werewolf" or type(context.seat_position) is not int or context.seat_position not in range(7):
            raise ValueError("SLA is restricted to an assigned Werewolf seat")
        if (self.profile == "source-testing" or self.mode == "greedy-validation") and context.tournament_id is not None:
            raise ValueError("Source-rules and greedy SLA profiles are Testing-only")
        if not isinstance(context.session_id, str) or not context.session_id:
            raise ValueError("SLA seat is missing its assigned game ID")
        return {"session_hash": hashlib.sha256(context.session_id.encode()).hexdigest()[:16],
                "seat": context.seat_position}

    def seat(self, context):
        owner = self.owner(context)
        key = (owner["session_hash"], owner["seat"])
        if key not in self.tables:
            self.tables[key] = SLALiveSeat(self, owner)
        return self.tables[key]

    def choose_action(self, state, context):
        seat = self.seat(context)
        if context.tournament_id is not None and seat.transcript_reader is None:
            raise ValueError("Tournament SLA requires the seat-owned transcript runner")
        return seat.choose_action(state, context)

    def choose_message(self, state, context):
        seat = self.seat(context)
        if context.tournament_id is not None and seat.transcript_reader is None:
            raise ValueError("Tournament SLA requires the seat-owned transcript runner")
        return seat.choose_message(state, context)

    def on_action_result(self, result, context):
        self.seat(context).result(result, context, "action")

    def on_message_result(self, result, context):
        self.seat(context).result(result, context, "speech")

    def on_game_result(self, state, context):
        seat = self.seat(context)
        try:
            seat.terminal(state, context)
        finally:
            self.tables.pop((seat.owner["session_hash"], seat.owner["seat"]))
            seat.close()


def run_game_with_transcript(game, context, contestant, *, runner=None, **options):
    """Optional SDK `run_game_fn=` entry using the worker's existing seat lease."""
    if runner is None:
        from altruagent.runner import run_game

        runner = run_game
    if getattr(game, "session_id", context.session_id) != context.session_id:
        raise ValueError("SLA transcript reader belongs to another game")
    seat = contestant.seat(context)
    if seat.transcript_reader is not None:
        raise ValueError("An SLA seat cannot bind two game readers")
    seat.transcript_reader = game.get_messages
    try:
        return runner(game, context, contestant, **options)
    finally:
        seat.transcript_reader = None


def create_agent():
    return SLALiveTable(os.environ["WEREWOLF_SLA_LIVE_CONFIG"])
