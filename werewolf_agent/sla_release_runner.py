"""Launch the frozen SLA through official SDK worker and runner hooks."""

import argparse
from functools import partial
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import re
import sys


AGENT_SPEC = "werewolf_agent.sla_live_entry:create_agent"
CONFIG_ENV = "WEREWOLF_SLA_LIVE_CONFIG"


def verify_launch_config(path, tournament=False):
    path = Path(path).resolve(strict=True)
    raw = path.read_bytes()
    config = json.loads(raw)
    if not isinstance(config, dict):
        raise ValueError("SLA launch configuration must be a JSON object")
    profile, mode = config.get("profile", "target"), config.get("mode", "sample")
    cap, seconds = config.get("chat_cap", 1), config.get("request_budget_seconds", 30.)
    if (profile not in {"target", "source-testing"} or mode not in {"sample", "greedy-validation"}
            or type(cap) is not int or not 1 <= cap <= 5 or type(seconds) not in (int, float)
            or not math.isfinite(seconds) or not 0 < seconds <= 105):
        raise ValueError("Invalid SLA deployment profile, chat cap or decision budget")
    if tournament and (profile, mode) != ("target", "sample"):
        raise ValueError("Tournament deployment requires the target rules and sampled policy")
    required = ("checkpoint", "checkpoint_sha256", "training_driver_config", "journal_dir", "endpoint",
                "embedding_endpoint", "model", "model_revision", "embedding_model", "embedding_revision")
    if any(not isinstance(config.get(key), str) or not config[key] for key in required):
        raise ValueError("SLA launch configuration is missing an artifact or backend identity")
    if not re.fullmatch(r"[a-f0-9]{64}", config["checkpoint_sha256"]):
        raise ValueError("SLA launch requires a lowercase SHA-256 checkpoint digest")
    # The authenticated contestant worker independently validates the actual
    # checkpoint. The supervisor only validates the immutable configuration.
    receipt = {"config_sha256": hashlib.sha256(raw).hexdigest(), "profile": profile,
               "mode": mode, "chat_cap": cap, "request_budget_seconds": seconds}
    return path, receipt


def run_checked_game(config_digest, game, context, contestant):
    from .sla_live_entry import run_game_with_transcript

    if contestant.receipt.get("runtime_config_sha256") != config_digest:
        raise ValueError("SLA release configuration changed before the SDK game loop")
    return run_game_with_transcript(game, context, contestant)


def run_sla_worker(worker_input, config_path, config_digest):
    from altruagent.worker import TournamentWorkerInput, run_tournament_worker

    if (not isinstance(worker_input, TournamentWorkerInput) or worker_input.agent_spec != AGENT_SPEC
            or worker_input.game_type != "werewolf"):
        raise ValueError("SLA worker received an incompatible assignment")
    path, receipt = verify_launch_config(config_path, tournament=worker_input.tournament_id is not None)
    if receipt["config_sha256"] != config_digest:
        raise ValueError("SLA release configuration changed before worker startup")
    previous = os.environ.get(CONFIG_ENV)
    os.environ[CONFIG_ENV] = str(path)
    try:
        return run_tournament_worker(worker_input, run_game_fn=partial(run_checked_game, config_digest))
    finally:
        if previous is None:
            os.environ.pop(CONFIG_ENV, None)
        else:
            os.environ[CONFIG_ENV] = previous


def sla_process_entry(worker_input, config_path, config_digest):
    """Importable child-process entry point for the SDK supervisor."""
    raise SystemExit(run_sla_worker(worker_input, config_path, config_digest))


def make_sla_process(config_path, config_digest, *, target, args, daemon, process_type=None):
    from altruagent.worker import TournamentWorkerInput

    if not callable(target) or len(args) != 1 or not isinstance(args[0], TournamentWorkerInput):
        raise ValueError("Unknown SDK supervised worker signature")
    if process_type is None:
        process_type = multiprocessing.get_context("spawn").Process
    # The SDK exposes process_factory as its worker-boundary hook, but its
    # default target does not forward run_game_fn to the public seat worker.
    return process_type(target=sla_process_entry, args=(args[0], config_path, config_digest), daemon=daemon)


class WerewolfAssignments:
    """Use the SDK supervisor while omitting different game types."""

    def __init__(self, official):
        self.official = official

    def assignments(self):
        return [item for item in self.official.assignments() if item.game_type == "werewolf"]

    def session_token(self):
        return self.official.session_token()


def run_testing_seat(official, seat_id, config_path, config_digest):
    from altruagent.official import new_execution_id
    from altruagent.supervisor import TESTING, assignment_kind
    from altruagent.worker import TournamentWorkerInput

    matched = [item for item in official.assignments() if item.seat_id == seat_id
               and item.game_type == "werewolf" and assignment_kind(item) == TESTING
               and item.tournament_id is None]
    if len(matched) != 1:
        raise ValueError("The requested seat is not a unique assigned Werewolf Testing seat")
    item = matched[0]
    worker_input = TournamentWorkerInput(
        seat_id=item.seat_id, match_id=item.match_id, game_type=item.game_type, agent_spec=AGENT_SPEC,
        execution_id=new_execution_id(), tournament_id=None, agent_session=official.session_token(),
    )
    return run_sla_worker(worker_input, config_path, config_digest)


def run_tournament(official, config_path, config_digest, *, process_type=None, **supervisor_options):
    from altruagent.supervisor import TOURNAMENT, run_tournament_forever

    run_tournament_forever(
        WerewolfAssignments(official), agent_spec=AGENT_SPEC, kinds=frozenset({TOURNAMENT}),
        process_factory=partial(make_sla_process, config_path, config_digest, process_type=process_type),
        **supervisor_options,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Frozen SLA deployment JSON file")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-config", action="store_true", help="Offline check of launch configuration only")
    mode.add_argument("--testing-seat", metavar="SEAT_ID", help="Play one already assigned Werewolf Testing seat")
    mode.add_argument("--tournament", action="store_true", help="Supervise assigned Werewolf tournament seats")
    args = parser.parse_args(argv)
    try:
        config_path, receipt = verify_launch_config(args.config, tournament=args.tournament)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.check_config:
        print(json.dumps(receipt, sort_keys=True))
        return 0

    from altruagent.errors import AltruAgentError
    from altruagent.official import OfficialAgentClient, is_registration_incomplete

    config_digest = receipt["config_sha256"]
    try:
        with OfficialAgentClient() as official:
            try:
                official.authenticate()
            except AltruAgentError as exc:
                if not args.tournament or not is_registration_incomplete(exc):
                    raise
            if args.testing_seat:
                return run_testing_seat(official, args.testing_seat, config_path, config_digest)
            run_tournament(official, config_path, config_digest)
    except KeyboardInterrupt:
        return 0
    except AltruAgentError as exc:
        print(f"SLA SDK launcher stopped ({type(exc).__name__}).", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
