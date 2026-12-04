"""Verify opt-in SLA SDK rendering and seat privacy without launching a game."""

import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace


def fixture():
    from altruagent import DecisionContext, LegalAction

    owner = {"session_hash": hashlib.sha256(b"fixture-game").hexdigest()[:16], "seat": 2}
    context = DecisionContext("fixture-game", None, "werewolf", "fixture-agent", 2)
    players = [{"name": f"Player{seat}", "position": seat} for seat in range(7)]
    game = {"day": 2, "phase": "day_vote", "alive": [row["name"] for row in players if row["position"] != 5],
            "vote_history": [{"day": 1, "votes": {"Player2": "Player4", "Player3": "abstain"}, "eliminated": None}],
            "dead": [{"player": "Player5", "role": "villager", "day": 2, "cause": "night_kill"}],
            "unreleased_roles": "FULL_ROSTER_MUST_NOT_ENTER_SLA"}
    raw = {"game_state": game, "players": players}
    action = LegalAction("4", "Vote to eliminate Player4",
                         {"session_id": "fixture-game", "action_id": "4", "state_version": 10})
    state = SimpleNamespace(session_id=context.session_id, raw=raw, phase="moving", state_version=10,
                            move_count=27,
                            observation="Your role: SEER\nYour investigations: Player4 is wolf",
                            new_messages=[{"seq": 2, "sender": 1, "recipients": [2], "content": "PRIVATE_FIXTURE"}],
                            legal_actions=[action, LegalAction("7", "Abstain", {})],
                            terminated_messaging=[], is_terminal=False, returns=None,
                            termination_reason=None, final_result=None)
    return owner, context, state, action


def run(directory):
    from altruagent import SendMessage, TERMINATE_MESSAGING
    from werewolf_agent.sla_live_entry import (
        SLALiveSeat, SLALiveTable, audit_terminal, local_endpoint, run_game_with_transcript, training_frontend_options,
    )
    from werewolf_agent.sla_platform_observation import platform_observation

    owner, context, state, sdk_action = fixture()
    ledger = {}
    view, legal = platform_observation(state, context, owner, ledger, [], 1)
    assert view["owner"] == {"game_id": owner["session_hash"], "seat": 2}
    assert view["role"] == "Seer" and view["investigations"] == {4: "wolf"} and view["teammate"] is None
    assert view["public_deaths"][0]["seat"] == 5 and not view["alive"][5]
    assert view["vote_history"][0]["votes"] == {2: 4, 3: 7}
    assert view["private_messages"][0]["text"] == "PRIVATE_FIXTURE"
    assert "FULL_ROSTER_MUST_NOT_ENTER_SLA" not in json.dumps(view) and "belief_scores" not in view
    assert legal[4] is sdk_action and legal[7].label == "Abstain"

    table = SimpleNamespace(journal_dir=directory, receipt={"checkpoint_sha256": "fixture-only"},
                            owner=lambda ctx: {**owner, "seat": ctx.seat_position},
                            seconds=1., chat_cap=1)
    seat = SLALiveSeat(table, owner)
    try:
        def choose(view, state, seconds):
            action = {"text": "My claim is based on day one.", "recipients": [1]} if (
                view["status"] == "discussion") else 4
            result = SimpleNamespace(candidates=[{"action": action}], receipt={},
                                     observation_text="PRIVATE_FIXTURE")
            return result, SimpleNamespace(action=0, log_prob=0.), "fixture-seed"

        seat.select = choose
        assert seat.choose_action(state, context) is sdk_action
        seat.result({"accepted": True}, context, "action")
        transcript_calls = []
        resets = []

        async def close_frontend():
            return None

        seat.frontend = SimpleNamespace(discard_game=resets.append, aclose=close_frontend)
        seat.prepared_message_days = {2: 2}

        def fetch(since):
            transcript_calls.append(since)
            messages = []
            if len(transcript_calls) == 2:
                messages = [
                    {"seq": 2, "sender": 1, "recipients": [2], "content": "PRIVATE_FIXTURE", "day": 1},
                    {"seq": 4, "sender": 0, "recipients": [], "content": "LATE_FIXTURE", "move_index": 27},
                ]
            return {"session_id": state.session_id, "messages": messages}

        def simulated_sdk(game, ctx, agent):
            state.phase = "messaging"
            state.new_messages = [{"seq": 9, "sender": 3, "recipients": [], "content": "SEEN_LATER_DELTA"}]
            speech = seat.choose_message(state, context)
            assert isinstance(speech, SendMessage) and speech.recipients == [1]
            seat.result({"accepted": True}, context, "speech")
            assert seat.choose_message(state, context) is TERMINATE_MESSAGING
            seat.result({"accepted": True}, context, "speech")
            # Stock SDK did not hand the contestant a decision callback on
            # the moving snapshot containing sequence 4. Vote delta is empty.
            state.phase = "moving"
            state.new_messages = []
            state.move_count = 31
            queried = []

            def vote(view, state, seconds):
                queried.append(view)
                return choose(view, state, seconds)

            seat.select = vote
            assert seat.choose_action(state, context) is sdk_action
            assert "LATE_FIXTURE" in json.dumps(queried[0]["history"][1])
            assert queried[0]["private_messages"][0]["day"] == 1
            assert 9 in seat.messages
            assert resets == [owner["session_hash"]]
            seat.result({"accepted": True}, context, "action")
            return state

        game = SimpleNamespace(session_id=context.session_id, get_messages=fetch)
        agent = SimpleNamespace(seat=lambda _: seat)
        assert run_game_with_transcript(game, context, agent, runner=simulated_sdk) is state
        assert transcript_calls == [-1, -1] and seat.transcript_cursor == 4 and seat.transcript_reader is None
        seat.transcript_reader = lambda since: {"messages": [
            {"seq": 6, "sender": 0, "recipients": [3], "content": "FOREIGN_REFRESH_FIXTURE"},
        ]}
        assert not seat.refresh_transcript(state, 2)
        assert 6 not in seat.messages and seat.transcript_cursor == 4
        seat.transcript_reader = None
        state.raw["game_state"]["day"] = 3
        state.phase = "messaging"
        state.new_messages = []
        seat.select = lambda *args: (SimpleNamespace(candidates=[{"action": "word " * 51}]),
                                    SimpleNamespace(action=0), "fixture-long")
        assert seat.choose_message(state, context) is TERMINATE_MESSAGING
        seat.result({"accepted": True}, context, "speech")
        seat.select = choose
        state.new_messages = [{"seq": 3, "sender": 1, "recipients": [3], "content": "ILLEGAL_FIXTURE"}]
        state.phase = "moving"
        fallback = seat.choose_action(state, context)
        assert fallback.action_id == "7" and 3 not in seat.messages
        seat.result({"accepted": False, "error": "FIXTURE_REJECTION"}, context, "action")
        state.is_terminal = True
        state.final_result = {"session_id": context.session_id, "your_return": 1}
        assert not audit_terminal(state, context)["verified"]
        state.termination_reason = "completed"
        seat.terminal(state, context)
    finally:
        seat.close()
    journal = seat.journal.read_text()
    assert all(text not in journal for text in ("PRIVATE_FIXTURE", "ILLEGAL_FIXTURE", "My claim",
                                                "LATE_FIXTURE", "FOREIGN_REFRESH_FIXTURE"))
    rows = [json.loads(line) for line in journal.splitlines()]
    assert any(row["event"] == "policy_fallback" for row in rows)
    assert any(row["event"] == "evidence_memory_reset" and row["corrected_claims"] == 1 for row in rows)
    assert {row["coverage"] for row in rows if row["event"] == "transcript_refresh"} == {
        "authorized_refresh", "delta_only", "delta_fallback",
    }
    assert rows[-1]["event"] == "terminal" and rows[-1]["verified"]
    assert local_endpoint("http://127.0.0.1:8181/v1") == "http://127.0.0.1:8181/v1"
    try:
        local_endpoint("http://127.0.0.1@example.invalid/v1")
    except ValueError:
        pass
    else:
        raise AssertionError("Non-loopback service accepted")
    driver = directory / "driver.json"
    driver.write_text(json.dumps({"chat_options": {"temperature": .4}, "precision": "fixture"}))
    config = {"training_driver_config": str(driver)}
    training = {"driver_config_sha256": hashlib.sha256(driver.read_bytes()).hexdigest()}
    options, runtime = training_frontend_options(config, training)
    assert options == {"chat_options": {"temperature": .4}, "embedding_dimensions": None}
    assert runtime == {"precision": "fixture"}
    for changed in ({}, {**config, "chat_options": {"temperature": .9}}):
        try:
            training_frontend_options(changed, training)
        except ValueError:
            pass
        else:
            raise AssertionError("Live frontend accepted unverified training settings")
    source = object.__new__(SLALiveTable)
    source.profile, source.mode = "source-testing", "sample"
    assert source.owner(context) == owner
    try:
        source.owner(replace(context, tournament_id="fixture-tournament"))
    except ValueError:
        pass
    else:
        raise AssertionError("Source-only checkpoint allowed on a tournament seat")


def check_release_launcher(directory):
    from pickle import dumps, loads
    from unittest.mock import patch

    from altruagent import DecisionContext, runner, worker
    from altruagent.models import OfficialAssignment
    from werewolf_agent import sla_release_runner as release

    config = directory / "release.json"
    config.write_text(json.dumps({"checkpoint": "fixture.pt", "checkpoint_sha256": "c" * 64,
        "training_driver_config": "driver.json", "journal_dir": "fixture-journal",
        "endpoint": "env:SLA_CHAT_ENDPOINT", "embedding_endpoint": "env:SLA_EMBED_ENDPOINT",
        "model": "fixture-chat", "model_revision": "fixture-chat-pin",
        "embedding_model": "fixture-embed", "embedding_revision": "fixture-embed-pin"}))
    path, details = release.verify_launch_config(config, tournament=True)
    digest = details["config_sha256"]
    assert {key: details[key] for key in ("profile", "mode", "chat_cap", "request_budget_seconds")} == {
        "profile": "target", "mode": "sample", "chat_cap": 1, "request_budget_seconds": 30.}
    assert release.main(["--config", str(path), "--check-config"]) == 0
    assignments = [
        OfficialAssignment("test-match", "test-seat", "werewolf", context="testing"),
        OfficialAssignment("event-match", "event-seat", "werewolf", context="tournament", tournament_id="event"),
        OfficialAssignment("other-match", "other-seat", "pokemon", context="tournament", tournament_id="event"),
    ]
    official = SimpleNamespace(assignments=lambda: assignments, session_token=lambda: None)
    routes, processes = [], []

    class InlineProcess:
        def __init__(self, *, target, args, daemon):
            assert target is release.sla_process_entry and loads(dumps(target)) is target and daemon
            self.target, self.args = target, args
            processes.append(self)

        def start(self):
            try:
                self.target(*self.args)
            except SystemExit as exc:
                assert exc.code == 0
            else:
                raise AssertionError("SDK worker entry did not return an exit code")

        def is_alive(self):
            return False

        def join(self, timeout=None):
            pass

    def sdk_game(game, context, contestant):
        assert contestant.seat(context).transcript_reader(since=-1) == {"messages": []}
        routes.append(("game", context.tournament_id))
        return "terminal-fixture"

    def sdk_worker(worker_input, *, run_game_fn):
        assert worker_input.agent_spec == release.AGENT_SPEC
        assert len(worker_input.execution_id) == 43
        assert os.environ["WEREWOLF_SLA_LIVE_CONFIG"] == str(path)
        ctx = DecisionContext(worker_input.match_id, worker_input.tournament_id, "werewolf", "fixture-agent", 2)
        game = SimpleNamespace(session_id=ctx.session_id, get_messages=lambda since: {"messages": []})
        seat = SimpleNamespace(transcript_reader=None)
        contestant = SimpleNamespace(receipt={"runtime_config_sha256": digest}, seat=lambda _: seat)
        assert run_game_fn(game, ctx, contestant) == "terminal-fixture"
        assert seat.transcript_reader is None
        routes.append(("worker", worker_input.seat_id))
        return 0

    with patch.object(worker, "run_tournament_worker", side_effect=sdk_worker), patch.object(
            runner, "run_game", side_effect=sdk_game):
        assert release.run_testing_seat(official, "test-seat", path, digest) == 0
        try:
            release.run_testing_seat(official, "event-seat", path, digest)
        except ValueError:
            pass
        else:
            raise AssertionError("Single Testing mode accepted a tournament seat")
        release.run_tournament(official, path, digest, process_type=InlineProcess,
                               max_iterations=1, sleep=lambda _: None, log=lambda _: None)
    assert len(processes) == 1
    assert routes == [("game", None), ("worker", "test-seat"), ("game", "event"), ("worker", "event-seat")]


def check_release_host(directory):
    from tarfile import open as tar_open
    from unittest.mock import patch

    import serve_sla_release as host

    root = directory / "host"
    sdk = root / "starter"
    (sdk / "altruagent").mkdir(parents=True)
    training = root / "fixture-train.py"
    training.write_text("raise AssertionError('training fixture was called')\n")
    profile = root / "execution-profile.json"
    profile.write_text('{"rules":"altruagent"}')
    archive = root / "training-source.tgz"
    with tar_open(archive, "w:gz") as frozen:
        for source in (training, profile):
            frozen.add(source, arcname=source.name)
    spec = {"chat": {"alias": "chat-pin", "revision": "c", "sha256": "1" * 64},
            "embedding": {"alias": "embed-pin", "revision": "e", "sha256": "2" * 64},
            "backend": {"revision": "a" * 40}}
    (root / "models-gguf.json").write_text(json.dumps(spec))
    lock = root / "final-stack-lock.json"
    lock.write_text(json.dumps({"schema": "sla-final-stack-lock-v1", "backends": spec,
        "training_archive_sha256": host.sha(archive), "models_spec_sha256": host.sha(root / "models-gguf.json"),
        "execution_profile": json.loads(profile.read_text()), "training_files": {training.name: host.sha(training)},
        "deployment_files": {}, "sdk_files": {}, "deployment_settings": host.DEPLOYMENT_SETTINGS}))
    with patch.object(host.subprocess, "Popen", side_effect=AssertionError("Offline check started a process")):
        assert host.main(["--lock", str(lock), "--root", str(root), "--check"]) == 0

    affinity = host.affinity_split(range(16))
    assert {kind: len(cpus) for kind, cpus in affinity.items()} == {"chat": 10, "embedding": 4, "decision": 2}
    chat = host.service_command("llama-server", "chat", "chat.gguf", "chat-pin", affinity["chat"], 8001)
    embed = host.service_command("llama-server", "embedding", "embed.gguf", "embed-pin", affinity["embedding"], 8002)
    config = host.deployment_config(host.DEPLOYMENT_SETTINGS, host.model_identities(spec),
                                    "last.pt", "3" * 64, "driver.json", "journal")
    assert config["chat_cap"] == 1 and config["request_budget_seconds"] == 105 and config["mode"] == "sample"
    assert config["endpoint"] == "env:SLA_CHAT_ENDPOINT" and config["embedding_endpoint"] == "env:SLA_EMBED_ENDPOINT"
    assert chat[chat.index("--host") + 1] == embed[embed.index("--host") + 1] == "127.0.0.1"
    assert chat[chat.index("--parallel") + 1] == "2"
    assert chat[chat.index("--n-gpu-layers") + 1] == embed[embed.index("--n-gpu-layers") + 1] == "99"
    assert "--pooling" in embed and embed[embed.index("--pooling") + 1] == "last"
    release = host.release_command("python", "live.json", affinity["decision"], "fixture-seat")
    assert release == ["taskset", "-c", "14,15", "python", "-m", "werewolf_agent.sla_release_runner",
                       "--config", "live.json", "--testing-seat", "fixture-seat"]
    tournament = host.release_command("python", "live.json", affinity["decision"], None)
    assert tournament[-1] == "--tournament" and "train_sla.py" not in tournament


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        parser.error("Run the SDK fixture within the UCLA validation allocation")
    with TemporaryDirectory() as temporary:
        location = Path(temporary)
        run(location)
        check_release_launcher(location)
        check_release_host(location)
    print("SLA SDK fixture passed. No games or service calls were launched.")


if __name__ == "__main__":
    main()
