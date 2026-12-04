"""Exercise the real SLA simulator and learner with a deterministic test frontend."""

import argparse
import asyncio
from collections import Counter
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace


class FixtureFrontend:
    """Only game mechanics and learner integration are tested with these inputs."""

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return None

    def options(self, view):
        actor = view["id"]
        assert not {"roles", "winner", "info", "roles_for_audit_only"} & view.keys()
        assert view["alive"][actor]
        if view["role"] != "Werewolf":
            assert view["teammate"] is None
        if view["role"] != "Seer":
            assert not view["investigations"]
        for item in view["private_messages"]:
            assert actor == item["sender"] or actor in item["recipients"]
        if view["phase"] == "discussion":
            return [f"Seat {actor} fixture speech {index}." for index in range(2)], [True, True]
        actions = view["legal_actions"][:3]
        return actions, [True, *([False] * (len(actions) - 1))]

    async def choose(self, view, style):
        if view["role"] == "Werewolf":
            assert style in {"quiet", "active", "aggressive"}
        else:
            assert style in {"secretive", "proactive", "default"}
        for _ in range(view["id"] % 3):
            await asyncio.sleep(0)
        actions, _ = self.options(view)
        return {"action": actions[0]}

    async def prepare(self, view, teacher=False):
        import torch
        from werewolf_agent.sla_policy import SLAInput

        actions, mask = self.options(view)
        for _ in range((7 - view["id"]) % 4):
            await asyncio.sleep(0)
        player, observation = torch.zeros(246), torch.zeros(1536)
        player[view["id"]] = 1.
        observation[0] = float(view["n_round"]) / 12.
        observation[1] = float(view["phase"] == "discussion")
        vectors = torch.zeros(len(actions), 1536)
        for index, action in enumerate(actions):
            vectors[index, index] = float(len(action) if isinstance(action, str) else action + 1) / 32.
        return SimpleNamespace(state=SLAInput(player, observation, vectors, mask),
                               teacher_index=0 if teacher else -1,
                               candidates=[{"action": action} for action in actions],
                               receipt={"teacher_native_match": True})


def fixture_driver(audit_dir, rules):
    from werewolf_agent.sla_driver import PopulationDriver

    class AuditedDriver(PopulationDriver):
        def __init__(self):
            super().__init__({"audit_dir": str(audit_dir), "rules": rules, "reward_mode": "source",
                              "parallel_games": 3, "max_rounds": 24, "gamma": .95})
            self.game_events = {}

        def _frontend(self, seed):
            return FixtureFrontend()

        def _game(self, split, seed, index, population):
            game = super()._game(split, seed, index, population)
            events = self.game_events[game.game_id] = []
            original_step = game.env.step

            def step(actions):
                before = game.env.tick
                active = tuple(seat for seat, view in enumerate(game.observations) if view is not None)
                fixture = FixtureFrontend()
                assert tuple(seat for seat, action in enumerate(actions) if action is not None) == active
                for seat in active:
                    options, legal = fixture.options(game.observations[seat])
                    assert actions[seat] in [option for option, allowed in zip(options, legal) if allowed]
                observations, rewards, terminal, info = original_step(actions)
                assert game.env.tick == before + 1
                events.append({"tick": before, "active": active, "alive": list(game.env.alive),
                               "rewards": rewards, "terminal": terminal})
                return observations, rewards, terminal, info

            game.env.step = step
            return game

    return AuditedDriver()


def audit_rollouts(rollouts, game_events, gamma):
    metrics = Counter()
    for rollout in rollouts:
        events = game_events[rollout.game_id]
        learners = set(rollout.learner_seats)
        assert len(learners) == 4 and len(rollout.peer_labels) == 3
        assert learners.isdisjoint(rollout.peer_labels)
        assert len(events) == rollout.raw_env_steps
        assert rollout.env_steps == sum(bool(learners.intersection(event["active"])) for event in events)
        assert rollout.env_steps <= rollout.raw_env_steps
        assert events[-1]["terminal"] and not any(event["terminal"] for event in events[:-1])
        metrics["games"] += 1
        for label in rollout.peer_labels.values():
            metrics["historical_peers"] += label.startswith("checkpoint:")
        for seat, trace in rollout.traces.items():
            active = [event["tick"] for event in events if seat in event["active"]]
            assert len(trace.transitions) == len(active)
            assert trace.terminal and trace.bootstrap_value == 0.
            for visit, transition in enumerate(trace.transitions):
                start = active[visit]
                end = active[visit + 1] if visit + 1 < len(active) else len(events)
                assert transition.elapsed == end - start
                expected = math.fsum(gamma ** (tick - start) * events[tick]["rewards"][seat]
                                     for tick in range(start, end))
                assert math.isclose(transition.reward, expected, abs_tol=1e-10, rel_tol=1e-12)
                if end == len(events) and any(not events[tick]["alive"][seat] for tick in range(start, end - 1)):
                    assert abs(events[-1]["rewards"][seat]) == 100.
                    metrics["dead_seats_with_delayed_terminal_credit"] += 1
            metrics["learner_decisions"] += len(trace.transitions)
        metrics["raw_events"] += len(events)
        metrics["learner_events"] += rollout.env_steps
    assert metrics["raw_events"] > metrics["learner_events"]
    assert metrics["dead_seats_with_delayed_terminal_credit"] > 0
    return dict(metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        parser.error("Run the learner integration fixture within a UCLA Slurm compute allocation")

    import torch
    from werewolf_agent.sla_mappo import PPOConfig, clone, optimizer_for, save_checkpoint, update
    from werewolf_agent.sla_policy import PolicyConfig, SLAActorCritic

    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "2")))
    torch.manual_seed(13183)
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    profiles = {}
    for rules in ("source", "altruagent"):
        driver = fixture_driver(args.out / f"{rules}-audit", rules)
        model = SLAActorCritic(PolicyConfig(width=12, heads=3, blocks=1)).to(device)
        config = PPOConfig(epochs=2, minibatch=32)
        optimizer = optimizer_for(model, config)
        rng = torch.Generator().manual_seed(13183)
        bc = clone(model, optimizer, driver.demonstrations("train", 4, 26723),
                   driver.demonstrations("validation", 2, 27819), config, device, 2, rng)
        population = []
        iterations = []
        for iteration, seed in enumerate((38183, 48581)):
            policy_id = f"fixture-{rules}-{iteration}"
            rollouts = driver.collect(model, 8, seed, policy_id, tuple(population), device)
            snapshot = args.out / f"fixture-{rules}-{iteration}.pt"
            save_checkpoint(snapshot, model, optimizer, fixture=True)
            previous = next(model.parameters()).detach().clone()
            updated = update(model, optimizer, rollouts, policy_id, config, device, rng)
            assert not torch.equal(previous, next(model.parameters()))
            checked = audit_rollouts(rollouts, driver.game_events, driver.gamma)
            assert checked.get("historical_peers", 0) > 0 if iteration else checked.get("historical_peers", 0) == 0
            population.append(snapshot)
            iterations.append({"fixture": checked, "update": updated})
        profiles[rules] = {"behavior_cloning": bc, "generations": iterations}
    result = {"scope": "Simulator and learner integration with deterministic fake frontend",
              "job": os.environ["SLURM_JOB_ID"], "device": str(device), "profiles": profiles}
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    (args.out / "fixture-results.json").write_text(payload)
    print(payload, end="")


if __name__ == "__main__":
    main()
