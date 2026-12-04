"""Scripted source and AltruAgent environment checks for a UCLA allocation."""

from collections import Counter
import hashlib
import os
from pathlib import Path
import unittest


WOLF, SEER, DOCTOR, VILLAGER = "Werewolf", "Seer", "Doctor", "Villager"
PLATFORM_ROLES = (SEER, WOLF, VILLAGER, WOLF, VILLAGER, VILLAGER, VILLAGER)
SOURCE_ROLES = (SEER, WOLF, DOCTOR, WOLF, VILLAGER, VILLAGER, VILLAGER)
SOURCE_ENGINE_SHA256 = "4fdae0bfd3d053b64d02c65a6a559570373e184abd410083411581231cf094a7"


def setUpModule():
    if not os.environ.get("SLURM_JOB_ID"):
        raise unittest.SkipTest("Run scripted environment checks on UCLA Slurm")


class EnvironmentChecks(unittest.TestCase):
    def environment(self, rules="altruagent", seed=31, max_rounds=12, roles=None, reward_mode="source"):
        from werewolf_agent.sla_environment import SLAEnvironment

        env = SLAEnvironment(seed=seed, rules=rules, reward_mode=reward_mode, max_rounds=max_rounds)
        observations = env.reset(roles=roles)
        self.check_observations(env, observations)
        return env, observations

    def check_observations(self, env, observations):
        self.assertEqual(len(observations), 7)
        for seat, observation in enumerate(observations):
            if observation is None:
                continue
            self.assertTrue(env.alive[seat])
            self.assertEqual(observation["id"], seat)
            self.assertEqual(observation["role"], env.roles[seat])
            self.assertEqual(list(observation["alive"]), list(env.alive))
            if observation["role"] != WOLF:
                self.assertIsNone(observation["teammate"])
            else:
                partner = next(index for index, role in enumerate(env.roles) if role == WOLF and index != seat)
                self.assertEqual(observation["teammate"], partner)
            self.assertTrue(all(type(action) is int for action in observation["legal_actions"]))
            self.assertNotIn("roles", observation)
            self.assertNotIn("votes", observation)

    def advance(self, env, observations, choices=None):
        choices = choices or {}
        actions = [None] * 7
        for seat, observation in enumerate(observations):
            if observation is None:
                continue
            if observation["phase"] == "discussion":
                actions[seat] = choices.get(seat, f"Public evidence from seat {seat}.")
            else:
                legal = observation["legal_actions"]
                self.assertTrue(legal)
                actions[seat] = choices.get(seat, legal[0])
        tick = env.tick
        result = env.step(actions)
        seen, rewards, terminal, info = result
        self.assertGreater(env.tick, tick)
        self.assertIsInstance(terminal, bool)
        self.assertIsInstance(info, dict)
        self.assertEqual(terminal, env.terminal)
        self.assertEqual(len(rewards), 7)
        self.check_observations(env, seen)
        if terminal:
            self.assertTrue(all(observation is None for observation in seen))
        return result

    def discussion(self, env, observations):
        views = {}
        for _ in range(36):
            if env.phase != "discussion":
                self.assertTrue(views)
                return observations, views
            views.update({i: view for i, view in enumerate(observations) if view is not None})
            observations, _, terminal, _ = self.advance(env, observations)
            self.assertFalse(terminal)
        self.fail("Discussion did not advance")

    def vote(self, env, observations, choices):
        for _ in range(7):
            self.assertEqual(env.phase, "day_vote")
            for seat, view in enumerate(observations):
                if view is not None:
                    self.assertEqual(set(view["legal_actions"]), {
                        i for i, alive in enumerate(env.alive) if alive and i != seat} | {7})
            abstain = {i: choices.get(i, 7) for i in range(7)}
            result = self.advance(env, observations, abstain)
            observations, _, terminal, _ = result
            if terminal or env.phase != "day_vote":
                return result
        self.fail("Day vote did not resolve")

    def night(self, env, observations, choices):
        for _ in range(4):
            self.assertIn(env.phase, {"night_wolf", "night_seer", "night_doctor"})
            result = self.advance(env, observations, choices)
            observations, _, terminal, _ = result
            if terminal or env.phase == "discussion":
                return result
        self.fail("Night did not resolve")

    def first_day(self, env, observations):
        self.assertEqual(env.day, 1)
        self.assertEqual(env.phase, "night_seer")
        self.assertEqual([i for i, view in enumerate(observations) if view is not None], [0])
        self.assertEqual(set(observations[0]["legal_actions"]), set(range(1, 7)))
        observations, _, terminal, _ = self.advance(env, observations, {0: 1})
        self.assertFalse(terminal)
        self.assertTrue(all(env.alive))
        self.assertEqual(env.phase, "discussion")
        self.assertIn(1, env.knowledge[0])
        return observations

    def test_source_identity_and_second_wolf_override(self):
        repo = Path(__file__).resolve().parents[1]
        source = repo / "werewolf_agent/vendor/sla_environment_original.py"
        self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), SOURCE_ENGINE_SHA256)
        license_text = (repo / "werewolf_agent/vendor/MAPPO_LICENSE").read_text()
        self.assertIn("MIT License", license_text)
        env, observations = self.environment("source", roles=SOURCE_ROLES)
        self.assertEqual(tuple(env.roles), SOURCE_ROLES)
        self.assertEqual({i for i, view in enumerate(observations) if view is not None}, {0, 1, 2})
        observations, _, terminal, _ = self.night(env, observations, {0: 1, 1: 2, 2: 5, 3: 4})
        self.assertFalse(terminal)
        self.assertFalse(env.alive[4])
        self.assertTrue(env.alive[2])
        _, views = self.discussion(env, observations)
        self.assertIn("you saw player_1 is a Werewolf", str(views[0]["history"]))
        for seat in (1, 2, 3, 5, 6):
            self.assertNotIn("you saw player_1", str(views[seat]["history"]))

    def test_platform_peaceful_night_and_dawn_resolution(self):
        env, observations = self.environment(roles=PLATFORM_ROLES)
        observations = self.first_day(env, observations)
        observations, _ = self.discussion(env, observations)
        observations, _, terminal, _ = self.vote(env, observations, {1: 2, 3: 4})
        self.assertFalse(terminal)
        self.assertTrue(all(env.alive))
        self.assertEqual(env.day, 2)
        self.assertEqual(env.phase, "night_wolf")
        for seat, view in enumerate(observations):
            if view is not None:
                self.assertEqual(env.roles[seat], WOLF)
                self.assertEqual(set(view["legal_actions"]), {0, 2, 4, 5, 6})
                self.assertNotIn("proposed to kill", str(view["history"]))
        observations, _, terminal, info = self.night(env, observations, {1: 0, 3: 2, 0: 3})
        self.assertFalse(terminal)
        self.assertFalse(env.alive[0])
        self.assertTrue(env.alive[2])
        self.assertIn(3, env.knowledge[0])
        self.assertIn("death", {event["type"] for event in info["events"]})
        _, views = self.discussion(env, observations)
        self.assertNotIn(0, views)
        for view in views.values():
            history = str(view["history"]).casefold()
            self.assertIn("seer", history)
            self.assertNotIn("you saw player_3", history)

    def test_platform_public_private_visibility_and_vote_validation(self):
        env, observations = self.environment(roles=PLATFORM_ROLES)
        observations = self.first_day(env, observations)
        address = "Private marker may only reach these seats."
        with self.assertRaises(ValueError):
            env.send_private(1, 1, address)
        with self.assertRaises(ValueError):
            env.send_private(1, 7, address)
        with self.assertRaises(ValueError):
            env.send_private(-1, 3, address)
        with self.assertRaises(ValueError):
            env.send_private(1, 3, "word " * 51)
        env.send_private(1, 3, address)
        observations, views = self.discussion(env, observations)
        for seat, view in views.items():
            self.assertEqual(address in str(view["private_messages"]), seat in {1, 3})
            if seat not in {1, 3}:
                self.assertNotIn(address, str(view["history"]))
            if seat != 0:
                self.assertNotIn("you saw player_1", str(view["history"]))
        self.assertGreater(len(views), 2)
        first = next(i for i, view in enumerate(observations) if view is not None)
        history = str(observations[first]["history"])
        self.assertIn(f"Public evidence from seat {(first + 1) % 7}.", history)
        self.assertTrue(all(not view["vote_history"] for view in observations if view is not None))
        illegal = [None if view is None else 7 for view in observations]
        illegal[first] = first
        alive = list(env.alive)
        with self.assertRaises(ValueError):
            env.step(illegal)
        self.assertEqual(list(env.alive), alive)
        self.assertEqual(env.phase, "day_vote")
        choices = {0: 2, 1: 4}
        first_vote = [choices.get(i, 7) if view is not None else None for i, view in enumerate(observations)]
        initial_count = sum(vote is not None for vote in first_vote)
        observations, _, terminal, info = env.step(first_vote)
        self.assertFalse(terminal)
        if initial_count < 7:
            self.assertEqual(env.phase, "day_vote")
            self.assertTrue(env.votes)
            self.assertNotIn("vote", {event["type"] for event in info["events"]})
            for view in observations:
                if view is not None:
                    self.assertNotIn("voted for", str(view["history"]))
            observations, _, terminal, info = self.vote(env, observations, choices)
        self.assertFalse(terminal)
        self.assertTrue(all(env.alive))
        self.assertIn("vote", {event["type"] for event in info["events"]})

    def test_platform_dead_faction_members_receive_terminal_payoff(self):
        env, observations = self.environment(roles=PLATFORM_ROLES)
        observations = self.first_day(env, observations)
        observations, _ = self.discussion(env, observations)
        observations, _, terminal, _ = self.vote(env, observations, {})
        self.assertFalse(terminal)
        observations, _, terminal, _ = self.night(env, observations, {0: 3, 1: 2, 3: 2})
        self.assertFalse(terminal)
        self.assertFalse(env.alive[2])
        observations, _ = self.discussion(env, observations)
        observations, _, terminal, _ = self.vote(env, observations, {i: 1 for i in {0, 3, 4, 5, 6}})
        self.assertFalse(terminal)
        self.assertFalse(env.alive[1])
        observations, _, terminal, _ = self.night(env, observations, {0: 3, 3: 4})
        self.assertFalse(terminal)
        self.assertFalse(env.alive[4])
        observations, _ = self.discussion(env, observations)
        _, rewards, terminal, info = self.vote(env, observations, {i: 3 for i in {0, 5, 6}})
        self.assertTrue(terminal)
        self.assertEqual(info["winner"], "village")
        self.assertEqual(list(rewards), [-100 if role == WOLF else 100 for role in PLATFORM_ROLES])

    def test_platform_stall_terminal_before_parity(self):
        env, observations = self.environment(roles=PLATFORM_ROLES)
        observations = self.first_day(env, observations)
        for day in (1, 2, 3):
            self.assertEqual(env.day, day)
            observations, _ = self.discussion(env, observations)
            observations, rewards, terminal, info = self.vote(env, observations, {})
            self.assertEqual(terminal, day == 3)
            if day < 3:
                victim = 2 if day == 1 else 4
                observations, _, terminal, _ = self.night(env, observations, {0: 3, 1: victim, 3: victim})
                self.assertFalse(terminal)
        self.assertEqual(sum(env.alive), 5)
        self.assertEqual(info["winner"], "wolf")
        self.assertEqual(list(rewards), [100 if role == WOLF else -100 for role in PLATFORM_ROLES])

    def test_seeded_replay_and_role_counts(self):
        for rules, expected in (("source", SOURCE_ROLES), ("altruagent", PLATFORM_ROLES)):
            with self.subTest(rules=rules):
                env, observations = self.environment(rules)
                copy, other = self.environment(rules)
                self.assertEqual(Counter(env.roles), Counter(expected))
                self.assertEqual(tuple(env.roles), tuple(copy.roles))
                self.assertEqual(observations, other)
                for _ in range(50):
                    left = self.advance(env, observations)
                    right = self.advance(copy, other)
                    self.assertEqual(left, right)
                    observations, _, terminal, _ = left
                    other = right[0]
                    if terminal:
                        break

    def test_source_cutoff_keeps_nonterminal_bootstrap_observations(self):
        env, observations = self.environment("source", max_rounds=3, roles=SOURCE_ROLES)
        for day in (1, 2, 3):
            self.assertEqual(env.day, day)
            observations, _, terminal, _ = self.night(env, observations, {0: 1, 1: 4, 2: 4, 3: 4})
            self.assertFalse(terminal)
            self.assertTrue(all(env.alive))
            observations, _ = self.discussion(env, observations)
            observations, _, terminal, info = self.vote(env, observations, {})
            self.assertFalse(terminal)
            self.assertEqual(info["truncated"], day == 3)
        self.assertTrue(any(view is not None for view in observations))
        self.assertIsNone(info["winner"])

    def test_platform_reward_profiles_differ_for_wolf_investigation(self):
        for profile, amount in (("source", 1), ("paper", 2)):
            with self.subTest(profile=profile):
                env, observations = self.environment(roles=PLATFORM_ROLES, reward_mode=profile)
                _, rewards, terminal, _ = self.advance(env, observations, {0: 1})
                self.assertFalse(terminal)
                self.assertEqual(list(rewards), [amount, -amount, 0, -amount, 0, 0, 0])

    def test_rejects_malformed_counts_and_short_action_vectors(self):
        from werewolf_agent.sla_environment import SLAEnvironment

        with self.assertRaises(ValueError):
            SLAEnvironment(seed=31, rules="altruagent", reward_mode="source", max_rounds=0)
        with self.assertRaises(ValueError):
            self.environment(roles=SOURCE_ROLES)
        with self.assertRaises(ValueError):
            self.environment("source", roles=PLATFORM_ROLES)
        env, _ = self.environment(roles=PLATFORM_ROLES)
        with self.assertRaises(ValueError):
            env.step([None] * 6)


if __name__ == "__main__":
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("Run scripted environment checks on UCLA Slurm")
    unittest.main(verbosity=2)
