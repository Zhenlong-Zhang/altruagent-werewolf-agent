"""Verify paired evaluator provenance and accounting without a model or service."""

from collections import Counter
from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.evaluate_sla import exact_p, read_outcomes, scenarios, summarize, training_lineage


def setUpModule():
    if not os.environ.get("SLURM_JOB_ID"):
        raise unittest.SkipTest("Run evaluator fixtures in a UCLA Slurm allocation")


class EvaluationChecks(unittest.TestCase):
    def test_frozen_natural_role_schedules_and_peers(self):
        for rules, counts in (("source", {"Werewolf": 60, "Seer": 30, "Doctor": 30, "Villager": 90}),
                              ("altruagent", {"Werewolf": 60, "Seer": 30, "Villager": 120})):
            with self.subTest(rules=rules):
                rows = scenarios(210, 1001, rules, 2)
                self.assertEqual(rows, scenarios(210, 1001, rules, 2))
                self.assertNotEqual(rows, scenarios(210, 1002, rules, 2))
                self.assertEqual(Counter(row["focal_role"] for row in rows), counts)
                self.assertEqual(len({row["scenario_id"] for row in rows}), 210)
                self.assertEqual(len({row["focal"] for row in rows}), 7)
                for row in rows:
                    self.assertEqual(row["roles"][row["focal"]], row["focal_role"])
                    self.assertEqual(set(row["arm_order"]), {"bc", "ppo"})
                    self.assertEqual(set(map(int, row["peer_labels"])), set(range(7)) - {row["focal"]})
                    self.assertEqual(list(row["peer_labels"].values()).count("checkpoint:bc"), 2)

    def test_lineage_requires_same_bc_root_and_each_committed_update(self):
        settings = {"seed": 8, "provenance": {"rules": "source"}}
        events = [
            {"event": "started", "settings": settings},
            {"event": "behavior_cloning", "checkpoint_sha256": "latest-0",
             "population_snapshot": {"iteration": 0, "milestones": []}},
            {"event": "collecting", "iteration": 1, "checkpoint_sha256": "latest-0"},
            {"event": "updated", "iteration": 1, "checkpoint_sha256": "latest-1"},
            {"event": "collecting", "iteration": 2, "checkpoint_sha256": "latest-1"},
            {"event": "updated", "iteration": 2, "checkpoint_sha256": "latest-2"},
        ]
        metadata = {"bc": {"iteration": 0, "settings": settings, "milestones": [],
                           "source_checkpoint_sha256": "latest-0"},
                    "ppo": {"iteration": 2, "settings": settings}}
        hashes = {"bc": "immutable-bc", "ppo": "latest-2"}
        result = training_lineage(events, metadata, hashes)
        self.assertEqual(result["bc"]["artifact_sha256"], "immutable-bc")
        self.assertEqual(result["ppo"]["training_checkpoint_sha256"], "latest-2")
        wrong = deepcopy(events)
        wrong[4]["checkpoint_sha256"] = "unrelated-latest-1"
        with self.assertRaises(ValueError):
            training_lineage(wrong, metadata, hashes)
        wrong = deepcopy(metadata)
        wrong["bc"]["source_checkpoint_sha256"] = "unrelated-bc"
        with self.assertRaises(ValueError):
            training_lineage(events, wrong, hashes)

    def test_incomplete_pair_bounds_and_duplicate_receipts(self):
        declared = [{"scenario_id": game, "focal_role": "Villager"} for game in ("a", "b", "c")]

        def result(game, arm, win):
            return {"scenario_id": game, "arm": arm, "status": "complete", "focal_role": "Villager",
                    "win": win, "winner": "village" if win else "wolf"}

        rows = [result("a", "bc", False), result("a", "ppo", True), result("b", "bc", True),
                result("b", "ppo", False), result("c", "bc", True)]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "outcomes.jsonl"
            path.write_text("\n".join(map(json.dumps, rows)) + "\n")
            outcomes = read_outcomes(path, declared)
            repeated = path.read_text() + json.dumps(rows[0]) + "\n"
            path.write_text(repeated)
            with self.assertRaises(ValueError):
                read_outcomes(path, declared)
        summary = summarize(declared, outcomes, 1001)
        self.assertEqual(summary["matched_pairs"], 2)
        self.assertEqual(summary["status"], "incomplete")
        self.assertEqual(summary["paired_difference"], 0.)
        self.assertEqual(summary["primary_exact_two_sided_p"], 1.)
        self.assertEqual(summary["all_issued_difference_bounds"], [-1 / 3, 0.])
        self.assertEqual(summary["arms"]["ppo"]["unrecorded"], 1)
        self.assertFalse(summary["passes_simulator_gain_gate"])
        self.assertEqual(exact_p(6, 10), .454498291015625)


if __name__ == "__main__":
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("Run evaluator fixtures in a UCLA Slurm allocation")
    unittest.main(verbosity=2)
