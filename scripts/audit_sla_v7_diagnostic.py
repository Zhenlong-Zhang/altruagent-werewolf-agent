"""Audit the isolated full-width v7 diagnostic BC/PPO checkpoint; never train a model."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path


def records(path):
    data = path.read_bytes() if path.exists() else b""
    return [json.loads(line) for line in data[:data.rfind(b"\n") + 1].splitlines()]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reload-checkpoint", action="store_true")
    p.add_argument("--require-ppo", action="store_true")
    p.add_argument("--allow-incomplete", action="store_true")
    a = p.parse_args()
    events = records(a.run / "train" / "events.jsonl")
    games = records(a.run / "audit" / "games.jsonl")
    bc = [row for row in events if row.get("event") == "behavior_cloning"]
    updates = [row for row in events if row.get("event") == "updated"]
    starts = [row for row in events if row.get("event") == "started"]
    if starts:
        settings = starts[0]["settings"]
        if (settings.get("driver") != "werewolf_agent.sla_driver:factory"
                or settings.get("seed") != 173231
                or settings.get("model_config", {}).get("width") != 1536
                or settings.get("provenance", {}).get("rules") != "altruagent"):
            raise ValueError("This is not the actual fullwidth target-rules training run")
    split_ids = {}
    for row in games:
        if row.get("event") != "game_completed" or row.get("winner") not in {"wolf", "village"}:
            raise ValueError("Invalid terminal game receipt")
        if (len(row["learner_seats"]) != 4 or len(row["peer_labels"]) != 3
                or Counter(row["roles_for_audit_only"]) != Counter(Werewolf=2, Seer=1, Villager=4)
                or row["rules"] != "altruagent"):
            raise ValueError("Actual game cohort/role receipt does not match its contract")
        split_ids.setdefault(row["split"], set()).add(row["game_id"])
    train, validation, rollout = (split_ids.get(key, set()) for key in ("bc-train", "bc-validation", "rollout"))
    if train & validation or train & rollout or validation & rollout:
        raise ValueError("BC train/validation/fresh rollout game IDs overlap")
    report = {"run": str(a.run), "real_terminal_games": sum(len(value) for value in split_ids.values()),
        "unique_games_by_split": {key: len(value) for key, value in split_ids.items()},
        "all_recorded_game_receipts": len(games), "game_splits_disjoint": True,
        "bc_completed": bool(bc), "bc_optimizer_epochs": len(bc[-1]["result"]["validation_by_epoch"]) if bc else 0,
        "bc_teacher_training_examples": bc[-1]["result"]["train_examples"] if bc else 0,
        "ppo_committed_updates": len(updates),
        "ppo_environment_steps": updates[-1]["environment_steps"] if updates else 0,
        "ppo_learner_decisions": sum(row["result"]["learner_decisions"] for row in updates),
        "reload_verified": False, "learned_parameter_change_verified": False}
    if bc:
        result = bc[-1]["result"]
        if (result["train_games"] != 3 or result["validation_games"] != 1
                or len(result["validation_by_epoch"]) != 10 or len(train) != 3 or len(validation) != 1):
            raise ValueError("Diagnostic BC did not finish 3 train, 1 validation and 10 real epochs")
    if len(starts) != 1 or len(bc) != 1 or len(updates) > 1 or (
            (not a.allow_incomplete or updates) and (len(updates) != 1 or len(rollout) != 8)):
        raise ValueError("Require one genuine diagnostic BC and one eight-game PPO commit")
    if bc[0]["teacher_receipts"]["reused_teacher_games"] != 1:
        raise ValueError("No real single-game cache reuse in the diagnostic trainer")
    phase_roles = Counter()
    for row in games:
        if row["split"] == "rollout":
            phase_roles.update(row["phase_roles"])
    if updates and not all(phase_roles.get(key, 0) > 0 for key in ("night_wolf:Werewolf", "night_seer:Seer",
                                                                "discussion:Villager", "day_vote:Villager")):
        raise ValueError("The real PPO cohort lacked required game-phase and role coverage")
    resumed = [row for row in events if row["event"] == "resumed"]
    report.update(run_scope="diagnostic only", formal_data_imported=False,
                  reused_real_teacher_games=1, diagnostic_phase_roles=dict(phase_roles),
                  normal_resume_events=len(resumed))
    if a.reload_checkpoint:
        if not os.environ.get("SLURM_JOB_ID"):
            raise ValueError("Checkpoint/neural verification requires a UCLA compute allocation")
        import torch
        from werewolf_agent.sla_policy import PolicyConfig, SLAActorCritic, SLAInput, collate

        torch.set_num_threads(1)
        path = a.run / "train" / "latest.pt"
        # Keep one opened inode while the trainer atomically replaces latest.pt.
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            stream.seek(0)
            payload = torch.load(stream, map_location="cpu", weights_only=True)
        matching = [row for row in bc + updates if row.get("checkpoint_sha256") == digest]
        if not matching:
            raise ValueError("Checkpoint has not yet joined a complete committed event; retry the audit")
        if not payload.get("optimizer") or payload["metadata"]["settings"] != starts[0]["settings"]:
            raise ValueError("Checkpoint lost optimizer/source/configuration identity")
        optimizer_state = payload["optimizer"]["state"]
        if not optimizer_state or any(not bool(torch.isfinite(value).all()) for fields in optimizer_state.values()
                                      for value in fields.values() if torch.is_tensor(value)):
            raise ValueError("Optimizer state contains no verified finite moments")
        model = SLAActorCritic(PolicyConfig(**payload["model_config"]))
        model.load_state_dict(payload["model"], strict=True)
        import sys
        package = Path(sys.modules[SLAActorCritic.__module__].__file__).resolve().parent
        source_files = {"trainer": package.parent / "scripts/train_sla.py", "driver": package / "sla_driver.py",
            **{key: package / key for key in ("sla_policy.py", "sla_mappo.py", "sla_environment.py",
                "sla_language.py", "vendor/event_ppo.py", "vendor/sla_environment_original.py")}}
        for name, path in source_files.items():
            with path.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != payload["metadata"]["settings"]["source_sha256"][name]:
                raise ValueError("Reloading with another training source identity")
        if not all(bool(torch.isfinite(value).all()) for value in model.state_dict().values()):
            raise ValueError("Reloaded model contains nonfinite values")
        committed = set(payload["metadata"]["training_game_ids"])
        if not committed <= (train | validation | rollout):
            raise ValueError("Checkpoint training IDs lack real terminal audit receipts")
        iteration = payload["metadata"]["iteration"]
        joined_updates = [row for row in updates if row["iteration"] <= iteration]
        if [row["iteration"] for row in joined_updates] != list(range(1, iteration + 1)):
            raise ValueError("Checkpoint lacks a complete PPO journal lineage")
        collecting = {row["iteration"]: row for row in events if row.get("event") == "collecting"}
        rollout_committed = set()
        for update in joined_updates:
            current = update["iteration"]
            before = collecting[current]["checkpoint_sha256"]
            previous = bc[-1]["checkpoint_sha256"] if current == 1 else joined_updates[current - 2]["checkpoint_sha256"]
            if before != previous or update["result"]["games"] != 8 or len(update["result"]["epochs"]) != 10:
                raise ValueError("PPO generation does not match its exact policy/eight-game/ten-epoch contract")
            metrics = update["result"]
            tolerance = starts[0]["settings"]["ppo"]["propensity_tolerance"]
            if (not all(math.isfinite(value) for epoch in metrics["epochs"] for value in epoch.values())
                    or not all(0 <= epoch["clip_fraction"] <= 1 and epoch["preclip_grad_norm"] > 0
                               for epoch in metrics["epochs"])
                    or not all(0 <= metrics[key] <= tolerance
                               for key in ("max_behavior_logp_replay_error", "max_behavior_value_replay_error"))):
                raise ValueError("Nonfinite PPO metrics or mismatched behavior-policy replay")
            ids = {row["game_id"] for row in games if row["split"] == "rollout"
                   and row["policy_id"] == before and row["seed"] == 173231 + 1000 * current}
            if len(ids) != 8 or ids & rollout_committed or not ids <= committed:
                raise ValueError("PPO generation lacks eight fresh committed real terminal game IDs")
            rollout_committed.update(ids)
        if committed != train | validation | rollout_committed:
            raise ValueError("Checkpoint training-game membership disagrees with the joined commits")
        report.update(ppo_committed_updates=len(joined_updates),
            ppo_environment_steps=joined_updates[-1]["environment_steps"] if joined_updates else 0,
            ppo_learner_decisions=sum(row["result"]["learner_decisions"] for row in joined_updates),
            checkpoint_bound_real_games=len(committed), committed_game_membership_verified=True,
            ppo_eight_fresh_games_per_update_verified=bool(joined_updates))
        report.update(reload_verified=True, checkpoint_sha256=digest,
            checkpoint_iteration=payload["metadata"]["iteration"],
            committed_training_games=len(committed), optimizer_states=len(payload["optimizer"]["state"]),
            source_identity_reverified=True,
            rng_restore_strategy="Saved seed and iteration derive per-phase local generators; no serialized global RNG state")
        snapshot = a.run / "train" / "snapshot-bc.pt"
        if payload["metadata"]["iteration"] > 0:
            baseline = torch.load(snapshot, map_location="cpu", weights_only=True)
            if baseline["metadata"]["source_checkpoint_sha256"] != bc[-1]["checkpoint_sha256"]:
                raise ValueError("BC snapshot does not bind its actual cloning commit")
            changed, shared_changed, distance = 0, 0, 0.
            for name, value in model.named_parameters():
                before = baseline["model"][name]
                differs = not torch.equal(value, before)
                changed += differs
                shared_changed += differs and not name.startswith("value.")
                distance += float((value.detach().double() - before.double()).square().sum())
            probe = None
            for path in sorted((a.run / "audit" / "demonstrations").glob("*.pt")):
                if path.stem not in train:
                    continue
                saved = torch.load(path, map_location="cpu", weights_only=True)
                probe = next((row["state"] for row in saved["examples"] if sum(row["state"]["legal"]) >= 2), None)
                if probe is not None:
                    break
            if probe is None:
                raise ValueError("The real teacher cache lacks any multi-action policy probe")
            previous_policy = SLAActorCritic(model.config).eval()
            previous_policy.load_state_dict(baseline["model"], strict=True)
            inputs = collate([SLAInput(**probe)], model.config, "cpu")
            with torch.inference_mode():
                region = inputs[-1]
                original = previous_policy(*inputs)[0][region]
                current = model.eval()(*inputs)[0][region]
                if not bool(torch.isfinite(original).all() and torch.isfinite(current).all()):
                    raise ValueError("Cached real slate produced nonfinite legal logits")
                max_logit_change = float((current - original).abs().max())
                max_probability_change = float((current.softmax(0) - original.softmax(0)).abs().max())
            report.update(changed_trainable_tensors=changed, weight_l2_from_bc=math.sqrt(distance),
                          changed_non_value_trainable_tensors=shared_changed,
                          real_slate_legal_logits_max_abs_change=max_logit_change,
                          real_slate_action_probability_max_abs_change=max_probability_change,
                          finite_ppo_and_optimizer_metrics_verified=True,
                          learned_parameter_change_verified=(shared_changed > 0 and distance > 0
                              and max_logit_change > 0 and max_probability_change > 0))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, sort_keys=True))
    if a.require_ppo and not (report["ppo_committed_updates"] > 0 and report["reload_verified"]
                              and report["learned_parameter_change_verified"]):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
