"""Behavior cloning and shared-policy MAPPO for four acting seats per game."""

from dataclasses import asdict, dataclass
from itertools import islice
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch.nn import functional as F

from .sla_policy import PolicyConfig, SLAActorCritic, VERSION, collate
from .vendor.event_ppo import clipped_policy_loss, clipped_value_loss, masked_distribution


@dataclass(frozen=True)
class Demonstration:
    game_id: str
    state: object
    action: int


@dataclass(frozen=True)
class Transition:
    state: object
    action: int
    old_log_prob: float
    old_value: float
    reward: float
    elapsed: int = 1


@dataclass(frozen=True)
class SeatTrace:
    transitions: tuple
    terminal: bool = True
    bootstrap_value: float = 0.


@dataclass(frozen=True)
class JointRollout:
    game_id: str
    policy_id: str
    learner_seats: tuple
    traces: dict
    env_steps: int
    peer_labels: dict
    raw_env_steps: int | None = None


@dataclass(frozen=True)
class PPOConfig:
    gamma: float = .95
    lam: float = .95
    clip: float = .2
    entropy_coefficient: float = .01
    value_coefficient: float = 1.
    grad_clip: float = 10.
    learning_rate: float = 5e-4
    adam_epsilon: float = 1e-5
    weight_decay: float = 1e-6
    epochs: int = 10
    minibatch: int = 64
    reward_scale: float = 1.
    propensity_tolerance: float = 1e-4
    value_profile: str = "source"
    huber_delta: float = 10.

    def __post_init__(self):
        positive = (self.clip, self.grad_clip, self.learning_rate, self.adam_epsilon,
                    self.reward_scale, self.propensity_tolerance, self.huber_delta)
        nonnegative = (self.entropy_coefficient, self.value_coefficient, self.weight_decay)
        counts = (self.epochs, self.minibatch)
        if (not 0 <= self.gamma <= 1 or not 0 <= self.lam <= 1
                or any(not math.isfinite(value) or value <= 0 for value in positive)
                or any(not math.isfinite(value) or value < 0 for value in nonnegative)
                or any(type(count) is not int or count < 1 for count in counts)
                or self.value_profile not in {"source", "raw-mse"}):
            raise ValueError("Invalid SLA MAPPO hyperparameters")


def optimizer_for(model, config):
    return torch.optim.Adam(model.parameters(), lr=config.learning_rate, eps=config.adam_epsilon,
                            weight_decay=config.weight_decay)


def batches(order, size):
    iterator = iter(order)
    while chunk := list(islice(iterator, size)):
        yield chunk


def targets(rows, legal, device):
    if any(type(row.action) is not int or not 0 <= row.action < legal.shape[1] for row in rows):
        raise ValueError("Action is outside its padded candidate batch")
    labels = torch.tensor([row.action for row in rows], device=device, dtype=torch.long)
    if not bool(legal.gather(1, labels[:, None]).all()):
        raise ValueError("Cannot train on a masked action")
    return labels


def clone_metrics(model, rows, device, minibatch):
    model.eval()
    loss, correct = 0., 0
    with torch.inference_mode():
        for batch in batches(rows, minibatch):
            inputs = collate([row.state for row in batch], model.config, device)
            logits, _ = model(*inputs)
            actions = targets(batch, inputs[-1], device)
            loss += float(F.cross_entropy(logits, actions, reduction="sum"))
            correct += int((logits.argmax(1) == actions).sum())
    return {"examples": len(rows), "cross_entropy": loss / len(rows), "accuracy": correct / len(rows)}


def clone(model, optimizer, examples, validation, config, device, epochs, rng):
    train_games = {row.game_id for row in examples}
    validation_games = {row.game_id for row in validation}
    if (not train_games or not validation_games or train_games & validation_games
            or not all(isinstance(item, str) and item for item in train_games | validation_games)
            or type(epochs) is not int or epochs < 1):
        raise ValueError("Behavior cloning needs disjoint nonempty game splits and positive epochs")
    before = clone_metrics(model, validation, device, config.minibatch)
    history = []
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(examples), generator=rng).tolist()
        for indices in batches(order, config.minibatch):
            rows = [examples[index] for index in indices]
            inputs = collate([row.state for row in rows], model.config, device)
            actions = targets(rows, inputs[-1], device)
            logits, _ = model(*inputs)
            loss = F.cross_entropy(logits, actions)
            if not bool(torch.isfinite(loss)):
                raise ValueError("Nonfinite cloning objective before optimizer update")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip, error_if_nonfinite=True)
            optimizer.step()
        history.append(clone_metrics(model, validation, device, config.minibatch))
    return {"train_games": len(train_games), "validation_games": len(validation_games),
            "train_examples": len(examples), "validation_before": before, "validation_by_epoch": history}


def advantages_for(trace, config, value_stats=(0., 1.)):
    """Use event-time GAE with independently specified bootstrap and trace boundaries.

    Each reward is already discounted within its interval by the simulator.
    A seat that dies still receives subsequent faction rewards in the interval
    ending its last decision. A nonterminal cut supplies one next-state value.
    """
    bootstrap = trace.bootstrap_value
    if (type(trace.terminal) is not bool or not math.isfinite(bootstrap)
            or trace.terminal and bootstrap != 0.):
        raise ValueError("Invalid SLA trajectory boundary")
    mean, scale = value_stats
    if not math.isfinite(mean) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid frozen critic value normalization statistics")
    carry = 0.
    following = 0. if trace.terminal else bootstrap * scale + mean
    computed = []
    for step in reversed(trace.transitions):
        if (type(step.elapsed) is not int or step.elapsed < 1 or
                any(not math.isfinite(value) for value in (step.reward, step.old_value, step.old_log_prob))
                or step.old_log_prob > 0.000001):
            raise ValueError("Invalid reward, elapsed interval or sampled behavior receipt")
        value = step.old_value * scale + mean
        delta = config.reward_scale * step.reward + config.gamma ** step.elapsed * following - value
        carry = delta + (config.gamma * config.lam) ** step.elapsed * carry
        computed.append((step, carry, carry + value))
        following = value
    return list(reversed(computed))


def flatten(rollouts, config, policy_id, value_stats=(0., 1.)):
    data, games = [], set()
    steps, raw_steps, terminal_traces, truncated_traces = 0, 0, 0, 0
    peer_inventory = {}
    all_seats = set(range(7))
    for rollout in rollouts:
        seats = set(rollout.learner_seats)
        intervals = rollout.env_steps if rollout.raw_env_steps is None else rollout.raw_env_steps
        if (not isinstance(rollout.game_id, str) or not rollout.game_id or rollout.game_id in games
                or rollout.policy_id != policy_id or len(rollout.learner_seats) != 4 or len(seats) != 4
                or not seats <= all_seats or any(type(seat) is not int for seat in seats)
                or set(rollout.traces) != seats or set(rollout.peer_labels) != all_seats - seats
                or any(not isinstance(label, str) or not label for label in rollout.peer_labels.values())
                or type(rollout.env_steps) is not int or rollout.env_steps < 1
                or type(intervals) is not int or intervals < rollout.env_steps):
            raise ValueError("SLA rollout requires four unique current-policy seats and three frozen peers")
        games.add(rollout.game_id)
        steps += rollout.env_steps
        raw_steps += intervals
        for label in rollout.peer_labels.values():
            peer_inventory[label] = peer_inventory.get(label, 0) + 1
        for seat in sorted(seats):
            trace = rollout.traces[seat]
            if sum(item.elapsed for item in trace.transitions) > intervals:
                raise ValueError("Seat trace exceeds game environment steps")
            data.extend(advantages_for(trace, config, value_stats))
            terminal_traces += trace.terminal and bool(trace.transitions)
            truncated_traces += not trace.terminal and bool(trace.transitions)
    if not data:
        raise ValueError("No actionable current-policy decisions in the rollouts")
    metrics = {"games": len(games), "environment_steps": steps, "raw_environment_steps": raw_steps,
               "learner_decisions": len(data),
               "terminal_traces": terminal_traces, "truncated_traces": truncated_traces,
               "peer_draws": peer_inventory}
    return data, metrics


def replay_error(model, data, device, minibatch):
    maximum_logp_error, maximum_value_error = 0., 0.
    with torch.inference_mode():
        for rows in batches(data, minibatch):
            transitions = [record[0] for record in rows]
            inputs = collate([item.state for item in transitions], model.config, device)
            logits, values = model(*inputs)
            if not bool(torch.isfinite(values).all()):
                raise ValueError("Nonfinite critic values in the frozen rollout replay")
            actions = targets(transitions, inputs[-1], device)
            observed = masked_distribution(logits, inputs[-1]).log_prob(actions)
            old_log = torch.tensor([item.old_log_prob for item in transitions], device=device)
            old_values = torch.tensor([item.old_value for item in transitions], device=device)
            maximum_logp_error = max(maximum_logp_error, float((observed - old_log).abs().max()))
            maximum_value_error = max(maximum_value_error, float((values - old_values).abs().max()))
    return maximum_logp_error, maximum_value_error


def update(model, optimizer, rollouts, policy_id, config, device, rng):
    normalizer = model.value_normalizer
    if (normalizer is not None) != (config.value_profile == "source"):
        raise ValueError("The learner value profile disagrees with the rollout model")
    stats = (0., 1.) if normalizer is None else tuple(float(item) for item in normalizer.stats())
    data, report = flatten(rollouts, config, policy_id, stats)
    model.eval()
    logp_error, value_error = replay_error(model, data, device, config.minibatch)
    if max(logp_error, value_error) > config.propensity_tolerance:
        raise ValueError(f"Stale or mismatched rollout tensors: logp {logp_error:.4g}, value {value_error:.4g}")
    advantage = torch.tensor([record[1] for record in data], dtype=torch.float32, device=device)
    returns = torch.tensor([record[2] for record in data], dtype=torch.float32, device=device)
    advantage_mean, advantage_std = advantage.mean(), advantage.std(unbiased=False)
    advantage = (advantage - advantage_mean) / advantage_std.clamp_min(1e-8)
    statistics = []
    # Eval mode keeps the behavior policy's same dropout-free forward path.
    # Gradients remain active throughout the learner updates.
    for _ in range(config.epochs):
        order = torch.randperm(len(data), generator=rng).tolist()
        total = torch.zeros(5, device=device)
        for indices in batches(order, config.minibatch):
            transitions = [data[index][0] for index in indices]
            inputs = collate([item.state for item in transitions], model.config, device)
            actions = targets(transitions, inputs[-1], device)
            logits, values = model(*inputs)
            distribution = masked_distribution(logits, inputs[-1])
            log_prob = distribution.log_prob(actions)
            old_log = torch.tensor([item.old_log_prob for item in transitions], device=device)
            old_value = torch.tensor([item.old_value for item in transitions], device=device)
            policy = clipped_policy_loss(log_prob, old_log, advantage[indices], config.clip).mean()
            targets_for_value = returns[indices]
            if normalizer is None:
                value = clipped_value_loss(values, old_value, targets_for_value, config.clip).mean()
            else:
                normalizer.update(targets_for_value)
                normalized = normalizer.normalize(targets_for_value)
                clipped_value = old_value + (values - old_value).clamp(-config.clip, config.clip)
                clipped_error = F.huber_loss(clipped_value, normalized, reduction="none", delta=config.huber_delta)
                full_error = F.huber_loss(values, normalized, reduction="none", delta=config.huber_delta)
                value = torch.maximum(full_error, clipped_error).mean()
            entropy = distribution.entropy().mean()
            loss = policy + config.value_coefficient * value - config.entropy_coefficient * entropy
            if not bool(torch.isfinite(loss)):
                raise ValueError("Nonfinite SLA PPO objective before optimizer update")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip,
                                                       error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                ratio = (log_prob - old_log).exp()
                clipped = ((ratio - 1).abs() > config.clip).float().mean()
                total += torch.stack((policy, value, entropy, grad_norm, clipped)) * len(indices)
        keys = ("policy_loss", "value_loss", "entropy", "preclip_grad_norm", "clip_fraction")
        statistics.append(dict(zip(keys, (total / len(data)).tolist())))
    report.update(max_behavior_logp_replay_error=logp_error, max_behavior_value_replay_error=value_error,
                  advantage_mean=float(advantage_mean), advantage_std=float(advantage_std),
                  epochs=statistics, value_profile=config.value_profile)
    if normalizer is not None:
        mean, scale = normalizer.stats()
        report["return_normalization"] = {"mean": float(mean), "std": float(scale)}
    return report


def save_checkpoint(path, model, optimizer, *, immutable=False, **metadata):
    """Write a resumable checkpoint or publish a weights-only snapshot once."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"architecture": VERSION, "model_config": asdict(model.config),
               "model": model.state_dict(), "optimizer": optimizer.state_dict() if optimizer is not None else None,
               "metadata": metadata}
    with NamedTemporaryFile(dir=path.parent, prefix="sla-checkpoint-", suffix=".pt", delete=False) as temp:
        temporary = Path(temp.name)
    try:
        torch.save(payload, temporary)
        if immutable:
            os.link(temporary, path)
        else:
            os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_checkpoint(path, device):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("architecture") != VERSION:
        raise ValueError("Checkpoint is not for this SLA architecture")
    config = dict(payload["model_config"])
    config.setdefault("value_normalization", False)
    model = SLAActorCritic(PolicyConfig(**config)).to(device)
    model.load_state_dict(payload["model"], strict=True)
    return model.eval(), payload
