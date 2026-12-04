"""The acting-seat embedding attention policy described in SLA Appendix C.1."""

from dataclasses import dataclass
import math

import torch
from torch import nn

from .vendor.event_ppo import masked_distribution


VERSION = "sla-appendix-c-slate-v1"
PLAYER_WIDTH = 246
TEXT_WIDTH = 1536


@dataclass(frozen=True)
class SLAInput:
    player: object
    observation: object
    candidates: object
    legal: object = None


@dataclass(frozen=True)
class PolicyConfig:
    player_width: int = PLAYER_WIDTH
    embedding_width: int = TEXT_WIDTH
    width: int = TEXT_WIDTH
    heads: int = 12
    blocks: int = 2
    value_normalization: bool = True

    def __post_init__(self):
        values = (self.player_width, self.embedding_width, self.width, self.heads, self.blocks)
        if (any(type(value) is not int or value <= 0 for value in values) or self.width % self.heads
                or type(self.value_normalization) is not bool):
            raise ValueError("Invalid SLA model dimensions")


def collate(states, config, device):
    """Pad only the candidate axis and keep the matching action mask."""
    if not states:
        raise ValueError("Cannot assemble an empty SLA batch")
    players, observations, candidates, masks = [], [], [], []
    for state in states:
        player = torch.as_tensor(state.player, dtype=torch.float32)
        observation = torch.as_tensor(state.observation, dtype=torch.float32)
        slate = torch.as_tensor(state.candidates, dtype=torch.float32)
        if (player.shape != (config.player_width,) or observation.shape != (config.embedding_width,)
                or slate.ndim != 2 or slate.shape[1] != config.embedding_width or not slate.shape[0]):
            raise ValueError("Unexpected player, observation or candidate dimensions")
        mask = (torch.ones(slate.shape[0], dtype=torch.bool, device=slate.device) if state.legal is None
                else torch.as_tensor(state.legal, device=slate.device))
        if mask.dtype != torch.bool or mask.shape != (slate.shape[0],) or not bool(mask.any()):
            raise ValueError("Expected a bool legal mask with a selectable candidate")
        if any(not bool(torch.isfinite(item).all()) for item in (player, observation, slate[mask])):
            raise ValueError("Nonfinite active SLA input")
        players.append(player.to(device))
        observations.append(observation.to(device))
        candidates.append(slate.masked_fill(~mask[:, None], 0.).to(device))
        masks.append(mask.to(device))
    return (torch.stack(players), torch.stack(observations),
            nn.utils.rnn.pad_sequence(candidates, batch_first=True),
            nn.utils.rnn.pad_sequence(masks, batch_first=True, padding_value=False))


class ValueNorm(nn.Module):
    """Debiased exponential scalar moments per the source ValueNorm profile."""

    def __init__(self):
        super().__init__()
        for name in ("weighted_mean", "weighted_second_moment", "weight"):
            self.register_buffer(name, torch.zeros(()))

    def stats(self):
        weight = self.weight.clamp_min(1e-5)
        mean = self.weighted_mean / weight
        variance = self.weighted_second_moment / weight - mean.square()
        return mean, variance.clamp_min(.01).sqrt()

    @torch.no_grad()
    def update(self, returns):
        # Source beta=.99999 weights each minibatch equally.
        increment = 1. - .99999
        self.weighted_mean.lerp_(returns.mean(), increment)
        self.weighted_second_moment.lerp_(returns.square().mean(), increment)
        self.weight.lerp_(torch.ones_like(self.weight), increment)

    def normalize(self, returns):
        mean, scale = self.stats()
        return (returns - mean) / scale


class SLAActorCritic(nn.Module):
    """Shared two-state-token encoder with scaled-dot actor and linear critic."""

    def __init__(self, config=None):
        super().__init__()
        self.config = PolicyConfig() if config is None else config
        config = self.config
        width = config.width
        self.player = nn.Sequential(nn.Linear(config.player_width, width), nn.GELU(),
                                    nn.Linear(width, width), nn.GELU(),
                                    nn.Linear(width, width))
        self.text = nn.Identity() if width == config.embedding_width else nn.Linear(config.embedding_width, width)
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(d_model=width, nhead=config.heads, dim_feedforward=width,
                                       dropout=0., activation="gelu", batch_first=True)
            for _ in range(config.blocks)
        )
        self.value = nn.Linear(width, 1)
        self.value_normalizer = ValueNorm() if config.value_normalization else None

    def forward(self, players, observations, candidates, legal):
        player_slot = self.player(players).unsqueeze(1)
        language_slots = self.text(torch.cat((observations.unsqueeze(1), candidates), dim=1))
        slots = torch.cat((player_slot, language_slots), dim=1)
        mask = torch.cat((torch.ones_like(slots[:, :2, 0], dtype=torch.bool), legal), dim=1)
        for block in self.blocks:
            slots = block(slots, src_key_padding_mask=~mask)
            slots = slots.masked_fill(~mask.unsqueeze(-1), 0.)
        state = slots[:, :2].mean(1)
        logits = (state[:, None] * slots[:, 2:]).sum(-1) / math.sqrt(self.config.width)
        return logits.masked_fill(~legal, float("-inf")), self.value(state).squeeze(-1)


@dataclass(frozen=True)
class ActionSelection:
    action: int
    log_prob: float
    value: float


def act_many(model, states, device, generator=None, greedy=False):
    with torch.inference_mode():
        inputs = collate(states, model.config, device)
        logits, values = model(*inputs)
        distribution = masked_distribution(logits, inputs[-1])
        actions = logits.argmax(dim=-1) if greedy else torch.multinomial(
            distribution.probs, 1, generator=generator).squeeze(-1)
        logp = distribution.log_prob(actions)
        if not bool(torch.isfinite(values).all()):
            raise ValueError("Nonfinite SLA critic output")
        selected = zip(actions.tolist(), logp.tolist(), values.tolist())
        return [ActionSelection(*row) for row in selected]


def act(model, state, device, generator=None, greedy=False):
    return act_many(model, [state], device, generator=generator, greedy=greedy)[0]
