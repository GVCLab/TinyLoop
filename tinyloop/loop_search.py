"""Loop search: fresh ordered continuations on an immutable pruning topology.

Hard gates save no candidate FLOPs during differentiable training.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import math
from numbers import Integral

import torch
from torch import nn


@dataclass(frozen=True)
class HardConcreteConfig:
    temperature: float = 2 / 3
    gamma: float = -.1
    zeta: float = 1.1
    threshold: float = .5
    eps: float = 1e-6
    init_logit: float = .5

    def __post_init__(self):
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
               for v in asdict(self).values()):
            raise ValueError('Hard-Concrete settings must be finite numbers')
        if not (self.temperature > 0 and self.gamma < 0 and self.zeta > 1
                and 0 < self.threshold < 1 and 0 < self.eps < .5):
            raise ValueError('Invalid Hard-Concrete temperature/stretch/threshold/eps')


class OrderedLoopArchitecture(nn.Module):
    def __init__(self, original_layer_ids, max_loop_count, hard_concrete=None):
        super().__init__()
        ids = tuple(original_layer_ids)
        if (not ids or any(isinstance(i, bool) or not isinstance(i, Integral) or i < 0 for i in ids)
                or len(set(ids)) != len(ids)):
            raise ValueError('Candidates must be unique non-negative retained original layer IDs')
        if isinstance(max_loop_count, bool) or not isinstance(max_loop_count, Integral) or max_loop_count < 1:
            raise ValueError('max_loop_count must be a positive integer')
        self.original_layer_ids = ids
        self.max_loop_count = int(max_loop_count)
        self.hard_concrete = hard_concrete or HardConcreteConfig()
        self.register_buffer('_ones', torch.ones(len(ids), 1), persistent=False)
        logits = None
        if max_loop_count > 1:
            logits = nn.Parameter(torch.full((len(ids), max_loop_count - 1), float(self.hard_concrete.init_logit)))
        self.register_parameter('logits', logits)

    def _soft_continuations(self, logistic_noise):
        cfg = self.hard_concrete
        s = torch.sigmoid((self.logits.float() + logistic_noise) / cfg.temperature)
        return (s * (cfg.zeta - cfg.gamma) + cfg.gamma).clamp(0, 1)

    def sample_execution_gates(self, uniform_noise=None):
        if self.logits is None:
            gates = self._ones
        else:
            with torch.autocast(device_type=self.logits.device.type, enabled=False):
                noise = torch.rand_like(self.logits) if uniform_noise is None else uniform_noise.to(self.logits)
                if noise.shape != self.logits.shape:
                    raise ValueError('Continuation noise shape differs from architecture logits')
                eps = self.hard_concrete.eps
                u = eps + (1 - 2 * eps) * noise
                soft = self._soft_continuations(torch.log(u) - torch.log1p(-u))
                hard = (soft >= self.hard_concrete.threshold).to(soft.dtype)
                continuation = (hard - soft).detach() + soft
                gates = torch.cat((self._ones, continuation.cumprod(-1)), dim=-1)
        return gates

    @torch.no_grad()
    def deterministic_counts(self):
        if self.logits is None:
            return dict.fromkeys(self.original_layer_ids, 1)
        if not torch.isfinite(self.logits).all():
            raise ValueError('Cannot export non-finite continuation logits')
        soft = self._soft_continuations(0.)
        continuation = (soft >= self.hard_concrete.threshold).long()
        counts = 1 + continuation.cumprod(-1).sum(-1)
        return dict(zip(self.original_layer_ids, counts.cpu().tolist()))


def configure_search_model(model, topology, *, max_loop_count=4, hard_concrete=None,
                           condition_enabled=True):
    """Attach fresh conditions and ordered continuation gates to retained blocks."""
    from tinyloop.architecture import LoopConfig
    if topology.enabled or topology.execution_counts:
        raise ValueError('Loop search requires a pruning-only topology')
    architecture = OrderedLoopArchitecture(topology.original_layer_ids, max_loop_count, hard_concrete)
    config = LoopConfig(topology.original_layer_ids, enabled=max_loop_count > 1,
        execution_counts=tuple((i, max_loop_count) for i in topology.original_layer_ids),
        condition_enabled=condition_enabled and max_loop_count > 1, pruning_groups=topology.pruning_groups)
    model.configure_loop(config)
    model.loop_search_architecture = architecture
    return model


def build_search_optimizer(model, learning_rate, architecture_lr, weight_decay):
    architecture = list(model.loop_search_architecture.parameters())
    arch_ids = {id(p) for p in architecture}
    weights = [p for p in model.parameters() if p.requires_grad and id(p) not in arch_ids]
    groups = [{'params': weights, 'lr': learning_rate, 'weight_decay': weight_decay}]
    if architecture:
        # No implicit loop-count regularization through architecture weight decay.
        groups.append({'params': architecture, 'lr': architecture_lr, 'weight_decay': 0.})
    return torch.optim.AdamW(groups)
