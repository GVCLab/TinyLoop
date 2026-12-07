"""Deterministic training-data scoring and architecture-only Recovery export."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile

import numpy as np
import torch
import yaml

from tinyloop.utils import deterministic_execution


def atomic_write(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f'.{path.name}.', dir=path.parent)
    os.close(fd)
    try:
        writer(temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class CalibrationPlan:
    """Replay a fixed view, subset, timesteps and noise without a huge cache.

    Dataset items use FeatureDataset's [1,C,H,W] latent / [1] label contract.
    A requested subset larger than the dataset uses all available samples;
    metadata records the actual sample count. Full-data mode streams batches.
    """
    def __init__(self, dataset, selection, num_timesteps):
        if len(dataset) == 0:
            raise ValueError('Calibration dataset must not be empty')
        if getattr(dataset, 'flip', 0) != 0:
            raise ValueError('Calibration requires a fixed latent view (flip=0)')
        self.dataset, self.selection, self.num_timesteps = dataset, selection, num_timesteps
        size = len(dataset) if selection.eval_batches is None else min(
            len(dataset), selection.eval_batches * selection.batch_size)
        self.indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(selection.seed))[:size].tolist()
        names = {'features': getattr(dataset, 'features', None), 'labels': getattr(dataset, 'labels', None),
                 'length': len(dataset)}
        self.metadata = {'selection': asdict(selection), 'sample_indices': self.indices,
            'num_samples': size, 'dataset_length': len(dataset), 'num_timesteps': num_timesteps,
            'dataset_manifest_sha256': hashlib.sha256(json.dumps(names, sort_keys=True).encode()).hexdigest(),
            'latent_view': 0, 'class_dropout': False, 'precision': 'fp32',
            'timestep_seed': selection.seed + 1, 'noise_seed': selection.seed + 2}

    def batches(self):
        timestep_rng = torch.Generator().manual_seed(self.selection.seed + 1)
        noise_rng = torch.Generator().manual_seed(self.selection.seed + 2)
        for start in range(0, len(self.indices), self.selection.batch_size):
            items = [self.dataset[i] for i in self.indices[start:start + self.selection.batch_size]]
            x = torch.stack([item[0] for item in items]).squeeze(1).float()
            y = torch.stack([item[1] for item in items]).reshape(-1).long()
            if x.ndim != 4 or y.shape != (len(x),) or not torch.isfinite(x).all():
                raise ValueError('Invalid encoded calibration latents/labels')
            t = torch.randint(self.num_timesteps, (len(x),), generator=timestep_rng)
            noise = torch.stack([torch.randn(sample.shape, generator=noise_rng) for sample in x])
            yield x, t, y, noise


@torch.no_grad()
def evaluate_architecture(model, calibration, objective):
    """Score the current weights with integer loops, restoring process state."""
    device = next(model.parameters()).device
    modes = [(module, module.training) for module in model.modules()]
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
    try:
        with torch.random.fork_rng(devices=devices), deterministic_execution():
            model.eval()
            total, count = 0., 0
            for x, t, y, noise in calibration.batches():
                loss = objective(x.to(device), t.to(device), y.to(device), noise.to(device))['loss']
                if not torch.isfinite(loss).all():
                    raise ValueError('Non-finite deterministic architecture-selection loss')
                total += loss.double().mean().item() * len(x)
                count += len(x)
            return total / count
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        for module, training in modes:
            module.training = training


class BestArchitectureTracker:
    def __init__(self):
        self.best = None

    def consider(self, loss, model, *, epoch, step, checkpoint_path=None):
        if not math.isfinite(loss):
            raise ValueError('Best architecture requires a finite loss')
        if self.best is not None and loss >= self.best['loss']:
            return False
        architecture = model.loop_search_architecture
        self.best = {'loss': float(loss), 'epoch': int(epoch), 'step': int(step),
            'selected_loop_counts': architecture.deterministic_counts(),
            'logits': None if architecture.logits is None else architecture.logits.detach().cpu().tolist(),
            'hard_concrete': asdict(architecture.hard_concrete), 'weights_source': 'model'}
        if checkpoint_path is not None:
            self.best['checkpoint_path'] = Path(checkpoint_path).name
        return True

    def state_dict(self):
        return deepcopy(self.best)

    def load_state_dict(self, state):
        if state is not None and not math.isfinite(state['loss']):
            raise ValueError('Saved best architecture loss is non-finite')
        self.best = deepcopy(state)


def export_best_architecture(path, topology, tracker, *, max_loop_count, condition_enabled, metadata=None):
    if tracker.best is None:
        raise ValueError('No calibrated architecture is available')
    result = tracker.state_dict()
    counts = result['selected_loop_counts']
    if set(counts) != set(topology.original_layer_ids):
        raise ValueError('Search topology changed')
    raw = {'attention_precision': 'fp64',
           'prune': {'original_layer_ids': list(topology.original_layer_ids),
                      'groups': [list(g) for g in topology.pruning_groups]},
           'loop': {'enabled': any(v > 1 for v in counts.values()), 'layers': counts,
                    'condition': {'enabled': condition_enabled, 'init': 'zero'}},
           'summary': {'unique_blocks': len(counts), 'total_executions': sum(counts.values())},
           'loop_search_result': {**(metadata or {}), **result, 'max_loop_count': max_loop_count}}
    from tinyloop.architecture import _config_from_raw
    _config_from_raw(raw)
    atomic_write(path, lambda name: Path(name).write_text(yaml.safe_dump(raw, sort_keys=False)))
    return raw
