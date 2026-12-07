"""Shared process, EMA and checkpoint utilities; no tracking-service dependency."""
from contextlib import contextmanager
from pathlib import Path
import os
import random
import tempfile
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler


@torch.no_grad()
def update_ema(ema, model, decay):
    parameters = dict(model.named_parameters())
    for name, target in ema.named_parameters():
        target.mul_(decay).add_(parameters[name], alpha=1-decay)


def setup(seed, device='cuda'):
    rank, world = int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1))
    if device == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is required for the official recipe; use CPU only for reduced tests')
        device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', 0)))
        torch.cuda.set_device(device)
    else:
        device = torch.device(device)
    if world > 1:
        dist.init_process_group('nccl' if device.type == 'cuda' else 'gloo')
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    seed = seed*world + rank
    torch.manual_seed(seed); np.random.seed(seed % 2**32); random.seed(seed)
    return device, rank, world


def make_loader(dataset, config, rank, world):
    if config['global_batch_size'] % world:
        raise ValueError('Global batch size must divide world size')
    sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True, seed=config['global_seed'])
    loader = DataLoader(dataset, batch_size=config['global_batch_size']//world, sampler=sampler,
        num_workers=config['num_workers'], pin_memory=True, drop_last=True)
    if not len(loader):
        raise ValueError('Dataset is smaller than one global batch')
    return loader, sampler


def atomic_save(payload, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix='.'+path.name)
    os.close(fd)
    try:
        torch.save(payload, temp)
        os.replace(temp, path)
    finally:
        if os.path.exists(temp): os.unlink(temp)


def rng_state(device):
    return {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state(device) if device.type == 'cuda' else None}


def restore_rng(state, device):
    random.setstate(state['python']); np.random.set_state(state['numpy']); torch.set_rng_state(state['torch'])
    if device.type == 'cuda': torch.cuda.set_rng_state(state['cuda'], device)


def clear_features(*models):
    for model in models:
        if model is None: continue
        for block in model.blocks:
            for name in ('_loop_final_feature', '_group_end_feature'):
                if hasattr(block, name): delattr(block, name)


@contextmanager
def deterministic_execution():
    enabled, warn = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    matmul, cudnn, benchmark = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark
    workspace = os.environ.get('CUBLAS_WORKSPACE_CONFIG')
    try:
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn)
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark = matmul, cudnn, benchmark
        if workspace is None: os.environ.pop('CUBLAS_WORKSPACE_CONFIG', None)
        else: os.environ['CUBLAS_WORKSPACE_CONFIG'] = workspace
