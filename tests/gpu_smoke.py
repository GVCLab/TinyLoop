"""Bounded, full-size recovery smoke on CUDA/NCCL with local pretrained assets."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
import torch.nn.functional as F

from tinyloop.architecture import load_architecture, read_yaml
from tinyloop.data import FeatureDataset
from tinyloop.diffusion import create_diffusion
from tinyloop.model_loading import load_dense, initialize_student
from sample import sample_batch, pack_samples
from tools.materialize_official import verify_initialization
from tinyloop.training import DistillationTrainer
from tinyloop.utils import setup, make_loader


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dit', required=True)
    parser.add_argument('--data-path', required=True, help='Small cache using the standard paired-latent schema')
    parser.add_argument('--vae-path', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--architecture', default='configs/official/architecture.yaml')
    parser.add_argument('--config', default='configs/official/recovery_100ep.yaml')
    return parser.parse_args(argv)


def main(args):
    device, rank, world = setup(2026)
    if world < 2 or dist.get_backend() != 'nccl':
        raise RuntimeError('Launch with torchrun on at least two CUDA devices')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    report = {'status': 'RUNNING', 'torch': str(torch.__version__), 'cuda': torch.version.cuda,
              'gpu': torch.cuda.get_device_name(device), 'world_size': world, 'backend': dist.get_backend()}
    if rank == 0:
        print(json.dumps(report), flush=True)
    architecture = load_architecture(args.architecture)
    teacher = load_dense(args.dit)
    student = initialize_student(teacher, architecture)
    report['initialization'] = verify_initialization(teacher, student, architecture)
    recipe = deepcopy(read_yaml(args.config))
    # Only batch size/workers change; keep the full architecture, loss and 100-epoch LR recipe.
    recipe['training'].update(global_batch_size=world, num_workers=0)
    loader, _ = make_loader(FeatureDataset(args.data_path, flip=0), recipe['training'], rank, world)
    x, y = next(iter(loader)); x, y = x.squeeze(1), y.reshape(-1)
    trainer = DistillationTrainer(student, teacher, architecture, recipe, 5004, device)
    checkpoint = output/'resume.pt'
    seen_attention_dtypes = set()
    sdpa = F.scaled_dot_product_attention
    def observe_sdpa(q, k, v, *pos, **kwargs):
        seen_attention_dtypes.add(str(q.dtype))
        return sdpa(q, k, v, *pos, **kwargs)
    try:
        with patch.object(F, 'scaled_dot_product_attention', observe_sdpa):
            first = trainer.train_batch(x, y)
        trainer.batch_in_epoch = 1
        if not {'torch.bfloat16', 'torch.float64'} <= seen_attention_dtypes:
            raise AssertionError(f'Missing BF16/FP64 attention execution: {seen_attention_dtypes}')
        assert all(parameter.grad is None for parameter in teacher.parameters())
        assert all(torch.isfinite(parameter.grad).all() for parameter in student.parameters() if parameter.grad is not None)
        torch.testing.assert_close(first['loss'], .1*first['gt']+.9*first['kd_loss']+.01*first['feat_loss'])
        # Compare a trainable block across ranks, rather than the frozen positional embedding.
        weight = student.blocks[0].attn.qkv.weight.detach().clone()
        synchronized = weight.clone(); dist.broadcast(synchronized, src=0)
        torch.testing.assert_close(weight, synchronized, rtol=0, atol=0)
        del weight, synchronized
        trainer.save(checkpoint)
        if rank == 0: print('PASS full-size BF16/FP64 update, frozen teacher, EMA checkpoint and NCCL synchronization', flush=True)
        expected_loss = trainer.train_batch(x, y)['loss'].cpu()
        expected = {key: value.detach().cpu().clone() for key, value in student.state_dict().items()}
        expected_ema = {key: value.detach().cpu().clone() for key, value in trainer.ema.state_dict().items()}
        trainer.restore(checkpoint)
        actual_loss = trainer.train_batch(x, y)['loss'].cpu()
        torch.testing.assert_close(actual_loss, expected_loss, rtol=1e-5, atol=1e-6)
        max_error = 0.
        for key, value in student.state_dict().items():
            actual = value.detach().cpu()
            torch.testing.assert_close(actual, expected[key], rtol=1e-5, atol=1e-6)
            max_error = max(max_error, float((actual-expected[key]).abs().max()))
        for key, value in trainer.ema.state_dict().items():
            torch.testing.assert_close(value.detach().cpu(), expected_ema[key], rtol=1e-5, atol=1e-6)
        del expected, expected_ema
        assert trainer.steps == trainer.scheduler.last_epoch == 2
        assert all(state['step'].item() == 2 for state in trainer.optimizer.state.values())
        report.update(attention_dtypes=sorted(seen_attention_dtypes), train_updates_executed=3,
                      completed_updates_after_resume=trainer.steps, resume_max_parameter_error=max_error,
                      loss=float(actual_loss.mean()), peak_gpu_memory_gib=torch.cuda.max_memory_allocated(device)/2**30)
        if rank == 0:
            print('PASS recovery checkpoint resume and uninterrupted next-update comparison', flush=True)
            from diffusers import AutoencoderKL
            vae = AutoencoderKL.from_pretrained(args.vae_path, local_files_only=True).to(device).eval()
            images = sample_batch(trainer.ema, vae, create_diffusion('250'), 2, device=device)
            assert images.shape == (2,256,256,3) and images.dtype == np.uint8
            for i, image in enumerate(images): Image.fromarray(image).save(output/f'{i:06d}.png')
            pack_samples(output, 2, output/'samples.npz')
            with np.load(output/'samples.npz') as packed: np.testing.assert_array_equal(packed['arr_0'], images)
            report.update(status='PASS', sampling={'weights':'ema','steps':250,'cfg_scale':1.5,'images':2,'resolution':256})
            (output/'result.json').write_text(json.dumps(report, indent=2)+'\n')
            print('PASS real EMA DDPM250/CFG1.5 sampling, VAE decoding and NPZ packing', flush=True)
            print(json.dumps(report), flush=True)
        dist.barrier()
        if rank == 0: checkpoint.unlink()
    finally:
        trainer.close()
        dist.destroy_process_group()


if __name__ == '__main__': main(parse_args())
