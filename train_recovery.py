"""One continuous 100-epoch recovery run, initialized only from original DiT."""
import argparse
from pathlib import Path
import torch.distributed as dist
from tinyloop.data import FeatureDataset
from tinyloop.model_loading import load_dense, initialize_student
from tinyloop.architecture import read_yaml, load_architecture
from tinyloop.training import DistillationTrainer
from tinyloop.utils import setup, make_loader, rng_state, restore_rng


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='configs/official/recovery_100ep.yaml')
    p.add_argument('--architecture', default='configs/official/architecture.yaml')
    p.add_argument('--dit', default='pretrained/DiT-XL-2-256x256.pt')
    p.add_argument('--data-path', required=True)
    p.add_argument('--output', default='outputs/recovery')
    p.add_argument('--resume')
    return p.parse_args(argv)


def main(args):
    cfg = read_yaml(args.config); r = cfg['training']
    device, rank, world = setup(r['global_seed'])
    architecture = load_architecture(args.architecture)
    teacher = load_dense(args.dit)
    student = initialize_student(teacher, architecture)
    dataset = FeatureDataset(args.data_path)
    loader, sampler = make_loader(dataset, r, rank, world)
    trainer = DistillationTrainer(student, teacher, architecture, cfg, len(loader), device)
    if args.resume: trainer.restore(args.resume)
    if rank == 0:
        print(f'Architecture: {architecture.execution_plan()}', flush=True)
        print(f'{len(loader)} steps/epoch, cosine starts at {r["constant_epochs"]*len(loader)}, ends at {r["epochs"]*len(loader)}; starting step {trainer.steps}', flush=True)
    try:
        for epoch in range(trainer.epoch, r['epochs']):
            sampler.set_epoch(epoch)
            cursor = trainer.batch_in_epoch
            saved_rng = rng_state(device) if cursor else None
            for batch, (x, y) in enumerate(loader):
                if batch < cursor: continue
                if saved_rng is not None:
                    restore_rng(saved_rng, device); saved_rng = None
                terms = trainer.train_batch(x.squeeze(1), y.reshape(-1))
                trainer.epoch, trainer.batch_in_epoch = epoch, batch+1
                if rank == 0 and trainer.steps % r['log_every'] == 0:
                    print(f'step={trainer.steps} loss={terms["loss"].mean().item():.6f} lr={trainer.optimizer.param_groups[0]["lr"]:.9g}', flush=True)
            trainer.epoch, trainer.batch_in_epoch = epoch+1, 0
            if (epoch+1) % r['checkpoint_every_epochs'] == 0:
                trainer.save(Path(args.output)/'latest.pt')
        trainer.save(Path(args.output)/'final.pt')
    finally:
        trainer.close()
        if dist.is_initialized(): dist.destroy_process_group()


if __name__ == '__main__': main(parse_args())
