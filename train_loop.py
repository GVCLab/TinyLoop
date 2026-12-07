"""One-epoch ordered Hard-Concrete search with best/model calibration export."""
import argparse
from dataclasses import dataclass
from pathlib import Path
import torch.distributed as dist
from tinyloop.data import FeatureDataset
from tinyloop.loop_search import HardConcreteConfig, configure_search_model
from tinyloop.loop_search_selection import CalibrationPlan, BestArchitectureTracker, evaluate_architecture, export_best_architecture
from tinyloop.model_loading import load_dense, initialize_student
from tinyloop.architecture import read_yaml, load_architecture
from tinyloop.training import DistillationTrainer
from tinyloop.utils import setup, make_loader, rng_state, restore_rng


@dataclass(frozen=True)
class SelectionConfig:
    metric: str
    every_epochs: int
    eval_batches: int
    batch_size: int
    seed: int
    kd_loss_weight: float
    feature_kd_weight: float


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/official/loop.yaml')
    p.add_argument('--architecture',default='outputs/prune/architecture.yaml')
    p.add_argument('--dit',default='pretrained/DiT-XL-2-256x256.pt')
    p.add_argument('--data-path',required=True)
    p.add_argument('--output',default='outputs/loop')
    p.add_argument('--resume')
    return p.parse_args(argv)


def main(args):
    cfg=read_yaml(args.config); r=cfg['training']; s=cfg['loop_search']
    device,rank,world=setup(r['global_seed'])
    topology=load_architecture(args.architecture)
    if topology.enabled or topology.execution_counts: raise ValueError('Expected pruning-only Prune architecture')
    teacher=load_dense(args.dit); student=initialize_student(teacher,topology)
    configure_search_model(student,topology,max_loop_count=s['max_loop_count'],
        hard_concrete=HardConcreteConfig(**s['hard_concrete']),condition_enabled=s['condition_enabled'])
    loader,sampler=make_loader(FeatureDataset(args.data_path),r,rank,world)
    trainer=DistillationTrainer(student,teacher,topology,cfg,len(loader),device,search=True)
    selection=SelectionConfig(**s['selection'])
    if selection.kd_loss_weight != cfg['output_kd_weight'] or selection.feature_kd_weight != cfg['feature_kd']['weight']:
        raise ValueError('Official calibration and training use the same fixed objective weights')
    calibration=CalibrationPlan(FeatureDataset(args.data_path,flip=0),selection,trainer.diffusion.num_timesteps)
    best=BestArchitectureTracker()
    if args.resume:
        extra=trainer.restore(args.resume)
        if extra['calibration']!=calibration.metadata: raise ValueError('Calibration subset changed on resume')
        best.load_state_dict(extra['best'])
    try:
        for epoch in range(trainer.epoch,r['epochs']):
            sampler.set_epoch(epoch); cursor=trainer.batch_in_epoch
            saved=rng_state(device) if cursor else None
            for batch,(x,y) in enumerate(loader):
                if batch<cursor: continue
                if saved is not None: restore_rng(saved,device); saved=None
                terms=trainer.train_batch(x.squeeze(1),y.reshape(-1))
                trainer.epoch,trainer.batch_in_epoch=epoch,batch+1
                if rank==0 and trainer.steps%r['log_every']==0:
                    print(f'step={trainer.steps} loss={terms["loss"].mean().item():.6f}',flush=True)
            trainer.epoch,trainer.batch_in_epoch=epoch+1,0
            # Every rank scores its synchronized model on the same deterministic subset.
            score=evaluate_architecture(trainer.raw_model,calibration,
                lambda x,t,y,noise: trainer.loss(x,t,y,noise,selection=True))
            best.consider(score,trainer.raw_model,epoch=epoch+1,step=trainer.steps)
            trainer.save(Path(args.output)/'latest.pt',extra={'best':best.state_dict(),'calibration':calibration.metadata})
        if rank==0:
            result=export_best_architecture(Path(args.output)/'architecture.yaml',topology,best,
                max_loop_count=s['max_loop_count'],condition_enabled=s['condition_enabled'],
                metadata={'calibration':calibration.metadata})
            official=load_architecture('configs/official/architecture.yaml')
            print(f'Selected best/model architecture: {result["summary"]}',flush=True)
            print(f'Fixed official execution plan: {official.execution_plan()}',flush=True)
            print(f'Searched execution plan: {load_architecture(Path(args.output)/"architecture.yaml").execution_plan()}',flush=True)
    finally:
        trainer.close()
        if dist.is_initialized(): dist.destroy_process_group()


if __name__=='__main__': main(parse_args())
