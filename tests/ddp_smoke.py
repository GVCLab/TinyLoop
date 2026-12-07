"""Two-process CPU smoke for synchronized gradients, EMA and per-rank resume."""
import argparse
from copy import deepcopy
from pathlib import Path
import torch
import torch.distributed as dist
from tests.test_core import tiny_teacher,tiny_arch,recovery_config
from tinyloop.model_loading import initialize_student
from tinyloop.training import DistillationTrainer
from tinyloop.utils import setup


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--output',required=True); args=parser.parse_args()
    device,rank,world=setup(0,'cpu'); assert world==2
    teacher=tiny_teacher(); arch=tiny_arch(); student=initialize_student(teacher,arch)
    cfg=recovery_config(); trainer=DistillationTrainer(student,teacher,arch,cfg,2,device)
    torch.manual_seed(100+rank)
    x=torch.randn(2,4,4,4); y=torch.tensor([1,2])
    trainer.train_batch(x,y); trainer.batch_in_epoch=1
    parameter=next(trainer.raw_model.parameters()).detach().clone()
    gathered=[torch.zeros_like(parameter) for _ in range(world)]; dist.all_gather(gathered,parameter)
    assert torch.equal(gathered[0],gathered[1])
    path=Path(args.output)/'ddp.pt'; trainer.save(path)
    expected_loss=trainer.train_batch(x,y)['loss']; expected=deepcopy(student.state_dict())
    trainer.restore(path); actual_loss=trainer.train_batch(x,y)['loss']
    torch.testing.assert_close(expected_loss,actual_loss,rtol=0,atol=0)
    for name,value in student.state_dict().items(): torch.testing.assert_close(value,expected[name],rtol=0,atol=0)
    if rank==0:
        state=torch.load(path,map_location='cpu',weights_only=False)
        assert len(state['rng_by_rank'])==2 and not torch.equal(state['rng_by_rank'][0]['torch'],state['rng_by_rank'][1]['torch'])
        print('PASS two-process Gloo: synchronized weights, per-rank RNG checkpoint and exact next-update resume',flush=True)
    trainer.close(); dist.destroy_process_group()


if __name__=='__main__': main()
