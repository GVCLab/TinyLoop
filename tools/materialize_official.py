"""Verify every original tensor mapping; optionally save a compact initialization."""
import argparse
from pathlib import Path
import torch
from tinyloop.model_loading import load_dense, initialize_student
from tinyloop.architecture import load_architecture
from tinyloop.utils import atomic_save


def verify_initialization(teacher, student, architecture):
    source=teacher.state_dict(); checked=0; conditions=0
    for key,value in student.state_dict().items():
        if key.startswith('loop_conditions.'):
            if not torch.equal(value,torch.zeros_like(value)): raise AssertionError(key)
            conditions+=1; continue
        original=key
        if key.startswith('blocks.'):
            _,index,suffix=key.split('.',2)
            original=f'blocks.{architecture.original_layer_ids[int(index)]}.{suffix}'
        if not torch.equal(value,source[original]): raise AssertionError(f'{key} != {original}')
        if value.data_ptr()==source[original].data_ptr(): raise AssertionError('Student aliases frozen teacher storage')
        checked+=1
    student.load_state_dict(student.state_dict(),strict=True)
    return {'copied_tensors':checked,'zero_condition_vectors':conditions,
            'unique_blocks':len(student.blocks),'total_executions':sum(architecture.executions_for(i) for i in architecture.original_layer_ids),
            'parameters':sum(p.numel() for p in student.parameters())}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dit',default='pretrained/DiT-XL-2-256x256.pt')
    p.add_argument('--architecture',default='configs/official/architecture.yaml')
    p.add_argument('--output',help='Optional compact initialization checkpoint; training does not require it')
    p.add_argument('--check-only',action='store_true')
    a=p.parse_args()
    if a.output and a.check_only: p.error('Choose --output or --check-only')
    architecture=load_architecture(a.architecture)
    teacher=load_dense(a.dit); student=initialize_student(teacher,architecture)
    print('PASS',verify_initialization(teacher,student,architecture))
    if a.output: atomic_save({'model':student.state_dict(),'architecture':architecture.metadata(),'phase':'initialization'},Path(a.output))


if __name__=='__main__': main()
