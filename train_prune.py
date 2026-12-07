"""Reference TinyFusion 1:2 straight-through Gumbel selection, one epoch."""
import argparse
from copy import deepcopy
from pathlib import Path
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import yaml
from tinyloop.data import FeatureDataset
from tinyloop.diffusion import create_diffusion
from tinyloop.lora_utils import convert_to_lora_model, lora_adapter_parameters
from tinyloop.pruning_model import DiT_XL_1_2
from tinyloop.architecture import read_yaml, _config_from_raw
from tinyloop.utils import setup, make_loader, update_ema, atomic_save


def selected_ids(model):
    selected, offset = [], 0
    for gate, options in zip(model.gumbel_gates, model.options):
        selected.extend((options[int(gate.argmax(1))].nonzero().reshape(-1)+offset).tolist())
        offset += options.shape[1]
    return selected


def export_architecture(model, path):
    ids = selected_ids(model)
    raw = {'prune': {'original_layer_ids':ids, 'groups':[list(range(i,i+2)) for i in range(0,len(model.blocks),2)]},
           'loop':{'enabled':False,'layers':{},'condition':{'enabled':False,'init':'zero'}},
           'selection':{'weights_source':'ema','method':'argmax_gumbel_logits'}}
    _config_from_raw(raw)
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(yaml.safe_dump(raw, sort_keys=False))
    return raw


def prepare_search_model(model, state, lora):
    result = model.load_state_dict(state, strict=False)
    expected = {f'gumbel_gates.{i}' for i in range(len(model.gumbel_gates))}
    if set(result.missing_keys) != expected or result.unexpected_keys:
        raise ValueError('Original dense DiT checkpoint is incompatible with pruning model')
    convert_to_lora_model(model, lora['rank'], lora['alpha'], exclude=lora['exclude'])
    adapters = lora_adapter_parameters(model)
    gates = list(model.gumbel_gates)
    trainable = {id(p) for p in adapters+gates}
    for p in model.parameters(): p.requires_grad_(id(p) in trainable)
    return adapters, gates


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/official/prune.yaml')
    p.add_argument('--dit',default='pretrained/DiT-XL-2-256x256.pt')
    p.add_argument('--data-path',required=True)
    p.add_argument('--output',default='outputs/prune')
    return p.parse_args(argv)


def main(args):
    cfg=read_yaml(args.config); r=cfg['training']; selection=cfg['selection']
    device,rank,world=setup(r['global_seed'])
    model=DiT_XL_1_2(input_size=32,num_classes=1000)
    state=torch.load(args.dit,map_location='cpu',weights_only=True,mmap=True)
    adapters,gates=prepare_search_model(model,state,cfg['lora']); del state
    model=model.to(device)
    # Bind optimizer references after moving parameters to their training device.
    adapters,gates=lora_adapter_parameters(model),list(model.gumbel_gates)
    opt=torch.optim.AdamW([{'params':adapters,'lr':r['learning_rate']},
                          {'params':gates,'lr':r['architecture_lr']}],
                         betas=tuple(r['betas']),eps=r['epsilon'],weight_decay=r['weight_decay'])
    wrapped=DDP(model,device_ids=[device.index]) if dist.is_initialized() else model
    ema=deepcopy(model).eval().requires_grad_(False)
    loader,sampler=make_loader(FeatureDataset(args.data_path),r,rank,world)
    diffusion=create_diffusion(''); steps=0; total=r['epochs']*len(loader)
    model.train()
    for epoch in range(r['epochs']):
        sampler.set_epoch(epoch)
        for x,y in loader:
            progress=steps/max(total-1,1)
            model.tau=selection['tau'][0]+progress*(selection['tau'][1]-selection['tau'][0])
            model.scaling=selection['scaling'][0]+progress*(selection['scaling'][1]-selection['scaling'][0])
            x,y=x.squeeze(1).to(device),y.reshape(-1).to(device)
            t=torch.randint(diffusion.num_timesteps,(len(x),),device=device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type,dtype=torch.bfloat16):
                loss=diffusion.training_losses(wrapped,x,t,{'y':y})['loss'].mean()
            loss.backward()
            if not loss.isnan().any():
                torch.nn.utils.clip_grad_norm_(model.parameters(),r['grad_clip_norm'])
                opt.step()
            update_ema(ema,model,r['ema_decay']); steps+=1
            if rank==0 and steps%r['log_every']==0:
                print(f'step={steps}/{total} loss={loss.item():.6f} tau={model.tau:.6g}',flush=True)
    if rank==0:
        export_architecture(ema,Path(args.output)/'architecture.yaml')
        atomic_save({'model':model.state_dict(),'ema':ema.state_dict(),'optimizer':opt.state_dict(),
                     'train_steps':steps,'config':cfg},Path(args.output)/'search.pt')
        print(f'EMA retained original IDs: {selected_ids(ema)}',flush=True)
    if dist.is_initialized(): dist.destroy_process_group()


if __name__=='__main__': main(parse_args())
