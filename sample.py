"""Distributed EMA DDPM sampling with numerical-ID packing and a run manifest."""
import argparse
import json
import math
from pathlib import Path
import zipfile
import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
from tinyloop.diffusion import create_diffusion
from tinyloop.models import DiT
from tinyloop.architecture import load_architecture
from tinyloop.utils import setup


def pack_samples(directory, count, output):
    """Stream exact IDs 0..N-1 into an ADM-compatible arr_0 NPZ without 10GB RAM."""
    directory, output = Path(directory), Path(output)
    first = np.asarray(Image.open(directory/'000000.png').convert('RGB'), dtype=np.uint8)
    shape = (count, *first.shape)
    temporary = output.with_suffix('.npz.tmp')
    try:
        with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
            with archive.open('arr_0.npy', 'w', force_zip64=True) as stream:
                np.lib.format.write_array_header_1_0(stream, {'descr':'|u1','fortran_order':False,'shape':shape})
                for i in range(count):
                    a = np.asarray(Image.open(directory/f'{i:06d}.png').convert('RGB'), dtype=np.uint8)
                    if a.shape != first.shape: raise ValueError('Sample image shape differs')
                    stream.write(a.tobytes(order='C'))
        temporary.replace(output)
    finally:
        if temporary.exists(): temporary.unlink()


@torch.no_grad()
def sample_batch(model, vae, diffusion, n, *, latent_size=32, num_classes=1000, cfg_scale=1.5, device='cuda'):
    z=torch.randn(n,4,latent_size,latent_size,device=device)
    y=torch.randint(num_classes,(n,),device=device)
    if cfg_scale > 1:
        z=torch.cat([z,z]); y=torch.cat([y,torch.full_like(y,num_classes)])
        function=model.forward_with_cfg; kwargs={'y':y,'cfg_scale':cfg_scale}
    else:
        function=model.forward; kwargs={'y':y}
    latents=diffusion.p_sample_loop(function,z.shape,noise=z,clip_denoised=False,model_kwargs=kwargs,device=device)
    if cfg_scale > 1: latents=latents.chunk(2)[0]
    images=vae.decode(latents/.18215).sample
    return torch.clamp(127.5*images+128,0,255).permute(0,2,3,1).to('cpu',dtype=torch.uint8).numpy()


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--architecture',default='configs/official/architecture.yaml')
    p.add_argument('--vae-path',default='pretrained/sd-vae-ft-ema')
    p.add_argument('--output',default='outputs/samples')
    p.add_argument('--num-samples',type=int,default=50000)
    p.add_argument('--batch-size',type=int,default=256,help='Per-process batch size')
    p.add_argument('--steps',type=int,default=250)
    p.add_argument('--cfg-scale',type=float,default=1.5)
    p.add_argument('--seed',type=int,default=0)
    return p.parse_args(argv)


def main(args):
    if args.num_samples<1 or args.batch_size<1 or args.cfg_scale<1: raise ValueError('Invalid sampling settings')
    device,rank,world=setup(args.seed)
    folder=Path(args.output); error=[None]
    if rank==0:
        if folder.exists() and any(folder.iterdir()): error[0]='Sampling output must be empty'
        else: folder.mkdir(parents=True,exist_ok=True)
    if dist.is_initialized(): dist.broadcast_object_list(error)
    if error[0]: raise ValueError(error[0])
    architecture=load_architecture(args.architecture)
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=False,mmap=True)
    if checkpoint.get('phase')!='recovery' or checkpoint.get('architecture')!=architecture.metadata():
        raise ValueError('EMA checkpoint and selected architecture differ')
    with torch.device('meta'):
        model=DiT(depth=len(architecture.original_layer_ids),hidden_size=1152,patch_size=2,num_heads=16,input_size=32,num_classes=1000)
        model.configure_loop(architecture)
    model.load_state_dict(checkpoint['ema'],strict=True,assign=True)
    model=model.to(device).eval(); del checkpoint
    from diffusers import AutoencoderKL
    vae=AutoencoderKL.from_pretrained(args.vae_path,local_files_only=True).to(device).eval()
    diffusion=create_diffusion(str(args.steps))
    iterations=math.ceil(args.num_samples/(args.batch_size*world))
    for batch in range(iterations):
        images=sample_batch(model,vae,diffusion,args.batch_size,device=device,cfg_scale=args.cfg_scale)
        for i,image in enumerate(images):
            index=batch*args.batch_size*world+i*world+rank
            if index<args.num_samples: Image.fromarray(image).save(folder/f'{index:06d}.png')
    if dist.is_initialized(): dist.barrier()
    if rank==0:
        pack_samples(folder,args.num_samples,folder/'samples.npz')
        manifest={'architecture':architecture.metadata(),'checkpoint':Path(args.checkpoint).name,
            'weights':'ema','sampler':'DDPM','steps':args.steps,'cfg_scale':args.cfg_scale,
            'resolution':256,'samples':args.num_samples,'global_seed':args.seed,'world_size':world,
            'rank_seeds':[args.seed*world+i for i in range(world)],'per_rank_batch_size':args.batch_size,
            'tf32':True,'packing':'ascending integer IDs 0..N-1','torch':str(torch.__version__)}
        (folder/'sampling.json').write_text(json.dumps(manifest,indent=2)+'\n')
    if dist.is_initialized(): dist.destroy_process_group()


if __name__=='__main__': main(parse_args())
