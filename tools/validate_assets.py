"""Optional CPU smoke checks using existing local assets; never downloads or retains images."""
import argparse
import io
import os
from pathlib import Path
import tempfile
import numpy as np
from PIL import Image
import torch


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--vae-path',required=True)
    p.add_argument('--inception',required=True)
    p.add_argument('--parquet-root')
    p.add_argument('--latent-cache')
    p.add_argument('--reference',help='Optional official reference NPZ statistics for FID/sFID')
    a=p.parse_args(); torch.set_num_threads(2)
    from diffusers import AutoencoderKL
    from preprocess import center_crop_arr, encode_paired_batch, save_batch
    from tinyloop.data import FeatureDataset
    from tinyloop.models import DiT
    from tinyloop.diffusion import create_diffusion
    from sample import sample_batch, pack_samples
    from torchvision import transforms
    vae=AutoencoderKL.from_pretrained(a.vae_path,local_files_only=True).eval()
    print('PASS local original EMA VAE load',flush=True)
    if a.parquet_root:
        import pyarrow.parquet as pq
        shard=sorted((Path(a.parquet_root)/'data').glob('train-*.parquet'))[0]
        row=next(pq.ParquetFile(shard).iter_batches(batch_size=1)).to_pylist()[0]
        image=Image.open(io.BytesIO(row['image']['bytes'])).convert('RGB'); label=row['label']
        print('PASS real ImageNet Parquet row decode and label',label,flush=True)
    else:
        image=Image.fromarray(np.random.default_rng(0).integers(0,256,(280,320,3),dtype=np.uint8)); label=0
    transform=transforms.Compose([transforms.Lambda(lambda x:center_crop_arr(x,256)),transforms.ToTensor(),transforms.Normalize([.5]*3,[.5]*3)])
    x=transform(image)[None]
    with tempfile.TemporaryDirectory(prefix='tinyloop-assets-') as tmp:
        root=Path(tmp); features=root/'imagenet256_features'; labels=root/'imagenet256_labels'; features.mkdir(); labels.mkdir()
        with torch.no_grad(): z=encode_paired_batch(vae,x,torch.device('cpu'))
        assert z.shape==(1,2,4,32,32) and torch.isfinite(z).all()
        save_batch(z,torch.tensor([label]),[0],features,labels,False)
        assert FeatureDataset(root,flip=0)[0][0].shape==(1,4,32,32)
        print('PASS real VAE paired latent preprocessing and training-cache roundtrip',flush=True)
        if a.latent_cache:
            src=Path(a.latent_cache); entry=next(e.name for e in os.scandir(src/'imagenet256_features') if e.name.endswith('.npy'))
            latent=np.load(src/'imagenet256_features'/entry,allow_pickle=False); y=np.load(src/'imagenet256_labels'/entry,allow_pickle=False)
            assert latent.shape==(2,4,32,32) and latent.dtype==np.float32 and y.shape==(1,) and y.dtype==np.int64
            print('PASS existing ImageNet latent-cache schema',flush=True)
        # Reduced untrained DiT, real 250-step DDPM/CFG and real VAE decode.
        torch.manual_seed(0)
        model=DiT(input_size=4,patch_size=2,depth=2,hidden_size=32,num_heads=4,num_classes=1000).eval()
        diffusion=create_diffusion('250'); images=[]
        for _ in range(4): images.extend(sample_batch(model,vae,diffusion,2,latent_size=4,device='cpu'))
        for i,img in enumerate(images): Image.fromarray(img).save(root/f'{i:06d}.png')
        pack_samples(root,len(images),root/'samples.npz')
        print('PASS real VAE DDPM250 CFG1.5 sampling and NPZ (8 reduced 32px images)',flush=True)
        import evaluator
        import tensorflow.compat.v1 as tf
        evaluator.INCEPTION_V3_PATH=a.inception
        config=tf.ConfigProto(intra_op_parallelism_threads=2,inter_op_parallelism_threads=2,device_count={'GPU':0})
        with tf.Session(graph=tf.Graph(),config=config) as sess:
            evaluation=evaluator.Evaluator(sess,batch_size=4)
            features=evaluation.read_activations(root/'samples.npz')
            assert features[0].shape==(8,2048) and features[1].shape==(8,2023)
            score=evaluation.compute_inception_score(features[0])
            precision,recall=evaluation.compute_prec_recall(features[0],features[0])
            assert np.isfinite(score) and precision==recall==1.
            print('PASS real Inception activations, IS and precision/recall (8 images)',flush=True)
            # A reliable full-dimensional metric fixture needs full-rank statistics.
            # The eight-image query covariance is rank deficient; keep ADM's formula.
            for width in (2048,2023):
                vectors=np.random.default_rng(9).normal(size=(width+64,width))
                stat=evaluation.compute_statistics(vectors)
                distance=stat.frechet_distance(stat)
                assert np.isfinite(distance) and abs(distance)<.1,distance
            print('PASS full-dimensional FID/sFID on full-rank synthetic feature fixtures',flush=True)
            if a.reference:
                with np.load(a.reference) as reference:
                    for mean_key,cov_key in zip(['mu','mu_s'],['sigma','sigma_s']):
                        target=evaluator.FIDStatistics(reference[mean_key],reference[cov_key])
                        distance=target.frechet_distance(target)
                        assert np.isfinite(distance) and abs(distance)<.1,distance
                print('PASS official reference FID/sFID statistics self-comparison',flush=True)
            print('LIMITATION: 8-image generated FID/sFID is not a reliable metric check; see README.md',flush=True)



if __name__=='__main__': main()
