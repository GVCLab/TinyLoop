"""Explicit, hash-verified downloads; without --download this only checks local files."""
import argparse
import hashlib
from pathlib import Path
import urllib.request

VAE_REVISION='f04b2c4b98319346dad8c65879f680b1997b204a'
VAE_BASE=f'https://huggingface.co/stabilityai/sd-vae-ft-ema/resolve/{VAE_REVISION}/'
ASSETS={
 'dit':[('pretrained/DiT-XL-2-256x256.pt','https://dl.fbaipublicfiles.com/DiT/models/DiT-XL-2-256x256.pt','9ec1876e4c03471bca126663a30e2d1b20610b6d2f87850a39a36f25cc685521')],
 'vae':[('pretrained/sd-vae-ft-ema/config.json',VAE_BASE+'config.json','92d3dfb746fca211a2c9e019e285f8597412211728dce3c5bcf4eda0f2d62e7e'),
        ('pretrained/sd-vae-ft-ema/diffusion_pytorch_model.bin',VAE_BASE+'diffusion_pytorch_model.bin','7c98ebcd7ca5cb69d47b2ae287feba0695689fbf2c8fead2fab05fd3e0c28303')],
 'inception':[('assets/classify_image_graph_def.pb','https://openaipublic.blob.core.windows.net/diffusion/jul-2021/ref_batches/classify_image_graph_def.pb','009d6814d1bc560d4e7b236e170e9b2d5ca6f4b57bd8037f6db05776204415c6')],
 'reference':[('assets/VIRTUAL_imagenet256_labeled.npz','https://openaipublic.blob.core.windows.net/diffusion/jul-2021/ref_batches/imagenet/256/VIRTUAL_imagenet256_labeled.npz','b32732719497e42660a9affb4a966068cba0855ac449b82015e34ec376d20758')]}


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',nargs='+',choices=ASSETS,default=['dit','vae'])
    p.add_argument('--root',default='.',help='Base directory for pretrained/ and assets/')
    p.add_argument('--download',action='store_true',help='Authorize downloads of the selected large assets')
    a=p.parse_args()
    for group in a.assets:
        for relative,url,expected in ASSETS[group]:
            path=Path(a.root)/relative
            if not path.exists():
                if not a.download: raise FileNotFoundError(f'{path}: use --download to fetch explicitly')
                path.parent.mkdir(parents=True,exist_ok=True)
                temporary=path.with_suffix(path.suffix+'.download')
                try:
                    urllib.request.urlretrieve(url,temporary)
                    if expected is not None and sha256(temporary)!=expected: raise ValueError(f'Hash mismatch: {path.name}')
                    temporary.replace(path)
                finally:
                    if temporary.exists(): temporary.unlink()
            actual=sha256(path)
            if expected is not None and actual!=expected: raise ValueError(f'Hash mismatch: {path.name}')
            print(f'PASS {relative} sha256={actual}')


if __name__=='__main__': main()
