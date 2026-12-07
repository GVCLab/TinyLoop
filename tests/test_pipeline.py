from copy import deepcopy
from dataclasses import replace
import io
from pathlib import Path
import tempfile
import unittest
import numpy as np
from PIL import Image
import torch
from tinyloop.data import FeatureDataset
from tinyloop.diffusion import create_diffusion
from tinyloop.loop_search_selection import CalibrationPlan, evaluate_architecture
from tinyloop.model_loading import initialize_student
from sample import sample_batch, pack_samples
from train_prune import prepare_search_model, selected_ids, export_architecture
from train_loop import SelectionConfig
from tinyloop.architecture import load_architecture
from test_core import tiny_teacher, tiny_arch


class PipelineTests(unittest.TestCase):
    def test_prune_lora_gumbel_backward_export(self):
        from tinyloop.pruning_model import DiT as PruningDiT
        dense=tiny_teacher()
        model=PruningDiT(input_size=4,patch_size=2,hidden_size=32,depth=4,num_heads=4,num_classes=10,groups=[[1,2],[1,2]])
        adapters,gates=prepare_search_model(model,dense.state_dict(),{'rank':8,'alpha':16,'exclude':[]})
        self.assertTrue(adapters); self.assertEqual(len(gates),2)
        opt=torch.optim.AdamW([{'params':adapters,'lr':1e-4},{'params':gates,'lr':1e-3}],weight_decay=0)
        model.tau=4.; model.scaling=100.
        diffusion=create_diffusion('')
        with torch.autocast('cpu',dtype=torch.bfloat16):
            loss=diffusion.training_losses(model,torch.randn(2,4,4,4),torch.tensor([30,50]),{'y':torch.tensor([1,2])})['loss'].mean()
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in gates))
        self.assertTrue(any(p.grad is not None for p in adapters))
        ema=deepcopy(model)
        with torch.no_grad():
            for g in ema.gumbel_gates: g.copy_(torch.tensor([[0.,1.]]))
            for g in model.gumbel_gates: g.copy_(torch.tensor([[1.,0.]]))
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'architecture.yaml'; export_architecture(ema,path)
            topology=load_architecture(path)
            self.assertEqual(topology.original_layer_ids,(1,3)); self.assertEqual(selected_ids(model),[0,2])
            initialize_student(tiny_teacher(),topology)

    def test_training_entrypoints_to_ema_sampling(self):
        """Run the public entry points with a small model and two cached examples."""
        from contextlib import ExitStack, redirect_stdout
        import json
        from unittest.mock import patch
        import yaml
        import train_prune, train_loop, train_recovery, sample
        from tinyloop import model_loading
        from tinyloop.architecture import read_yaml
        from tinyloop.models import DiT
        from tinyloop.pruning_model import DiT as PruningDiT
        from tinyloop.utils import setup

        root = Path(__file__).resolve().parents[1]
        fixed = (root/'configs/official/architecture.yaml').read_bytes()
        def small_dense(**kwargs):
            return DiT(patch_size=8, hidden_size=16, depth=4, num_heads=2, **kwargs)
        def small_prune(**kwargs):
            return PruningDiT(patch_size=8, hidden_size=16, depth=4, num_heads=2,
                              groups=[[1,2],[1,2]], **kwargs)
        def small_student(**kwargs):
            kwargs.update(patch_size=8, hidden_size=16, num_heads=2)
            return DiT(**kwargs)
        class VAE:
            def to(self, device): return self
            def eval(self): return self
            def decode(self, x):
                return type('Decoded', (), {'sample':torch.nn.functional.interpolate(x[:,:3].tanh(), scale_factor=8)})()

        with tempfile.TemporaryDirectory() as tmp, ExitStack() as patches:
            target = Path(tmp); data = target/'latents'
            for kind in ['features','labels']: (data/f'imagenet256_{kind}').mkdir(parents=True)
            rng = np.random.default_rng(5)
            for i in range(2):
                np.save(data/f'imagenet256_features/{i:08d}.npy', rng.normal(size=(2,4,32,32)).astype(np.float32))
                np.save(data/f'imagenet256_labels/{i:08d}.npy', np.array([i], dtype=np.int64))
            teacher = small_dense(input_size=32, num_classes=1000)
            with torch.no_grad():
                for param in teacher.parameters():
                    if param.requires_grad: param.normal_(0,.04)
            source = target/'original.pt'; torch.save(teacher.state_dict(), source)
            configs = {}
            for name in ['prune','loop','recovery_100ep']:
                cfg = read_yaml(root/f'configs/official/{name}.yaml')
                cfg['training'].update(global_batch_size=2, num_workers=0)
                configs[name] = target/f'{name}.yaml'
                configs[name].write_text(yaml.safe_dump(cfg))
            for module in [train_prune, train_loop, train_recovery, sample]:
                patches.enter_context(patch.object(module, 'setup', lambda seed: setup(seed,'cpu')))
            patches.enter_context(patch.object(train_prune,'DiT_XL_1_2',small_prune))
            patches.enter_context(patch.object(model_loading,'DiT_XL_2',small_dense))
            patches.enter_context(patch.object(sample,'DiT',small_student))
            patches.enter_context(patch('diffusers.AutoencoderKL.from_pretrained', return_value=VAE()))
            common = ['--data-path',str(data),'--dit',str(source)]
            prune, loop, recovery = [target/name for name in ['prune','loop','recovery']]
            with redirect_stdout(io.StringIO()):
                train_prune.main(train_prune.parse_args(common+['--config',str(configs['prune']),'--output',str(prune)]))
                prune_state=torch.load(prune/'search.pt',weights_only=False)
                self.assertEqual(prune_state['train_steps'],1)
                (prune/'search.pt').unlink()  # Only the exported YAML is passed on.
                train_loop.main(train_loop.parse_args(common+['--config',str(configs['loop']),
                    '--architecture',str(prune/'architecture.yaml'),'--output',str(loop)]))
                loop_state=torch.load(loop/'latest.pt',weights_only=False)
                self.assertEqual(loop_state['train_steps'],1)
                self.assertEqual(read_yaml(loop/'architecture.yaml')['loop_search_result']['weights_source'],'model')
                (loop/'latest.pt').unlink()
                recovery_args=common+['--config',str(configs['recovery_100ep']),
                    '--architecture',str(loop/'architecture.yaml'),'--output',str(recovery)]
                train_recovery.main(train_recovery.parse_args(recovery_args))
                state=torch.load(recovery/'final.pt',weights_only=False)
                self.assertEqual((state['epoch'],state['train_steps'],state['scheduler']['last_epoch']),(100,100,100))
                self.assertAlmostEqual(state['optimizer']['param_groups'][0]['lr'],2e-5)
                for entry in state['optimizer']['state'].values(): self.assertEqual(entry['step'].item(),100)
                train_recovery.main(train_recovery.parse_args(recovery_args+['--resume',str(recovery/'latest.pt')]))
                restored=torch.load(recovery/'final.pt',weights_only=False)
                for key in state['ema']: torch.testing.assert_close(restored['ema'][key],state['ema'][key],rtol=0,atol=0)
                samples=target/'samples'
                sample.main(sample.parse_args(['--checkpoint',str(recovery/'final.pt'),
                    '--architecture',str(loop/'architecture.yaml'),'--output',str(samples),
                    '--num-samples','2','--batch-size','2']))
            with np.load(samples/'samples.npz') as packed:
                self.assertEqual(packed['arr_0'].shape,(2,256,256,3))
                self.assertEqual(packed['arr_0'].dtype,np.uint8)
            manifest=json.loads((samples/'sampling.json').read_text())
            self.assertEqual((manifest['weights'],manifest['steps'],manifest['cfg_scale']),('ema',250,1.5))
            self.assertEqual((root/'configs/official/architecture.yaml').read_bytes(),fixed)

    def test_preprocess_parquet_cache_and_calibration(self):
        from datasets import Dataset
        from preprocess import ParquetImageNet, encode_paired_batch, save_batch
        class Posterior:
            def __init__(self,x): self.x=x
            def sample(self): return torch.cat([self.x,self.x[:,:1]],1)[:,:,::8,::8]
        class VAE:
            def encode(self,x): return type('Encoded',(),{'latent_dist':Posterior(x)})()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); (root/'data').mkdir(); b=io.BytesIO()
            a=np.arange(320*280*3,dtype=np.uint8).reshape(320,280,3); Image.fromarray(a).save(b,format='PNG')
            Dataset.from_dict({'image':[{'bytes':b.getvalue(),'path':None}]*4,'label':[0,10,30,999]}).to_parquet(root/'data/train-00000.parquet')
            ds=ParquetImageNet(str(root),'train',256,'image','label',str(root/'cache'))
            self.assertEqual(len(ds),4); x,y,i=ds[1]; self.assertEqual((y,i),(10,1)); self.assertEqual(tuple(x.shape),(3,256,256))
            features=root/'latents/imagenet256_features'; labels=root/'latents/imagenet256_labels'; features.mkdir(parents=True); labels.mkdir()
            for idx in range(4):
                x,y,i=ds[idx]; latents=encode_paired_batch(VAE(),x[None],torch.device('cpu'))
                self.assertEqual(tuple(latents.shape),(1,2,4,32,32))
                save_batch(latents,torch.tensor([y]),[i],features,labels,False)
            cache=FeatureDataset(root/'latents',flip=0); self.assertEqual(tuple(cache[0][0].shape),(1,4,32,32))
            selection=SelectionConfig('deterministic_total_loss',1,1,4,2026,.9,.01)
            plan=CalibrationPlan(cache,selection,1000)
            self.assertEqual(plan.metadata['num_samples'],4)
            for first,second in zip(plan.batches(),plan.batches()):
                for a,b in zip(first,second): self.assertTrue(torch.equal(a,b))
            model=torch.nn.Linear(2,2).train(); rng=torch.get_rng_state().clone()
            objective=lambda x,t,y,noise:{'loss':(x-noise).square().mean((1,2,3))}
            score=evaluate_architecture(model,plan,objective)
            self.assertEqual(score,evaluate_architecture(model,plan,objective))
            self.assertTrue(model.training); self.assertTrue(torch.equal(rng,torch.get_rng_state()))

    def test_ddpm_250_cfg_and_numeric_npz_packing(self):
        class VAE:
            def decode(self,x): return type('Decoded',(),{'sample':x[:,:3].tanh()})()
        student=initialize_student(tiny_teacher(),tiny_arch()).eval()
        images=sample_batch(student,VAE(),create_diffusion('250'),2,latent_size=4,num_classes=10,device='cpu')
        self.assertEqual(images.shape,(2,4,4,3)); self.assertEqual(images.dtype,np.uint8)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            # Write backwards to ensure filesystem enumeration cannot determine NPZ order.
            for i in reversed(range(2)): Image.fromarray(images[i]).save(root/f'{i:06d}.png')
            pack_samples(root,2,root/'samples.npz')
            with np.load(root/'samples.npz') as result:
                self.assertEqual(result.files,['arr_0']); np.testing.assert_array_equal(result['arr_0'],images)


if __name__=='__main__': unittest.main()
