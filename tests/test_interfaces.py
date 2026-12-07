"""Validate README command arguments without launching training or downloads."""
import ast
import importlib
from pathlib import Path
import re
import shlex
import unittest

ROOT=Path(__file__).resolve().parents[1]


class InterfaceTests(unittest.TestCase):
    def test_readme_commands(self):
        text=(ROOT/'README.md').read_text().replace('\\\n',' ')
        scripts={'prepare_data':'preprocess','train_prune':'train_prune','train_loop':'train_loop',
                 'train_recovery':'train_recovery','sample':'sample','evaluate':'evaluator'}
        checked=0
        for block in re.findall(r'```bash\n(.*?)```',text,re.S):
            for line in block.splitlines():
                tokens=shlex.split(line)
                if 'bash' in tokens:
                    start=tokens.index('bash'); name=Path(tokens[start+1]).stem
                    if name not in scripts: continue
                    importlib.import_module(scripts[name]).parse_args(tokens[start+2:]); checked+=1
                elif tokens and tokens[0]=='torchrun' and '-m' in tokens:
                    start=tokens.index('-m'); module=importlib.import_module(tokens[start+1])
                    module.parse_args(tokens[start+2:]); checked+=1
                elif len(tokens)>3 and tokens[:2]==['python','-m'] and tokens[2].startswith('tools.'):
                    source=ROOT/(tokens[2].replace('.','/')+'.py'); self.assertTrue(source.is_file())
                    flags=set()
                    for node in ast.walk(ast.parse(source.read_text())):
                        if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='add_argument':
                            flags.update(v.value for v in node.args if isinstance(v,ast.Constant) and isinstance(v.value,str) and v.value.startswith('-'))
                    self.assertTrue({t for t in tokens[3:] if t.startswith('--')}<=flags,tokens)
        self.assertGreaterEqual(checked,10)

    def test_shell_launcher_dispatch(self):
        """Run real shell launchers with recording executables, without training."""
        import os
        import subprocess
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp); log=target/'arguments.txt'
            for executable in ['python','torchrun']:
                path=target/executable
                path.write_text('#!/bin/sh\nprintf "%s\\n" "PWD=$PWD" "$@" >> "$TINYLOOP_LAUNCH_ARGS"\n')
                path.chmod(0o755)
            env=dict(os.environ, PATH=str(target)+os.pathsep+os.environ['PATH'],
                     NPROC_PER_NODE='2', TINYLOOP_LAUNCH_ARGS=str(log))
            launchers={'prepare_data':'preprocess.py','evaluate':'evaluator.py',
                       'train_prune':'train_prune.py','train_loop':'train_loop.py',
                       'train_recovery':'train_recovery.py','sample':'sample.py'}
            for name,program in launchers.items():
                log.write_text('')
                subprocess.run(['bash',str(ROOT/f'scripts/{name}.sh'),'--help'],cwd=target,env=env,check=True)
                args=log.read_text().splitlines()
                self.assertEqual(args[0],f'PWD={ROOT}')
                self.assertEqual(args[-2:],[program,'--help'])
                if name.startswith('train_') or name=='sample':
                    self.assertEqual(args[1:4],['--standalone','--nnodes=1','--nproc_per_node=2'])
            for name in ['dit.pt','vae/config.json','reference.npz','inception.pb']:
                asset=target/name; asset.parent.mkdir(parents=True,exist_ok=True); asset.touch()
            env.update(DATA_PATH=str(target/'latents'),DIT=str(target/'dit.pt'),VAE_PATH=str(target/'vae'),
                       REFERENCE=str(target/'reference.npz'),INCEPTION=str(target/'inception.pb'),
                       RUN_DIR=str(target/'recovery'),SAMPLE_DIR=str(target/'samples'))
            log.write_text('')
            subprocess.run(['bash',str(ROOT/'scripts/run_official.sh')],cwd=target,env=env,check=True)
            args=log.read_text().splitlines()
            self.assertEqual([a for a in args if a.endswith('.py')],['train_recovery.py','sample.py','evaluator.py'])
            self.assertIn(str(target/'recovery/final.pt'),args)
            self.assertIn(str(target/'samples/samples.npz'),args)

    def test_official_loader_horizons(self):
        from tinyloop.utils import make_loader
        from tinyloop.architecture import read_yaml
        class Dataset:
            def __len__(self): return 1281167
            def __getitem__(self, index): raise AssertionError('Length-only test')
        for config,steps in [('prune.yaml',10009),('loop.yaml',5004),('recovery_100ep.yaml',5004)]:
            recipe=read_yaml(ROOT/'configs/official'/config)['training']
            loader,_=make_loader(Dataset(),recipe,0,4)
            self.assertEqual(len(loader),steps)

    def test_imagefolder_canonical_order(self):
        from preprocess import ImageFolderImageNet
        from PIL import Image
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for i in range(1000):
                folder=root/f'n{i:08d}'; folder.mkdir()
                Image.new('RGB',(8,10),(i%256,0,0)).save(folder/'sample.png')
            data=ImageFolderImageNet(root,256)
            self.assertEqual(len(data),1000)
            x,label,index=data[999]
            self.assertEqual((label,index),(999,999)); self.assertEqual(tuple(x.shape),(3,256,256))

    def test_rejected_architectures(self):
        from tinyloop.architecture import read_yaml,_config_from_raw
        path=ROOT/'configs/official/architecture.yaml'
        for mutation in [lambda a:a['prune']['original_layer_ids'].__setitem__(0,1.5),
                         lambda a:a['loop']['layers'].__setitem__(26,0),
                         lambda a:a['prune']['original_layer_ids'].append(27),
                         lambda a:a['summary'].__setitem__('total_executions',28)]:
            a=read_yaml(path);mutation(a)
            with self.assertRaises(ValueError): _config_from_raw(a)


if __name__=='__main__': unittest.main()
