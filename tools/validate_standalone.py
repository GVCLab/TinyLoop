"""Run tests and CLI checks from a disposable copy outside the research tree."""
import contextlib
import io
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]


def child():
    import importlib
    for module in ['tinyloop.models','tinyloop.pruning_model','tinyloop.data','tinyloop.training','tinyloop.loop_search','tinyloop.loop_search_selection','tinyloop.architecture','tinyloop.diffusion','tinyloop.feature_kd','tinyloop.loop_execution','tinyloop.lora_utils','tinyloop.model_loading','tinyloop.numerics','tinyloop.schedules','tinyloop.utils','sample','preprocess','evaluator']:
        loaded=importlib.import_module(module)
        assert Path(loaded.__file__).resolve().is_relative_to(ROOT),module
    print('PASS project modules resolve entirely within standalone copy',flush=True)
    entry_points = ['train_prune','train_loop','train_recovery','preprocess','sample','evaluator',
                 'tools.prepare_models','tools.materialize_official','tools.validate_assets','tools.validate_release','tests.gpu_smoke']
    for name in entry_points:
        sys.argv=[name,'--help']
        with contextlib.redirect_stdout(io.StringIO()):
            try: runpy.run_module(name,run_name='__main__')
            except SystemExit as e:
                assert e.code==0,(name,e.code)
            else: raise AssertionError(f'{name} did not handle --help')
    print(f'PASS all {len(entry_points)} public/test CLI help entry points',flush=True)
    import unittest
    suite=unittest.defaultTestLoader.discover(str(ROOT/'tests'))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful(): raise SystemExit(1)


def main():
    with tempfile.TemporaryDirectory(prefix='tinyloop-standalone-') as tmp:
        target=Path(tmp)/'TinyLoop'
        shutil.copytree(ROOT,target,ignore=shutil.ignore_patterns('__pycache__','.git','.validation','.venv*','pretrained','assets','data','outputs'))
        env=dict(os.environ,PYTHONPATH='',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',TF_CPP_MIN_LOG_LEVEL='3',HF_HUB_OFFLINE='1')
        # The child uses only its copied working directory and installed packages.
        result=subprocess.run([sys.executable,'-c','from tools.validate_standalone import child; child()'],cwd=target,env=env)
        if result.returncode: raise SystemExit(result.returncode)
        print('PASS disposable standalone copy; no project import escaped the copy',flush=True)


if __name__=='__main__': main()
