"""Regression checks for local secrets, ignored tracked files and license retention."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from tools import validate_release

ROOT = Path(__file__).resolve().parents[1]


class ReleaseTests(unittest.TestCase):
    def repository(self, directory):
        root = Path(directory)
        subprocess.run(['git','init','-q',str(root)],check=True,capture_output=True)
        shutil.copyfile(ROOT/'.gitignore',root/'.gitignore')
        (root/'README.md').write_text('Fixture repository\n')
        return root

    def test_local_configuration_and_keys_are_ignored(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.repository(directory)
            paths = ['.env','.env.local','.env.production','config/client.pem','nested/private.key',
                     'certificate.p12','identity.pfx','id_rsa','id_ed25519','.validation/job.sh',
                     'outputs/recovery/final.pt','pretrained/model.safetensors']
            result = subprocess.run(['git','-C',str(root),'check-ignore','--no-index','--stdin'],
                                    input='\n'.join(paths+['README.md','tools/validate_release.py'])+'\n',
                                    text=True,capture_output=True,check=True)
            self.assertEqual(set(result.stdout.splitlines()),set(paths))

    def test_secret_scan_never_prints_secret_values(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.repository(directory)
            secret = 'ghp_' + 'X'*36
            (root/'client.py').write_text("TOKEN = '"+secret+"'\n")
            (root/'.env.local').write_text('LOCAL_VALUE=fixture\n')
            output=io.StringIO()
            with patch.object(validate_release,'ROOT',root), redirect_stdout(output):
                failures=validate_release.validate()
            self.assertTrue(any('privacy/credential' in failure for failure in failures))
            self.assertTrue(any('local configuration/key' in failure for failure in failures))
            self.assertNotIn(secret,output.getvalue())

    def test_force_added_ignored_files_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.repository(directory)
            (root/'.env.production').write_text('FIXTURE=1\n')
            subprocess.run(['git','-C',str(root),'add','-f','.env.production'],check=True)
            with patch.object(validate_release,'ROOT',root), redirect_stdout(io.StringIO()):
                failures=validate_release.validate()
            self.assertTrue(any('tracked file matches ignore rules' in failure for failure in failures))

    def test_license_scope_and_upstream_notices(self):
        self.assertEqual((ROOT/'LICENSE').read_bytes(),(ROOT/'licenses/Apache-2.0.txt').read_bytes())
        self.assertTrue((ROOT/'licenses/CC-BY-NC-4.0.txt').read_text().startswith('Attribution-NonCommercial 4.0 International'))
        for name in ['models.py','pruning_model.py']:
            source=(ROOT/'tinyloop'/name).read_text()
            self.assertIn('Copyright (c) Meta Platforms, Inc. and affiliates.',source)
            self.assertIn('licenses/CC-BY-NC-4.0.txt',source)
        self.assertIn('Copyright (c) 2021 OpenAI',(ROOT/'licenses/MIT-OpenAI.txt').read_text())
        self.assertIn('Copyright (c) 2019, NVIDIA CORPORATION',(ROOT/'evaluator.py').read_text())
        for name in ['MIT-OpenAI.txt','CC-BY-NC-4.0.txt','Apache-2.0.txt']:
            self.assertIn('licenses/'+name,(ROOT/'README.md').read_text())


if __name__ == '__main__': unittest.main()
