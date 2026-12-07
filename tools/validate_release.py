"""Check source portability and credentials; use --imports to check core imports."""
import argparse
import ast
import importlib
import os
import re
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def source_files():
    """Prune local environments/artifacts before walking their contents."""
    excluded={'.git','__pycache__','.pytest_cache','.validation'}
    for directory, folders, names in os.walk(ROOT, followlinks=False):
        for name in list(folders):
            path=Path(directory)/name
            if path.is_symlink():
                yield path
                folders.remove(name)
            elif name in excluded or name.startswith('.venv'):
                folders.remove(name)
        for name in names:
            yield Path(directory)/name


def sensitive_filename(path):
    return (path.name == '.env' or path.name.startswith('.env.')
            or path.suffix.lower() in {'.pem','.key','.p12','.pfx'}
            or path.name in {'id_rsa','id_ed25519'})


def validate():
    failures=[]; count=0
    path_patterns=[r'/public_hw/',r'/home/[A-Za-z0-9_.-]+/',r'/Users/[A-Za-z0-9_.-]+/',r'#SBATCH']
    credential_patterns=[
              r'(?i)(?:api_key|access_token|secret_key|client_secret|password|private_key)\s*[:=]\s*[\"\x27][A-Za-z0-9_-]{16,}',
              r'gh[pousr]_[A-Za-z0-9]{30,}',r'github_pat_[A-Za-z0-9_]{30,}',
              r'AKIA[0-9A-Z]{16}',r'-----BEGIN (?:RSA |OPENSSH |EC |DSA |ENCRYPTED )?PRIVATE KEY-----',
              r'(?i)ssh-rsa\s+[A-Za-z0-9+/]+']
    for f in source_files():
        if f.is_symlink(): failures.append(f'{f.relative_to(ROOT)}: symbolic link'); continue
        if not f.is_file(): continue
        count+=1
        if sensitive_filename(f):
            failures.append(f'{f.relative_to(ROOT)}: local configuration/key file'); continue
        if f.stat().st_size>1024*1024: failures.append(f'{f.relative_to(ROOT)}: large file'); continue
        try: text=f.read_text()
        except UnicodeDecodeError:
            failures.append(f'{f.relative_to(ROOT)}: binary artifact'); continue
        obsolete = r'(?i)' + 'sta' + r'ge[ _.-]*[12]'
        if re.search(obsolete, str(f.relative_to(ROOT)) + '\n' + text):
            failures.append(f'{f.relative_to(ROOT)}: use prune/loop/recovery workflow names')
        if f.suffix=='.py':
            try: ast.parse(text,filename=str(f))
            except SyntaxError as e: failures.append(str(e))
        if f.suffix=='.sh':
            checked=subprocess.run(['bash','-n',str(f)],capture_output=True,text=True)
            if checked.returncode: failures.append(checked.stderr)
        patterns = credential_patterns + (path_patterns if f.name != 'validate_release.py' else [])
        for pattern in patterns:
            if re.search(pattern,text): failures.append(f'{f.relative_to(ROOT)}: privacy/credential pattern')
    tracked=subprocess.run(['git','-C',str(ROOT),'ls-files','--cached','-z','--','.'],capture_output=True,text=True)
    if tracked.returncode == 0 and tracked.stdout:
        ignored=subprocess.run(['git','-C',str(ROOT),'check-ignore','--no-index','-z','--stdin'],
                               input=tracked.stdout,capture_output=True,text=True)
        for path in ignored.stdout.split('\0'):
            if path: failures.append(f'{path}: tracked file matches ignore rules')
    readme=(ROOT/'README.md').read_text()
    for path in re.findall(r'(?:scripts/[\w-]+\.sh|configs/official/[\w.-]+\.yaml)',readme):
        if not (ROOT/path).is_file(): failures.append(f'README references missing {path}')
    print(f'{"FAIL" if failures else "PASS"} syntax, shell, README paths, workflow names, credentials, tracked exclusions, binaries and symlinks ({count} files)')
    for failure in failures: print('FAIL',failure)
    return failures


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--imports',action='store_true')
    a=p.parse_args(); failures=validate()
    if a.imports:
        for module in ['tinyloop.models','tinyloop.pruning_model','tinyloop.architecture','tinyloop.numerics','tinyloop.training','train_prune','train_loop','train_recovery','sample']:
            try: importlib.import_module(module); print('PASS import',module)
            except Exception as e: failures.append(f'{module}: {e}'); print('FAIL import',module,type(e).__name__,str(e))
    sys.exit(bool(failures))


if __name__=='__main__': main()
