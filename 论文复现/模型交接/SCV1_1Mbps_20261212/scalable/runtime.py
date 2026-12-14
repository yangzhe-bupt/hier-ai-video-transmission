import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def configure():
    # Set BEFORE importing torch, torchvision, matplotlib or CUDA.
    paths = {
        'TEMP': 'tmp', 'TMP': 'tmp', 'PIP_CACHE_DIR': 'pip',
        'TORCH_HOME': 'torch', 'HF_HOME': 'huggingface',
        'XDG_CACHE_HOME': 'cache', 'MPLCONFIGDIR': 'matplotlib',
        'CUDA_CACHE_PATH': 'cuda', 'TRITON_CACHE_DIR': 'triton',
        'NUMBA_CACHE_DIR': 'numba', 'PYTHONPYCACHEPREFIX': 'pycache',
    }
    for key, suffix in paths.items():
        path = ROOT / 'runtime' / suffix
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import sys
    sys.dont_write_bytecode = True


def sha256(path):
    import hashlib
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def dump(path, value):
    import json
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)
