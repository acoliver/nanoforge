"""Verify the requested upstream modules before importing the fork."""
from pathlib import Path
import os, sys, hashlib

def pin(directory):
    root = Path(directory).resolve()
    blobs = dict(gpt='1e89378b1ae4fcba97462960b5a11695b1fe6a8e',
                 common='1310ddf2986f9b541b677c155603201ca61f6743',
                 optim='45d8c01581f2548157c5ec2832a066da7d7cf812',
                 flash_attention='7412b91a7bbbe4ad81bd022621459ff246bbdc86',
                 loss_eval='5a556e6c2c8f4409b04d3dba08f487d1fed176a5')
    for name, expected in blobs.items():
        data = (root / 'nanochat' / (name + '.py')).read_bytes()
        if hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest() != expected:
            sys.exit('Source drift in ' + name)
    os.environ.update(TORCH_COMPILE_DISABLE='1', NANOCHAT_DTYPE='float32')
    sys.path.insert(0, str(root))
