"""Synthetic plumbing check only. Both classes are artificial."""
from pathlib import Path
import numpy as np
from PIL import Image
from train import train

def generate(root):
    rng = np.random.default_rng(7)
    for split,n in [('train',32),('test',12)]:
        for name in ('REAL','FAKE'):
            folder = root/split/name
            folder.mkdir(parents=True,exist_ok=True)
            for i in range(n):
                side = 12 if name=='REAL' else 32
                im = Image.fromarray(rng.integers(0,256,(side,side,3),dtype=np.uint8))
                im.resize((32,32)).save(folder/f'{i}.png')
if __name__=='__main__':
    generate(Path('practice'))
    train(Path('practice'),0,'fft',True)
