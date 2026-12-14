import kagglehub
from pathlib import Path
from train import train
root = Path(kagglehub.dataset_download('birdy654/cifake-real-and-ai-generated-synthetic-images'))
for folder in [root,*root.rglob('train')]:
    base = folder.parent if folder.name=='train' else folder
    if all((base/s/c).is_dir() for s in ('train','test') for c in ('REAL','FAKE')):
        print('Use this directory with --root for future training:',base)
        train(base,500,'fft')
        break
else:
    raise SystemExit(f'Check dataset layout under {root} and see README.')
