"""Controlled leakage experiment. Inject copies only into a separate comparison arm."""
import argparse
from pathlib import Path
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from train import collect,matrix,evaluate

parser = argparse.ArgumentParser()
parser.add_argument('--root',type=Path,default=Path('data'))
args=parser.parse_args()
rows,_=collect(args.root,500)
a,b=[[r for r in rows if r[0]==s] for s in ('train','test')]
x,t=matrix(a,'fft'),matrix(b,'fft')
y,z=[np.array([r[1] for r in sub]) for sub in (a,b)]
rng=np.random.default_rng(42)
clean,leaked=[],[]
for label in (0,1):
    tr,te=[rng.permutation(np.flatnonzero(target==label)) for target in (y,z)]
    n=min(len(tr)//2,len(te)//2)
    clean.extend(tr[:n])
    leaked.extend(te[:n])
for arm,extra,labels in [('clean repeats',x[clean],y[clean]),('test copies in training',t[leaked],z[leaked])]:
    clf=make_pipeline(StandardScaler(),KNeighborsClassifier(n_neighbors=1))
    clf.fit(np.vstack([x,extra]),np.r_[y,labels])
    print(arm,evaluate(clf,t,z))
print('Injected copies:',len(leaked),'of',len(b),'test images. Never report the contaminated arm as genuine performance.')
