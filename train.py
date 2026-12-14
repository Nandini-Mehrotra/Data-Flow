import argparse, hashlib, io, json, random
from pathlib import Path
import numpy as np
import joblib
from PIL import ImageFilter
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,confusion_matrix
from features import decode,features

def collect(root,limit):
    seen, rows = {}, []
    audit = dict(repeated=0,invalid=0)
    for split in ['train','test']:
        for label,name in enumerate(['REAL','FAKE']):
            folder = root/split/name
            paths = sorted(p for p in folder.rglob('*') if p.suffix.lower() in ('.jpg','.png','.jpeg'))
            random.Random(42).shuffle(paths)
            count = 0
            for p in paths:
                try:
                    im = decode(p.read_bytes())
                except (OSError, ValueError,SyntaxError):
                    audit['invalid'] += 1
                    continue
                key = hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
                if key in seen:
                    if seen[key][0]!=label:
                        raise ValueError(f'Conflicting labels for {p} and {seen[key][1]}')
                    audit['repeated'] += 1
                    continue
                seen[key] = (label,p)
                rows.append((split,label,p,key))
                count += 1
                if count==limit:
                    break
            if count<2:
                raise ValueError(f'Need at least two distinct valid images in {folder}')
            audit[split+'_'+name] = count
    return rows,audit

def transform(im,kind):
    if kind=='blur':
        return im.filter(ImageFilter.GaussianBlur(1))
    if kind=='resize':
        return im.resize((16,16)).resize(im.size)
    if kind=='jpeg':
        buf = io.BytesIO()
        im.save(buf,'JPEG',quality=50)
        return decode(buf.getvalue())
    return im

def matrix(rows,mode,kind='original'):
    out = []
    for start in range(0,len(rows),32):
        images = [transform(decode(p.read_bytes()),kind) for _,_,p,_ in rows[start:start+32]]
        out.append(features(images,mode))
    return np.vstack(out)

def evaluate(model,x,y):
    pred = model.predict(x)
    scores = model.predict_proba(x)[:,1] if hasattr(model,'predict_proba') else model.decision_function(x)
    return dict(accuracy=accuracy_score(y,pred),precision=precision_score(y,pred,zero_division=0),
                recall=recall_score(y,pred),f1=f1_score(y,pred,zero_division=0),
                auc=roc_auc_score(y,scores),matrix=confusion_matrix(y,pred).tolist())

def train(root,limit,mode,practice=False):
    rows,audit = collect(root,limit)
    tr,te = [[r for r in rows if r[0]==s] for s in ('train','test')]
    y,t = [[r[1] for r in a] for a in (tr,te)]
    x = matrix(tr,mode)
    models = {'Logistic':make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000)),
              'Forest':RandomForestClassifier(n_estimators=100,random_state=42),
              'SVM':make_pipeline(StandardScaler(),LinearSVC(dual='auto',max_iter=5000,random_state=42))}
    for m in models.values():
        m.fit(x,y)
    metrics = {}
    for k in ('original','jpeg','blur','resize'):
        data = matrix(te,mode,k)
        metrics[k] = {name:evaluate(m,data,t) for name,m in models.items()}
    report = dict(mode=mode,practice=practice,audit=audit,metrics=metrics)
    tag = 'practice' if practice else mode
    dest = Path('models')/tag
    dest.mkdir(parents=True,exist_ok=True)
    # Prespecified serving model avoids selecting a winner on the test set.
    joblib.dump((models['Logistic'],report),dest/'model.joblib')
    (dest/'report.json').write_text(json.dumps(report,indent=2))
    (dest/'manifest.json').write_text(json.dumps([(s,l,str(p.relative_to(root)),h) for s,l,p,h in rows]))
    print(tag,audit,metrics['original'])

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('data'))
    parser.add_argument('--limit',type=int,default=500,help='per class per split, 0 for all')
    parser.add_argument('--mode',choices=['fft','cnn','hybrid'],default='fft')
    args = parser.parse_args()
    if args.root.resolve().name=='practice':
        parser.error('Run python practice.py for practice data')
    train(args.root,args.limit,args.mode)
