import base64, hashlib, io, sqlite3, time, tempfile
from pathlib import Path
from contextlib import closing
from typing import Literal
import joblib
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import FileResponse
from features import decode,features,spectral
from pipeline import ingest

app = FastAPI()
Tag = Literal['practice','fft','cnn','hybrid']

@app.get('/')
def home():
    return FileResponse(Path(__file__).with_name('index.html'))

@app.get('/reports')
def reports():
    import json
    return {p.parent.name:json.loads(p.read_text()) for p in Path('models').glob('*/report.json')}

def analyze(raw,tag):
    model = Path('models')/tag/'model.joblib'
    if not model.exists():
        raise HTTPException(400,'Train this model first. See README.')
    try:
        image = decode(raw)
    except Exception:
        raise HTTPException(400,'Choose a valid PNG or JPEG under 16 megapixels.')
    digest = hashlib.sha256(raw).hexdigest()
    version = hashlib.sha256(model.read_bytes()).hexdigest()
    store = Path('store')
    store.mkdir(exist_ok=True)
    # Persist content under its hash. A stable inbox path permits incremental ingestion.
    inbox = Path('store/inbox')/digest
    inbox.mkdir(parents=True,exist_ok=True)
    suffix = '.png' if raw.startswith(b'\x89PNG') else '.jpg'
    source = inbox/('image'+suffix)
    if not source.exists():
        source.write_bytes(raw)
    stats = ingest(inbox,store)
    if stats['rejected']:
        raise HTTPException(400,'Image failed validation.')
    classifier,report = joblib.load(model)
    with closing(sqlite3.connect(store/'catalog.db')) as db:
        db.execute('''CREATE TABLE IF NOT EXISTS predictions (
          digest TEXT, version TEXT, score REAL, seconds REAL, hits INTEGER DEFAULT 0,
          PRIMARY KEY(digest,version))''')
        row = db.execute('SELECT score,seconds FROM predictions WHERE digest=? AND version=?',(digest,version)).fetchone()
        if row:
            score,seconds = row
            db.execute('UPDATE predictions SET hits=hits+1 WHERE digest=? AND version=?',(digest,version))
        else:
            start = time.perf_counter()
            score = float(classifier.predict_proba(features([image],report['mode']))[0,1])
            seconds = time.perf_counter()-start
            db.execute('INSERT INTO predictions VALUES(?,?,?,?,0)',(digest,version,score,seconds))
        db.commit()
        history = db.execute('SELECT substr(digest,1,12),round(score,4),hits FROM predictions WHERE version=? ORDER BY rowid DESC LIMIT 20',(version,)).fetchall()
        total,hits = db.execute('SELECT count(*),sum(hits) FROM predictions WHERE version=?',(version,)).fetchone()
    buf = io.BytesIO()
    spectral(image)[1].save(buf,'PNG')
    return dict(score=score,cached=bool(row),version=version[:12],digest=digest,seconds=seconds,
                size=image.size,practice=report['practice'],history=history,total=total,hits=hits,
                spectrum=base64.b64encode(buf.getvalue()).decode())

@app.post('/predict')
async def predict(request:Request,tag:Tag='fft'):
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body)>8*1024**2:
            raise HTTPException(413,'Maximum 8 MB')
    return analyze(bytes(body),tag)

if __name__=='__main__':
    import uvicorn
    uvicorn.run(app,host='127.0.0.1',port=8000)
