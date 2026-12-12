import json, random, sqlite3, wave
from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import Image
from pipeline import ingest

def run(root):
    src, out = root/'input', root/'output'
    src.mkdir()
    rng = random.Random(42)
    for i in range(250):
        Image.frombytes('RGB',(32,32),rng.randbytes(3072)).save(src/f'{i}.png')
        with wave.open(str(src/f'{i}.wav'),'wb') as f:
            f.setparams((1,1,8000,0,'NONE','NONE'))
            f.writeframes(rng.randbytes(800))
        (src/f'{i}.txt').write_bytes(f'Synthetic caption {i}'.encode())
        (src/f'copy{i}.png').write_bytes((src/f'{i}.png').read_bytes())
    for i in range(10):
        (src/f'bad{i}.wav').write_bytes(b'bad')
    results = {'first':ingest(src,out),'repeat':ingest(src,out)}
    with sqlite3.connect(out/'catalog.db') as db:
        results['valid_bytes'] = db.execute('SELECT SUM(size) FROM files WHERE digest IS NOT NULL').fetchone()[0]
        results['avoided_bytes'] = db.execute('SELECT SUM(avoided_bytes) FROM duplicates').fetchone()[0]
    (src/'0.txt').write_bytes(b'Updated caption with new content')
    results['update'] = ingest(src,out)
    return results

if __name__ == '__main__':
    with TemporaryDirectory() as tmp:
        print(json.dumps(run(Path(tmp)),indent=2))
