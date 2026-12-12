"""Single-writer, incremental local media catalog."""
import hashlib, io, json, sqlite3, sys, wave
from pathlib import Path
from PIL import Image, UnidentifiedImageError

def inspect(data, ext):
    if ext == '.wav':
        with wave.open(io.BytesIO(data)) as audio:
            n = audio.getnframes()
            size = audio.getsampwidth() * audio.getnchannels()
            if not n or len(audio.readframes(n)) != n * size:
                raise ValueError('empty or truncated audio')
            return dict(seconds=n/audio.getframerate(), channels=audio.getnchannels())
    if ext == '.txt':
        words = data.decode('utf8').split()
        if not words:
            raise ValueError('empty text')
        return dict(words=len(words))
    if ext in ('.png','.jpg','.jpeg'):
        with Image.open(io.BytesIO(data)) as im:
            if im.format != ('PNG' if ext == '.png' else 'JPEG'):
                raise ValueError('incorrect extension')
            im.load()
            return dict(width=im.width, height=im.height)
    raise ValueError('unsupported extension')

def ingest(source, store):
    source, store = Path(source).resolve(), Path(store).resolve()
    if not source.is_dir() or store.is_relative_to(source):
        raise ValueError('Use an existing input folder and a separate output folder')
    objects = store/'objects'
    objects.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(store/'catalog.db')
    db.executescript("""
    CREATE TABLE IF NOT EXISTS files(
      path TEXT PRIMARY KEY, size INTEGER, modified_ns INTEGER,
      digest TEXT, metadata TEXT, error TEXT);
    CREATE INDEX IF NOT EXISTS by_digest ON files(digest);
    CREATE VIEW IF NOT EXISTS duplicates AS
      SELECT digest, count(*) copies, sum(size)-max(size) avoided_bytes
      FROM files WHERE digest IS NOT NULL GROUP BY digest HAVING count(*)>1;
    """)
    stats = dict(seen=0, skipped=0, written=0, reused=0, rejected=0)
    try:
        for path in sorted(source.rglob('*')):
            if path.is_symlink() or not path.is_file():
                continue
            stats['seen'] += 1
            key = str(path)
            s = path.stat()
            stamp = (s.st_size, s.st_mtime_ns)
            old = db.execute('SELECT size,modified_ns,digest FROM files WHERE path=?',(key,)).fetchone()
            if old and old[:2]==stamp and old[2] and (objects/old[2]).exists():
                stats['skipped'] += 1
                continue
            data = path.read_bytes()
            try:
                meta = json.dumps(inspect(data,path.suffix.lower()))
            except (ValueError, wave.Error, EOFError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
                digest = meta = None
                error = type(exc).__name__
                stats['rejected'] += 1
            else:
                error = None
                digest = hashlib.sha256(data).hexdigest()
                target = objects/digest
                if target.exists():
                    stats['reused'] += 1
                else:
                    temp = objects/'pending.tmp'
                    temp.write_bytes(data)
                    temp.replace(target)
                    stats['written'] += 1
            # Commit each path so a later interruption loses at most one update.
            with db:
                db.execute('INSERT OR REPLACE INTO files VALUES(?,?,?,?,?,?)',
                           (key,*stamp,digest,meta,error))
        return stats
    finally:
        db.close()

if __name__ == '__main__':
    if len(sys.argv)!=3:
        sys.exit('Usage: python pipeline.py INPUT OUTPUT')
    print(json.dumps(ingest(*sys.argv[1:]),indent=2))
