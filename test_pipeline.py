import unittest, tempfile, sqlite3
from unittest.mock import patch
from pathlib import Path
from pipeline import ingest
from demo import run

class PipelineTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.src, self.out = self.root/'src', self.root/'out'
        self.src.mkdir()

    def test_demo(self):
        r = run(self.root)
        self.assertEqual(r['first'],dict(seen=1010,skipped=0,written=750,reused=250,rejected=10))
        self.assertEqual(r['repeat']['skipped'],1000)
        self.assertEqual(r['update']['written'],1)
        self.assertEqual(r['update']['skipped'],999)

    def test_resume(self):
        for name in ['a','b']:
            (self.src/(name+'.txt')).write_text(name)
        with patch('pipeline.inspect',side_effect=[{},KeyboardInterrupt()]):
            with self.assertRaises(KeyboardInterrupt):
                ingest(self.src,self.out)
        result = ingest(self.src,self.out)
        self.assertEqual((result['skipped'],result['written']),(1,1))

    def test_repair(self):
        p = self.src/'a.txt'
        p.write_bytes(b'')
        self.assertEqual(ingest(self.src,self.out)['rejected'],1)
        p.write_bytes(b'repaired')
        self.assertEqual(ingest(self.src,self.out)['written'],1)
        with sqlite3.connect(self.out/'catalog.db') as db:
            self.assertEqual(db.execute('SELECT count(*) FROM files WHERE error IS NOT NULL').fetchone()[0],0)

    def test_missing_object(self):
        (self.src/'a.txt').write_text('abc')
        ingest(self.src,self.out)
        next((self.out/'objects').iterdir()).unlink()
        self.assertEqual(ingest(self.src,self.out)['written'],1)
