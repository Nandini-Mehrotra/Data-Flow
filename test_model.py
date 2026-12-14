import unittest, tempfile,contextlib,shutil
from pathlib import Path
from fastapi.testclient import TestClient
from app import app
from train import train,collect
from practice import generate

class ModelTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.enterContext(contextlib.chdir(folder.name))
        self.root = Path('practice')
        generate(self.root)
        self.img = self.root/'train/REAL/0.png'

    def test_duplicate(self):
        shutil.copy(self.img,self.root/'test/REAL/dup.png')
        self.assertEqual(collect(self.root,0)[1]['repeated'],1)

    def test_conflict(self):
        shutil.copy(self.img,self.root/'test/FAKE/dup.png')
        with self.assertRaises(ValueError):
            collect(self.root,0)

    def test_web(self):
        train(self.root,0,'fft',True)
        with TestClient(app) as client:
            self.assertEqual(client.get('/').status_code,200)
            self.assertTrue(client.get('/reports').json()['practice']['practice'])
            url='/predict?tag=practice'
            self.assertEqual(client.post(url,content=b'bad').status_code,400)
            for cached in [False,True]:
                result=client.post(url,content=self.img.read_bytes()).json()
                self.assertEqual(result['cached'],cached)
                self.assertEqual(result['total'],1)
