"""Check safe offline retrieval using an independently indexed test archive."""
from pathlib import Path
from contextlib import closing
from tempfile import TemporaryDirectory
from unittest.mock import patch
import hashlib,io,json,sqlite3,tarfile,unittest
from src.experiment import remote_archive as archive
from src.analysis import results


class RemoteArchiveChecks(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.root=Path(self.temp.name)
        self.store=self.root/'outputs/remote';self.store.mkdir(parents=True)
        self.bundle=self.store/'sample.tar'
        self.files={'run_1/input.npz':b'original numerical input',
                    'runX1/unrelated.txt':b'not a descendant',
                    'release/main.py':b'print("historical source")\n'}
        with tarfile.open(self.bundle,'w') as tar:
            for name,data in self.files.items():
                member=tarfile.TarInfo(name);member.size=len(data);tar.addfile(member,io.BytesIO(data))
        with closing(sqlite3.connect(self.store/'index.sqlite3')) as db:
            db.execute('CREATE TABLE files(remote_path TEXT PRIMARY KEY,archive_key TEXT,member TEXT,offset INTEGER,bytes INTEGER,sha256 TEXT,code_file TEXT)')
            db.execute('CREATE TABLE archives(key TEXT PRIMARY KEY,path TEXT,files INTEGER,bytes INTEGER)')
            db.execute('INSERT INTO archives VALUES(?,?,?,?)',('sample',self.bundle.relative_to(self.root).as_posix(),len(self.files),sum(map(len,self.files.values()))))
            with tarfile.open(self.bundle) as tar:
                for member in tar:
                    db.execute('INSERT INTO files VALUES(?,?,?,?,?,?,?)',('/scratch/xp2239/'+member.name,'sample',member.name,member.offset_data,member.size,hashlib.sha256(self.files[member.name]).hexdigest(),None))
            db.commit()
        (self.store/'links.json').write_text(json.dumps([{'path':'/scratch/xp2239/run_1/code','target':'../release'}]),encoding='utf8')
        self.root_patch=patch.object(archive,'ROOT',self.root);self.store_patch=patch.object(archive,'STORE',self.store)
        self.root_patch.start();self.store_patch.start()

    def tearDown(self):
        self.store_patch.stop();self.root_patch.stop();self.temp.cleanup()

    def test_literal_prefix_and_link_restore(self):
        destination=self.root/'new_run'
        receipt=archive.extract('/scratch/xp2239/run_1',destination)
        self.assertEqual(receipt['files'],2)
        self.assertEqual((destination/'input.npz').read_bytes(),self.files['run_1/input.npz'])
        self.assertEqual((destination/'code/main.py').read_bytes(),self.files['release/main.py'])
        self.assertFalse((destination/'unrelated.txt').exists())
        with self.assertRaises(FileExistsError):archive.extract('/scratch/xp2239/run_1',destination)

    def test_historical_input_and_changed_cache(self):
        source=results.inherited_source(self.root/'experiment','/scratch/xp2239/run_1','input.npz')
        self.assertEqual(source.read_bytes(),self.files['run_1/input.npz'])
        source.write_bytes(b'changed')
        with self.assertRaises(ValueError):archive.source('/scratch/xp2239/run_1/input.npz')

    def test_old_index_paths_restore_without_rewriting_index(self):
        index=self.store/'index.sqlite3'
        with closing(sqlite3.connect(index)) as db:
            db.execute('UPDATE archives SET path=?',('outputs/remote/torch/sample.tar',))
            db.commit()
        before=hashlib.sha256(index.read_bytes()).hexdigest()
        restored=archive.source('/scratch/xp2239/run_1/input.npz')
        self.assertEqual(restored.read_bytes(),self.files['run_1/input.npz'])
        self.assertEqual(hashlib.sha256(index.read_bytes()).hexdigest(),before)
        self.assertFalse((self.store/'torch').exists())

    def test_archive_corruption_is_rejected(self):
        with self.bundle.open('r+b') as f:f.seek(512);f.write(b'X')
        with self.assertRaises(ValueError):archive.source('/scratch/xp2239/run_1/input.npz')
        self.assertFalse(any(p.name=='input.npz' for p in self.root.rglob('input.npz')))

    def test_outside_archive_is_rejected(self):
        with self.assertRaises(ValueError):archive.source('/scratch/xp2239/../../etc/passwd')

    def test_full_replay_rejects_absent_archive_before_writing(self):
        destination=self.root/'no_inputs'
        with patch.object(results,'verify',return_value={}):
            with self.assertRaises(FileNotFoundError):results.prepare('full_rl',destination)
        self.assertFalse(destination.exists())

    def test_full_replay_command_targets_only_new_copy(self):
        destination=self.root/'replay'
        def restore(remote,target):
            old=target/'analysis/full_rl_performance_A/action_results/test_049.json'
            old.parent.mkdir(parents=True);old.write_text('historical action result')
            return {'files':1}
        with patch.object(results,'verify',return_value={}),patch.object(archive,'available',return_value=True),patch.object(archive,'extract',side_effect=restore):
            prepared=results.prepare('full_rl',destination)
        self.assertEqual(prepared['command'],'python full_rl_diagnostics.py frozen_run diagnostics')
        self.assertNotIn('/scratch/',prepared['command'])
        record=json.loads((destination/'prepared_profile.json').read_text())
        self.assertEqual(Path(record['local_outputs']),destination/'diagnostics')
        self.assertFalse((destination/'diagnostics').exists())
        self.assertEqual((destination/'frozen_run/analysis/full_rl_performance_A/action_results/test_049.json').read_text(),'historical action result')
        self.assertFalse(prepared['submitted'])


if __name__=='__main__':unittest.main()
