"""Read preserved server files by their original paths, without SSH or execution."""
from pathlib import Path,PurePosixPath
import argparse,hashlib,json,os,posixpath,shutil,sqlite3
from contextlib import closing
from urllib.parse import quote
from src.artifact_paths import relocated_name

ROOT=Path(__file__).resolve().parents[2]
STORE=ROOT/'outputs/remote'

def native(path):
    path=Path(path).resolve()
    return Path('\\\\?\\'+str(path)) if os.name=='nt' else path

def database():
    path=STORE/'index.sqlite3'
    if not path.is_file():raise FileNotFoundError('The verified local server archive is not installed')
    db=sqlite3.connect('file:'+quote(path.as_posix(),safe='/:')+'?mode=ro',uri=True)
    db.row_factory=sqlite3.Row
    return db

def canonical(remote):
    remote=posixpath.normpath(str(remote))
    if not remote.startswith('/scratch/xp2239/'):
        raise ValueError('Expected a recorded project path below /scratch/xp2239')
    links_path=STORE/'links.json'
    links=json.loads(links_path.read_text()) if links_path.exists() else []
    for _ in range(12):
        match=next((r for r in sorted(links,key=lambda x:-len(x['path']))
                    if remote==r['path'] or remote.startswith(r['path']+'/')),None)
        if not match:return remote
        target=match['target']
        if not target.startswith('/'):target=posixpath.join(posixpath.dirname(match['path']),target)
        remote=posixpath.normpath(target+remote[len(match['path']):])
        if not remote.startswith('/scratch/xp2239/'):
            raise ValueError('Recorded link points outside the project archive: '+remote)
    raise ValueError('Recorded link cycle')

def copy_record(row,destination):
    destination=Path(destination)
    if native(destination).exists():raise FileExistsError(destination)
    archive=ROOT/relocated_name(row['archive_path'])
    if not archive.resolve().is_relative_to(STORE.resolve()):raise ValueError('Archive outside registered store')
    native(destination.parent).mkdir(parents=True,exist_ok=True)
    partial=destination.with_name(destination.name+'.partial')
    hasher=hashlib.sha256();remaining=row['bytes']
    with archive.open('rb') as source,native(partial).open('xb') as target:
        source.seek(row['offset'])
        while remaining:
            data=source.read(min(1024*1024,remaining))
            if not data:raise EOFError(row['remote_path'])
            target.write(data);hasher.update(data);remaining-=len(data)
    if hasher.hexdigest()!=row['sha256']:
        raise ValueError('Preserved bytes failed verification: '+row['remote_path'])
    native(partial).rename(native(destination))
    return destination

SELECT='SELECT f.*,a.path AS archive_path FROM files f JOIN archives a ON a.key=f.archive_key '

def descendants(prefix):
    """Escape literal path characters before using SQL LIKE."""
    return prefix.replace('\\','\\\\').replace('%','\\%').replace('_','\\_')+'/%'

def source(remote):
    """Return a verified cache copy. Original bundles and current code are read only."""
    remote=canonical(remote)
    with closing(database()) as db:row=db.execute(SELECT+'WHERE f.remote_path=?',(remote,)).fetchone()
    if row is None:raise FileNotFoundError('Remote input not in the verified local archive: '+remote)
    target=ROOT/'.cache/remote_inputs'/row['sha256']/PurePosixPath(remote).name
    if native(target).exists():
        with native(target).open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
        if actual!=row['sha256']:raise ValueError('Changed local input cache: '+str(target))
        return target
    return copy_record(row,target)

def available(remote):
    if not (STORE/'index.sqlite3').exists():return False
    remote=canonical(remote).rstrip('/')
    with closing(database()) as db:
        return db.execute("SELECT 1 FROM files WHERE remote_path=? OR remote_path LIKE ? ESCAPE '\\' LIMIT 1",(remote,descendants(remote))).fetchone() is not None

def extract(prefix,destination):
    """Restore files and project-local links into a new isolated run directory."""
    original=str(prefix).rstrip('/');prefix=canonical(original).rstrip('/')
    destination=Path(destination).resolve()
    if destination.exists():raise FileExistsError('Restore destination must be new: '+str(destination))
    requests=[(prefix,'')]
    links_path=STORE/'links.json'
    links=json.loads(links_path.read_text()) if links_path.exists() else []
    for link in links:
        if link['path'].startswith(prefix+'/'):
            try:target=canonical(link['path'])
            except ValueError:continue
            requests.append((target,link['path'][len(prefix)+1:]))
    planned={}
    with closing(database()) as db:
        for remote_base,local_base in requests:
            for row in db.execute(SELECT+"WHERE f.remote_path=? OR f.remote_path LIKE ? ESCAPE '\\'",(remote_base,descendants(remote_base))):
                relative=row['remote_path'][len(remote_base):].lstrip('/')
                if local_base:relative=posixpath.join(local_base,relative)
                if not relative:relative=PurePosixPath(remote_base).name
                path=PurePosixPath(relative)
                if path.is_absolute() or '..' in path.parts:raise ValueError('Unsafe restored path')
                if relative in planned and planned[relative]['sha256']!=row['sha256']:raise ValueError('Conflicting archived paths')
                planned[relative]=dict(row)
    if not planned:raise FileNotFoundError(prefix)
    total=sum(row['bytes'] for row in planned.values())
    ancestor=destination.parent
    while not ancestor.exists():ancestor=ancestor.parent
    if shutil.disk_usage(ancestor).free < total+1024**3:raise OSError('Insufficient free disk space')
    destination.mkdir(parents=True)
    for rel,row in planned.items():copy_record(row,destination/Path(*PurePosixPath(rel).parts))
    receipt={'remote_prefix':original,'resolved_prefix':prefix,'files':len(planned),'bytes':total,
             'sha256':{rel:row['sha256'] for rel,row in planned.items()},'training_started':False}
    (destination/'local_restore_manifest.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
    return {'directory':str(destination),'files':len(planned),'bytes':total,'training_started':False}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['locate','extract'])
    p.add_argument('remote_path');p.add_argument('--output',type=Path);args=p.parse_args()
    if args.action=='extract':
        if args.output is None:p.error('extract requires --output')
        print(json.dumps(extract(args.remote_path,args.output),indent=2))
    else:print(source(args.remote_path))

if __name__=='__main__':main()
