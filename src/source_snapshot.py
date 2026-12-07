"""Snapshot shipped source files without references to deleted development scripts."""
from pathlib import Path
import hashlib,json,shutil

def snapshot_sources(root,run):
    root=Path(root);folder=Path(run)/'source';folder.mkdir(parents=True,exist_ok=True)
    paths=list(root.glob('*.py'))+list((root/'src').glob('*.py'))
    paths += [root/n for n in ['README.md','requirements.txt','physics_profile.json','.gitignore','third_party/supermimic/reset_sampling.py','third_party/supermimic/LICENSE']]
    hashes={}
    for p in sorted(set(paths)):
        if not p.is_file():continue
        relative=p.relative_to(root);target=folder/relative;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(p,target);hashes[relative.as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
    (folder/'manifest.json').write_text(json.dumps(hashes,indent=2),encoding='utf-8')
    return hashes
