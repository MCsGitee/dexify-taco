"""Resolve prepared-data directories relative to their manifest, preserving order."""
from pathlib import Path
import copy,json

def resolve_directory(value,base):
    path=Path(value).expanduser()
    return str((path if path.is_absolute() else Path(base)/path).resolve())

def load_manifest(folder):
    folder=Path(folder).expanduser().resolve();manifest=json.loads((folder/'packed_manifest.json').read_text(encoding='utf-8'))
    manifest=copy.deepcopy(manifest)
    for row in manifest['objects']:
        row['directory']=resolve_directory(row['directory'],folder)
        for branch in row.get('branches',[]):branch['directory']=resolve_directory(branch['directory'],folder)
    return manifest
