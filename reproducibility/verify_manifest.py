"""Verify the release manifest, without requiring non-standard Python packages."""
import hashlib,json,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
manifest=json.loads((root/'reproducibility/manifest.json').read_text())
errors=[]
for rel,expected in manifest['files'].items():
    file=root/rel
    if not file.is_file():errors.append('MISSING '+rel)
    elif hashlib.sha256(file.read_bytes()).hexdigest()!=expected:errors.append('HASH MISMATCH '+rel)
if errors:
    print('\n'.join(errors));sys.exit(1)
print(f'PASS: {len(manifest["files"])} files match SHA-256 manifest.')
