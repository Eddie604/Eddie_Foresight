from pathlib import Path
from hashlib import sha256
import tempfile,zipfile,subprocess,sys,shutil
files=sorted(p for p in Path('.').rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='MANIFEST.sha256')
idx=Path('MANIFEST.sha256')
idx.write_text(''.join(sha256(p.read_bytes()).hexdigest()+'  '+p.as_posix()+'\n' for p in files))
archive=Path('../Foresight-Triad.zip')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p in files+[idx]:z.write(p,'Triad/'+p.as_posix())
with tempfile.TemporaryDirectory() as d:
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        z.extractall(d)
    p=Path(d)/'Triad'
    subprocess.run(['sha256sum','-c','--quiet','MANIFEST.sha256','first.lock','second.lock','third.lock'],cwd=p,check=True)
    subprocess.run([sys.executable,'-B','smoke.py'],cwd=p,check=True)
for p in [Path('Foresight-Triad.pyz'),*Path('.').glob('Foresight-*.md'),Path('实验复核.html')]:shutil.copyfile(p,Path('..')/p)
print(len(files)+1,archive.stat().st_size)
