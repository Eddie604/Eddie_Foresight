from bench import data
import zipfile
from pathlib import Path
bank=[{k:v for k,v in data('source'+str(i)).items() if k in ('M','K')} for i in range(3)]
with zipfile.ZipFile('Foresight-Triad.pyz','w',zipfile.ZIP_DEFLATED) as z:
    z.write('app.py','__main__.py');z.writestr('snapshots.py','bank='+repr(bank))
    for f in sorted(Path('solvers').glob('*.py')):z.write(f)
