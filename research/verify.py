import subprocess,sys,resource,time,json
from pathlib import Path
out=[]
for step in ['bench.py','develop.py','run.py','reserve.py','notes/audit/check.py']:
    t=time.monotonic();r=resource.getrusage(resource.RUSAGE_CHILDREN)
    result=subprocess.run([sys.executable,'-B',step],check=True,stdout=subprocess.PIPE,text=True)
    z=resource.getrusage(resource.RUSAGE_CHILDREN)
    row=dict(step=step,wall=time.monotonic()-t,cpu=z.ru_utime+z.ru_stime-r.ru_stime-r.ru_utime,highwater=z.ru_maxrss,last=result.stdout[-400:])
    print(row,flush=True);out.append(row)
if not Path('out/replay.json').exists():Path('out/replay.json').write_text(json.dumps(out,indent=1))
