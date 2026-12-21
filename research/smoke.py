from bench import *
import subprocess
for name in ['probe','court','tri','transplant','kernel','rules']:
    p=subprocess.Popen([sys.executable,'-B','Foresight-Triad.pyz','--model',name,'--pipe'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    def send(z):print(json.dumps(z),file=p.stdin,flush=True)
    r=random.Random(2432)
    for i in range(3):
        fn=source(r);j,k,init=context(fn,r);q=set();left=18
        send(dict(axes=[j,k],initial=list(init.items())))
        while True:
            y=json.loads(p.stdout.readline())
            if 'ready' in y:break
            x=tuple(y['ask']);assert x not in q and x not in init
            q.add(x);left-=y['price'];send(fn(x))
        assert 0<=left==y['credits_left']
        send(test(j,k,q,r))
        v=json.loads(p.stdout.readline())
        assert len(v['predictions'])==96 and v['credits']==18-left
    p.stdin.close();assert p.wait()==0
    print(name,'PASS')
