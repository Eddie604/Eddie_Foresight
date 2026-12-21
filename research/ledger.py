from analysis import *
import re
def ledger():
    out=[];memos=[]
    def savegroup(n,z,proc):
        out.append(dict(name=n,runs=len(z),asked=sum(len(x['q']) for x in z),lab=sum(len(x['q'])+16 for x in z),credits=sum(16+x['credits'] for x in z),errors=sum(x['err'] for x in z),wrappercpu=proc,modelcpu=sum(x['ns'] for x in z)/1e9,devicecpu=sum(x['device'] for x in z)/1e9,storage=sum(x['size'] for x in z)/1024,operations=sum(.25*(16+x['credits'])+.01*x['size']/1024 for x in z)+20*proc))
    for s in ['equip','discrete','process','unseen','closure']:
        for f in range(8):
            o=data(s+str(f));z=[v for x in o['rows'] for v in x['res'].values()]
            savegroup(s+str(f),z,o['cpu']/1e9)
            for row in o['rows']:
                for m,x in row['res'].items():
                    memos.append([s,f,m,x['err'],fee(x),x['credits'],x['size'],row['i'],row['sw']])
    for key in ['source0','source1','source2','dev']:
        o=data(key);savegroup(key,o['rows'],o['cpu']/1e9)
    for f in Path('notes/pilot').glob('*.gz'):
        o=json.loads(gzip.decompress(f.read_bytes()));savegroup('pilot'+f.stem,o['rows'],o['cpu']/1e9)
    write('ledger',out)
    for k in (40,len(out)):
        print(k,{n:round(sum(x[n] for x in out[:k]),4) for n in out[0] if n!='name'})
    print('replays',sum(x['cpu'] for x in json.load(open('out/replay.json'))))
    for log in ['main','reserve','final','finalreplay']:
        s=Path('out/'+log+'.log').read_text();print(log,s.splitlines()[0],s.splitlines()[-1][:145])
    rows=[]
    for s in ['main','reserve','closure']:
        z=[v for v in memos if v[0] in dict(main=['equip','process','discrete'],reserve=['unseen'],closure=['closure'])[s]]
        for m in ['rules.live','rules.cold','T111','kernel.live','court.live','probe.live']:
            a=[v for v in z if v[2]==m]
            if not a:continue
            sw={tuple(v[:2]):v[-2] for v in a if v[-1]}
            windows={str(i):fmean(v[3] for v in a if v[-2]-sw[tuple(v[:2])]==i) for i in range(-2,5)}
            rows.append(dict(stage=s,method=m,**windows))
        for r in range(3):
            t=out[40+r]['operations'];V={n:sum(v[4] for v in z if v[2]=='P'+str(r)+n) for n in ('A','C','B','D')}
            print(s,r,'netCA',V['A']-V['C']-t,'netDB_sharedK',V['B']-V['D'])
    write('switch',rows)
if __name__=='__main__':ledger()
