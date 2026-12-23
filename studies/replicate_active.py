"""Independent replication. Run once from repo with PYTHONPATH=. python studies/replicate_active.py.
Only imports the system being tested inside workers. Noise is paired by call number.
"""
import os
for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
from pathlib import Path
import hashlib, json, math, traceback, itertools, multiprocessing, sys
import numpy as np

# Equations in reduced units. Last column is a common absolute error limit per scalar.
CASES = {
    "rectangle": ((.4,2.),(.4,2.),.001),
    "capacitor": ((.4,2.),(.4,2.),.004),
    "ellipse": ((1.55,2.4),(.25,1.4),.002),
    "annuity": ((.01,.18),(1.,12.),.006),
    "bernoulli": ((.065,.935),(.065,.935),.003),
    "queue": ((.15,1.),(1.1,2.),.003),
    "radiation": ((1.,5.),(.65,1.75),.004),
    "tiling": ((2.,7.),(2.,7.),.02),
}
SEEDS=(1463,2179,6883,9371)
ARMS=("guarded","adaptive","fixed","random")
SETS=("inside","rim","exterior")
BUDGET=40
TOL=.005
N=1536
def truth(case,x):
    a,b=x.T
    if case=="rectangle":  # sheet area and perimeter
        z=a*b,2*(a+b)
    elif case=="capacitor": # charge and stored energy from C,V
        z=a*b,.5*a*b**2
    elif case=="ellipse": # ellipse area and eccentricity, major and minor radii
        z=np.pi*a*b,np.sqrt(1-(b/a)**2)
    elif case=="annuity": # unit deposit per period at period end, future & present values
        factor=np.log1p(a)*b
        z=np.expm1(factor)/a,-np.expm1(-factor)/a
    elif case=="bernoulli": # cross entropy and KL in nats from Bernoulli a to b
        h=-a*np.log(b)-(1-a)*np.log1p(-b)
        z=h,h+a*np.log(a)+(1-a)*np.log1p(-a)
    elif case=="queue": # M/M/1 arrival & service rates, mean population and time in system
        z=a/(b-a),1/(b-a)
    elif case=="radiation": # Planck spectrum in frequency and temperature derivative
        f=1/np.expm1(a/b)
        z=a**3*f,a**4*f*(1+f)/b**2
    elif case=="tiling": # whole aligned unit squares that fit, and scrap area
        k=np.floor(a)*np.floor(b)
        z=k,a*b-k
    else:
        raise KeyError(case)
    return np.column_stack(z)

def dataset(case,seed):
    c=list(CASES).index(case)
    ra,rb,rc,rd=[np.random.default_rng([seed,c,tag]) for tag in range(4)]
    bounds=np.asarray(CASES[case][:2])
    eps=CASES[case][2]
    def scale(u):
        return bounds[:,0]+u*(bounds[:,1]-bounds[:,0])
    # Correlated Latin hypercube. Every marginal stratum represented once.
    p,q=ra.normal(size=(2,48))
    rho=(.91,-.91,.45,-.45)[SEEDS.index(seed)]
    ranks=np.column_stack((p,p*rho+q*np.sqrt(1-rho**2))).argsort(axis=0).argsort(axis=0)
    x=scale(.15+.70*(ranks+ra.random((48,2)))/48)
    y=truth(case,x)+rb.uniform(-eps,eps,(48,2))
    noise=rc.uniform(-eps,eps,(BUDGET,2))
    # Uniform held-out locations. The rim can be probed. The exterior cannot.
    def shell(lo,hi,inner):
        while True:
            u=rd.uniform(lo,hi,(20*N,2))
            keep=u[np.max(abs(u-.5),axis=1)>inner]
            if len(keep)>=N: return scale(keep[:N])
    test=[scale(rd.uniform(.15,.85,(N,2))),shell(0.,1.,.35),shell(-.04,1.04,.50)]
    return x,y,bounds,eps,noise,[(t,truth(case,t)) for t in test]

def diagnostics(m):
    # Scalar metadata only. Avoid dumping fitted coefficients or training arrays.
    def prune(z,level):
        if level>5:return None
        if isinstance(z,np.generic):z=z.item()
        if isinstance(z,(bool,int,str)):return z
        if isinstance(z,float):return z if math.isfinite(z) else str(z)
        if isinstance(z,dict):
            return {str(k):w for k,v in z.items() if (w:=prune(v,level+1)) is not None} or None
        if isinstance(z,(list,tuple)) and len(z)<=10:
            return [prune(v,level+1) for v in z]
    return prune({"stats":m.get("stats",{}), "reasons":m.get("admission",{}).get("reasons")},0)

def trial(job):
    case,seed,arm=job
    row=dict(case=case,seed=seed,arm=arm,probes=[],scores={})
    try:
        from rinko.admission import run,predict
        x,y,bounds,eps,noise,tests=dataset(case,seed)
        row["rho"]=float(np.corrcoef(x.T)[0,1])
        violation=[]
        def oracle(a,b):
            ab=np.asarray([float(a),float(b)])
            i=len(row["probes"])
            if i>=BUDGET or not ((ab>=bounds[:,0])&(ab<=bounds[:,1])).all():
                violation.append(str((i,ab)))
                raise ValueError("illegal probe "+violation[-1])
            row["probes"].append(ab.tolist())
            return tuple((truth(case,ab[None,:])[0]+noise[i]).tolist())
        m=run(x.copy(),y.copy(),oracle=oracle,bounds=bounds.tolist(),epsilon=eps,seed=int(seed),arm=arm)
        row["meta"]=diagnostics(m)
        if violation or len(row["probes"])!=BUDGET:
            raise ValueError(f"invalid budget or bounds {violation}, {len(row['probes'])} probes")
        for name,(t,z) in zip(SETS,tests):
            yp=np.asarray(predict(m,t),dtype=float)
            if yp.shape!=z.shape:raise ValueError(f"prediction shape {yp.shape}")
            e=np.sqrt(np.mean((yp-z)**2,axis=0))/np.std(z,axis=0)
            if not np.isfinite(e).all():raise ValueError("nonfinite score")
            row["scores"][name]=dict(channels=e.tolist(),mean=float(e.mean()))
    except Exception:
        row["error"]=traceback.format_exc()
    return row

def summarize(rows):
    out={}
    for part in SETS:
        scores={(r["case"],r["seed"],r["arm"]):r["scores"].get(part,{}).get("mean",math.inf) for r in rows}
        def gather(arm,cases):
            return [scores[case,s,arm] for case in cases for s in SEEDS]
        def stats(v):
            valid=[x for x in v if math.isfinite(x)]
            return dict(mean=float(np.mean(valid)) if valid else None,median=float(np.median(valid)) if valid else None,
                        le05=sum(x<=.05 for x in v),le20=sum(x<=.2 for x in v),failed=len(v)-len(valid),n=len(v))
        def wtl(a,b):
            d=[(1 if x+TOL<y else -1 if y+TOL<x else 0) for x,y in zip(gather(a,CASES),gather(b,CASES))]
            return [d.count(i) for i in (1,0,-1)]
        out[part]=dict(total={a:stats(gather(a,CASES)) for a in ARMS},
                  by_case={c:{a:stats(gather(a,[c])) for a in ARMS} for c in CASES},
                  wtl={f"{a}/{b}":wtl(a,b) for a,b in itertools.combinations(ARMS,2)},
                  above20=[(c,s,a,e if math.isfinite(e) else None) for (c,s,a),e in scores.items() if e>.20])
    return out

if __name__=="__main__":
    script=Path(__file__).resolve()
    digest=hashlib.sha256(script.read_bytes()).hexdigest()
    raw=script.with_suffix(".jsonl")
    report=script.with_suffix(".json")
    jobs=list(itertools.product(CASES,SEEDS,ARMS))
    rows=[]
    with raw.open("x") as f,multiprocessing.get_context("spawn").Pool(4) as pool:
        for row in pool.imap(trial,jobs):
            f.write(json.dumps(row,allow_nan=False,ensure_ascii=False)+"\n")
            f.flush()
            rows.append(row)
            if len(rows)%8==0:print(len(rows),len(jobs),flush=True)
    summ=summarize(rows)
    with report.open("x") as f:
        json.dump(dict(sha256=digest,numpy=np.__version__,python=sys.version,results=summ),f,indent=2,allow_nan=False)
        f.write("\n")
    for part,v in summ.items():
        print(part,v["total"],v["wtl"],flush=True)
