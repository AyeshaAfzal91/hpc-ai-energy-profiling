import os, re, sys, csv
ROOT = sys.argv[1]; OUT = sys.argv[2]
rows = []
def avg_power(path, thr):
    vals=[]; allp=[]; n=0
    with open(path, errors='ignore') as f:
        for line in f:
            if line.lower().startswith('timestamp'): continue
            parts=[p.strip() for p in line.split(',')]
            if len(parts)<3: continue
            mp=re.search(r'([0-9.]+)',parts[1]); mu=re.search(r'([0-9.]+)',parts[2])
            if not mp or not mu: continue
            p=float(mp.group(1)); u=float(mu.group(1)); allp.append(p)
            if u>=thr: vals.append(p)
    if not vals: return None, 0, max(allp) if allp else None
    return sum(vals)/len(vals), len(vals), max(vals)
def amber_perf(p):
    t=open(p,errors='ignore').read()
    # rule of the dataset's own parser: steady-state block if it spans >=76000 steps, else all steps
    last=re.findall(r'Average timings for last\s+(\d+)\s+steps:.*?ns/day\s*=\s*([0-9.]+)',t,flags=re.S)
    v=[float(x) for n,x in last if int(n)>=76000]
    if v: return v[-1]
    b=re.findall(r'Average timings for all steps:.*?ns/day\s*=\s*([0-9.]+)',t,flags=re.S)
    return float(b[-1]) if b else None
def gmx_perf(p):
    t=open(p,errors='ignore').read()
    m=re.findall(r'Performance:\s+([0-9.]+)',t)
    return float(m[-1]) if m else None
def fs_perf(p):
    t=open(p,errors='ignore').read()
    m=re.findall(r'SGFLOPS=([0-9.]+);DGFLOPS=([0-9.]+)',t)
    if not m: return None, None
    s,d=map(float,m[-1]); return (d,'fp64') if d>0 else ((s,'fp32') if s>0 else (0.0,'none'))
for d in sorted(os.listdir(ROOT)):
    m=re.match(r'^(AMBER|Gromacs|FIRESTARTER)-(A40|A100|H100|H200)-(frequency|powercap)$',d)
    if not m: continue
    code,gpu,mode=m.groups(); code={'Gromacs':'GROMACS'}.get(code,code)
    for s in sorted(os.listdir(os.path.join(ROOT,d))):
        sd=os.path.join(ROOT,d,s)
        if not os.path.isdir(sd): continue
        nums=re.findall(r'\d+',s); setting=int(nums[-1]) if nums else None
        files=os.listdir(sd)
        for pl in files:
            if not pl.endswith('_powerlog.csv'): continue
            stem=pl[:-len('_powerlog.csv')]
            if code=='FIRESTARTER':
                bench='FIRESTARTER'
                fo=[f for f in files if f.endswith('.fsout')]
                perf,prec=fs_perf(os.path.join(sd,fo[0])) if fo else (None,None)
                pw,n,mx=avg_power(os.path.join(sd,pl),95.0); job=fo[0] if fo else ''
                rows.append(dict(code=code,gpu=gpu,mode=mode,bench=bench,setting=setting,power=pw,perf=perf,n=n,maxp=mx,job=job,prec=prec,dir=d)); continue
            KN=['FactorIX_NVE','FactorIX_NPT','JAC_NVE','JAC_NPT','Cellulose_NVE','Cellulose_NPT','STMV_NVE','STMV_NPT','nucleosome','TRPCage','myoglobin','2md_start0','FL_md1_berendsen','PI_large_test','eag1','rnanvt','stmv_pme_nvt']
            mm=[k for k in KN if stem.startswith(k+'_')]
            if not mm: print('UNKNOWN',sd,pl); continue
            bench=max(mm,key=len)
            # find matching perf file
            cand=[f for f in files if f.startswith(bench+'_') and (f.endswith('.mdout') or f.endswith('.out') or f.endswith('_perflog.log'))]
            cand.sort(key=lambda c:(0 if c.endswith('.mdout') else 1 if c.endswith('_perflog.log') else 2))
            # avoid prefix collisions (e.g. Cellulose_NPT vs Cellulose_NVE ok by underscore)
            perf=None; job=''; filetype=''
            for c in cand:
                rest=c[len(bench)+1:]
                if c.endswith('.mdout'):
                    if re.match(r'^(H\d+|A\d+)',rest) or re.match(r'^[A-Za-z0-9-]+\.\d+\.mdout$',rest):
                        perf=amber_perf(os.path.join(sd,c)); job=c.split('.')[-2]; filetype='amber'; break
                elif c.endswith('_perflog.log') or c.endswith('.out'):
                    rest2=c[len(bench)+1:]
                    if not (re.match(r'^\d',rest2) or rest2.startswith('_')): continue
                    perf=gmx_perf(os.path.join(sd,c)); job=c.rsplit('-',1)[-1][:-4]; filetype='gmx'; break
            pw,n,mx=avg_power(os.path.join(sd,pl),85.0)
            rows.append(dict(code=code,gpu=gpu,mode=mode,bench=bench,setting=setting,power=pw,perf=perf,n=n,maxp=mx,job=job,prec=filetype,dir=d))
with open(OUT,'w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(len(rows))
