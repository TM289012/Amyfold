import sys, csv, math, random, itertools
import openpyxl
elife, mckay = sys.argv[1], sys.argv[2]
ws = openpyxl.load_workbook(elife, read_only=True)['1 aa change']
rows = ws.iter_rows(values_only=True)
hdr = [str(h) for h in next(rows)]
iP, iS = hdr.index('Pos'), hdr.index('STOP')
cols = {k: hdr.index(k) for k in ('nscore1','nscore2','nscore3','nscore')}
rep = {k: {} for k in cols}
for r in rows:
    if r[iP] is None or str(r[iS]).upper()=='TRUE': continue
    try: p=int(r[iP])
    except (TypeError,ValueError): continue
    for k,i in cols.items():
        if r[i] is not None:
            try: rep[k].setdefault(p,[]).append(float(r[i]))
            except (TypeError,ValueError): pass
sta={}
with open(mckay) as fh:
    for row in csv.DictReader(l for l in fh if not l.startswith(('#','"#'))):
        try: sta.setdefault(int(row['pos']),[]).append(float(row['fitness']))
        except (TypeError,ValueError,KeyError): pass
def rank(x):
    o=sorted(range(len(x)),key=lambda i:x[i]); r=[0.]*len(x); i=0
    while i<len(o):
        j=i
        while j+1<len(o) and x[o[j+1]]==x[o[i]]: j+=1
        for k in range(i,j+1): r[o[k]]=(i+j)/2.+1
        i=j+1
    return r
def pear(a,b):
    n=len(a); ma,mb=sum(a)/n,sum(b)/n
    va=math.sqrt(sum((v-ma)**2 for v in a)); vb=math.sqrt(sum((v-mb)**2 for v in b))
    return float('nan') if va==0 or vb==0 else sum((a[i]-ma)*(b[i]-mb) for i in range(n))/(va*vb)
def sp(a,b): return pear(rank(a),rank(b))
def ci(a,b,n=10000,seed=37):
    rng=random.Random(seed); N=len(a); v=[]
    for _ in range(n):
        idx=[rng.randrange(N) for _ in range(N)]
        r=sp([a[i] for i in idx],[b[i] for i in idx])
        if r==r: v.append(r)
    v.sort(); return v[int(.025*len(v))], v[int(.975*len(v))]
def absm(d,p): return sum(abs(v) for v in d[p])/len(d[p])
def sgnm(d,p): return sum(d[p])/len(d[p])
pos=sorted(set(rep['nscore'])&set(sta))
pos=[p for p in pos if len(rep['nscore'][p])>=3 and len(sta[p])>=3
     and all(p in rep[k] and len(rep[k][p])>=3 for k in cols)]
print(f'{len(pos)} positions usable in all three replicates and both assays\n')
print('WITHIN the nucleation assay, replicate against replicate')
wi=[]
for a,b in itertools.combinations(('nscore1','nscore2','nscore3'),2):
    xa=[absm(rep[a],p) for p in pos]; xb=[absm(rep[b],p) for p in pos]
    r=sp(xa,xb); lo,hi=ci(xa,xb); wi.append(r)
    xs=[sgnm(rep[a],p) for p in pos]; ys=[sgnm(rep[b],p) for p in pos]
    print(f'  {a} vs {b}:  |eff| rho = {r:+.3f} [{lo:+.3f},{hi:+.3f}]   signed = {sp(xs,ys):+.3f}')
print(f'  mean within-assay |eff| reliability = {sum(wi)/len(wi):+.3f}')
print('\nBETWEEN assays, nucleation against stability')
for lab,key in (('nscore1 (what the paper uses)','nscore1'),
                ('nscore  (merged, more precise)','nscore')):
    xa=[absm(rep[key],p) for p in pos]; ya=[absm(sta,p) for p in pos]
    r=sp(xa,ya); lo,hi=ci(xa,ya)
    xs=[sgnm(rep[key],p) for p in pos]; ys=[-sgnm(sta,p) for p in pos]
    rs=sp(xs,ys); slo,shi=ci(xs,ys)
    print(f'  {lab}:')
    print(f'      |eff|  rho = {r:+.3f} [{lo:+.3f},{hi:+.3f}]')
    print(f'      signed rho = {rs:+.3f} [{slo:+.3f},{shi:+.3f}]')
