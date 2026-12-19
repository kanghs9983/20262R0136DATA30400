"""Measure catalog style and a factorized five-observation event law.
No IDs, ranks, other queries, memory fields, or review text in the life model."""
import json,re,time
from pathlib import Path
import numpy as np
from bridge_embed import save, R, N
from strong_bank import design,sha

D=R/'lifecycle_oof'
D.mkdir(exist_ok=True)
B=10
# Cohort of earliest observation, remaining span conditional on that cohort,
# and readership/censoring conditional on cohort. No launch date is assumed.
SPAN=4
ACT=5

def style(s):
    text=s.strip()
    n=len(text)
    a=re.findall(r'\w+|[^\w\s]',text)
    result=[float(not n),np.log1p(n),min(1.,n/200),min(1.,n/500),max(0,n-500)/500,
            np.log1p(len(a)),np.log1p(len(set(a))),len(set(a))/max(1,len(a)),
            np.log1p(max([len(w) for w in a]+[0])),float(n>0 and text[-1]=='.')]
    for p in (r'\d+',r'\d+\.\d+',r'[a-z]',r'[A-Z]',r'\b[A-Z]{2,}\b',r'\b[A-Z][a-z]+',r'[^\x00-\x7f]',
              r"""["'°,]""",r'[;:]',r'[\(\)\[\]]',r'[|/&]',r'[-–]',r'[!?]',r'[☀-➿]',r'[®™©]',
              r'<[^>]+>',r'[\n\r]',r'\s\s+',r'\b\w*\d\w*[A-Za-z]\w*\b',r'\b\d+\s?(?:mm|inch|oz|cm|ft)\b'):
        ct=len(re.findall(p,text))
        result.extend([np.log1p(ct),ct/max(1,n)])
    yrs=[int(x) for x in re.findall(r'\b(?:19[89]\d|20[012]\d)\b',text) if int(x)<=2025]
    result.extend([float(bool(yrs)),(max(yrs,default=2016)-2016)/10])
    return result

def summarize(row):
    title,features,desc,store=(row[s] for s in ['title','features','description','store'])
    def token(s):return set(re.findall(r'\w+',s.casefold()))
    a,b,c,d=map(token,(title,features,desc,store))
    align=[len(x&y)/max(1,len(x)) for x,y in ((a,b),(a,c),(b,c),(c,b),(d,a),(d,b))]
    return style(title)+style(features)+style(desc)+style(store)+align

def events(meta,donor):
    age=np.sort(meta[:,:,0],axis=1)
    start=age[:,0]
    span=age[:,-1]-age[:,0]
    vote=meta[:,:,2]
    def quantile(z,fit,bins):
        return np.searchsorted(np.quantile(z[fit],np.arange(1,bins)/bins),z)
    early=quantile(start,donor,B)
    duration=np.empty(len(early),'i')
    count=np.empty_like(duration)
    # Explicit mass on zero votes, then a conditional distribution of nonzero activity.
    total=vote.sum(1)
    for k in range(B):
        mask=early==k
        use=mask&donor
        duration[mask]=quantile(span,use,SPAN)[mask]
        count[mask]=np.where(total>0,1+quantile(total,use&(total>0),ACT-1),0)[mask]
    return np.column_stack([early,duration,count])

def describe(g,meta):
    slate=np.load(R/'domain_bridge/slate_train.npz')
    q,p,k,s=[slate[t] for t in ('q','p','k','prior')]
    assert q.max()<N
    j=np.arange(len(q))
    label=p[:,:50]==g[q,None]
    y=label.argmax(1)
    target=k[j,y]
    gap=np.abs(s[:,:50]-s[j,y,None])
    gap[(k[:,:50]!=target[:,None])|label]=np.inf
    other=p[j,gap.argmin(1)]
    eligible=(y>=5)&label.any(1)&~target&(gap.min(1)<.2)
    items=json.loads(Path('data/catalog.json').read_bytes())
    yr=np.median(meta[q,:,0],1)
    out={}
    for key in ('title','features','description'):
        x=np.array([len(i[key]) for i in items])
        if key=='description':x=(x==0).astype('i')
        diff=x[g[q]]-x[other]
        out[key]=[]
        for mask in [np.ones(len(q),bool),yr<17000,yr>=18500]:
            take=mask&eligible&(diff!=0)
            out[key].append([int(take.sum()),float((diff[take]>0).mean())])
    out['cold_pairs']=int(eligible.sum())
    return out,items

def build():
    path=D/'fields.npz'
    if path.exists():return
    t=time.perf_counter()
    g,f,tr,_,_=design()
    meta=np.load(R/'v332_family/local.npz')['meta'][:N]
    assert np.isfinite(meta).all()
    desc,items=describe(g,meta)
    print('matched cold comparisons',desc['cold_pairs'],desc['description'],flush=True)
    assert len(items)==50000 and meta.shape==(N,5,4)
    x=np.asarray([summarize(row) for row in items],dtype='f')
    x=((x-x.mean(0))/np.maximum(.001,x.std(0))).clip(-4,4)
    y=events(meta,f[:N]==0)
    assert np.isfinite(x).all() and y.min()==0
    save(path,x=x,y=y,donor=np.where(f[:N]==0)[0],seconds=time.perf_counter()-t,
         slate=sha(R/'domain_bridge/slate_train.npz'))
    (D/'matched.json').write_text(json.dumps(desc,indent=2),encoding='utf8')
    print('sizes',x.shape,y.shape,round(time.perf_counter()-t,1))
if __name__=='__main__':build()
