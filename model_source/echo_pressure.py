"""Training-only diagnostic for repetition vs truly disjoint witnesses.
Return only aggregate directional derivatives and paired recovered pressure.
Neither the target nor the rival chosen for audit enters training files."""
import numpy as np
from scipy.special import softmax
from duel_relay_words import EDGES,design,threadpool_limits,sha,R
from duel_relay_route import dest
from rival_map import V,slate,read,record
from deep_route import lock

D=R/'support_structure'
D.mkdir(exist_ok=True)
FILE=D/'pressure.json'
NAMES=['unit','repeated','echo_share','coverage','distinct','concentrated','title_echo','phrase_echo']

def summarize(a):
    t=a[...,0].astype('f')/22
    used=a[...,1,None]&np.array([1,2,4,8,16],dtype='u1')>0
    count=used.sum(-1)
    mass=t.sum(1)
    extra=(count-1).clip(min=0)*t
    share=extra.sum(1)/(mass+extra.sum(1)).clip(min=1.)
    by=(used*t[...,None]).sum(1)
    # Number of independent review witnesses licensed by a different term.
    # Each observation may explain multiple terms, but each term has one owner.
    # Bipartite maximum matching cardinality via Hall deficiency, 31 subsets.
    deficiency=np.zeros(len(a),'i')
    for bits in range(1,32):
        n=((a[:,:,1]&bits)!=0).sum(1)
        deficiency=np.maximum(deficiency,bits.bit_count()-n)
    diversity=5-deficiency
    concentration=(by.max(1)/by.sum(1).clip(min=1.))
    return np.column_stack([mass,extra.sum(1),share,(by>0).sum(1),diversity,concentration,
                (extra*(a[:,:,2]&1)).sum(1),(extra*a[:,:,3]).sum(1)])

def run():
    g,f,tr,fold,_=design()
    a=np.load(slate('race'))
    q,p,k=(a[x] for x in ('q','p','k'))
    assert np.array_equal(q,np.tile(tr,2))
    gold=g[q]
    z=np.load(EDGES)
    keys,s=z['keys'],z['score']
    assert (np.diff(keys)>0).all()
    x=np.empty((len(s),len(NAMES)),'f')
    for j in range(0,len(s),50000):x[j:j+50000]=summarize(s[j:j+50000])
    use=q[:,None].astype('int64')*50000+p
    pos=np.searchsorted(keys,use).clip(max=len(keys)-1)
    assert np.array_equal(keys[pos[~k]],use[~k])
    src=read(dest('race').parent/'result.json')
    arms={}
    for n in ('race','link'):
        assert sha(dest(n))==src[n]['sha']
        a=np.load(dest(n))
        assert np.array_equal(q,a['q'])
        arms[n]=a['pred'][[0,-1]]
    w=np.load(dest('race'))
    now=arms['race'][0]
    same=~w['active']
    for b in [*arms['link'],arms['race'][1]]:
        same&=(now[:,:,None]==b[:,None,:]).any(2)
    last=np.where(same,np.arange(10),-1).max(1)
    tar=(p==gold[:,None])&~k
    kept=np.stack([t==gold[:,None] for m in arms.values() for t in m]).any((0,2))
    rank=np.take_along_axis(tar,np.load(lock('race'))['orders'][-1],1).argmax(1)+1
    hard=tar.any(1)&~kept&(rank>=21)&(rank<=50)&(last>=0)
    data={}
    for v,ix in zip(V,np.split(np.arange(len(q)),2)):
        r=ix[hard[ix]]
        rival=now[r,last[r]]
        t=x[pos[r,tar[r].argmax(1)]]
        u=x[pos[r,(p[r]==rival[:,None]).argmax(1)]]
        assert (rival!=gold[r]).all()
        diff=t-u
        entry={'n':len(r),'pairs':{tag:[int((d>1e-6).sum()),int((d< -1e-6).sum())]
                        for tag,d in zip(NAMES,diff.T)}}
        mass=diff[:,0]+diff[:,1]
        entry['remove_echo_win']=int(((mass<=0)&(diff[:,0]>0)).sum())
        entry['remove_echo_loss']=int(((mass>0)&(diff[:,0]<=0)).sum())
        print(v,'hard',len(r),entry['pairs'],'flip',entry['remove_echo_win'],entry['remove_echo_loss'],flush=True)
        rows=ix[tar[ix].any(1)]
        vals=x[pos[rows]]
        raw=w['values']
        for key,ref in [('combined',raw[0]),('duel',raw[-1])]:
            weights=softmax(np.where(k[rows],-np.inf,ref[rows]).astype(float),axis=1)
            e=np.einsum('bi,bij->bj',weights,vals)
            sd=np.sqrt(np.einsum('bi,bij->bj',weights,(vals-e[:,None,:])**2))
            effect=(vals[tar[rows]]-e)/np.maximum(sd,.25)
            info={}
            for tag,d in zip(NAMES,effect.T):
                margin=1.96*d.std(ddof=1)/np.sqrt(len(d))
                info[tag]=[float(d.mean()),float(d.mean()-margin),float(d.mean()+margin)]
            entry[key]=info
            print(v,key,np.round([a[0] for a in info.values()],4),flush=True)
        data[v]=entry
    if FILE.exists():assert read(FILE)==data
    else:record(FILE,data)

if __name__=='__main__':
    with threadpool_limits(2):run()
