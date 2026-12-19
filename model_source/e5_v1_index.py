"""E5 v1 large, offline. All inputs are from the local supplied corpus.
Keep every available review represented and encode passage/query roles separately.
"""
import os,time,json
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1')
import numpy as np
from local_postings import N,DEV,OUT as L
from pinned_e5_large import OUT,NAME,REV,verify
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer
from threadpoolctl import threadpool_limits
from safetensors.torch import load_file
from transformers import BertConfig,BertModel
from setwise_train import pace
from pinned_bert import FOLDER as WORDPIECE

def pack(folder,*,fit=False):
    cache=OUT/('fit_inputs.npz' if fit else 'inputs.npz')
    if cache.exists():return
    assert (folder/'vocab.txt').read_bytes()==(WORDPIECE/'vocab.txt').read_bytes()
    tok=Tokenizer.from_file(str(folder/'tokenizer.json'))
    x=np.load(L.parent/'v444_base/pieces.npz')
    def group(fields,role,length):
        prefix=tok.encode(role+': ').ids[:-1]
        assert len(prefix)==3 and prefix[0]==101
        ans=np.zeros((len(fields[0]),length),'i')
        ans[:,:3]=prefix
        for j in range(len(ans)):
            a=3
            for field in fields:
                f=field[j]
                text=f[f>103]
                end=min(a+len(text),length-1)
                if end>a:
                    ans[j,a:end]=text[:end-a]
                    ans[j,end]=102
                    a=end+1
                if a>=length:break
            ans[j,max(3,a-1)]=102
        return ans
    # Five independent 60-token windows, chosen without knowledge of a candidate.
    q=x['review'][:N*5] if fit else x['review'][N*5:]
    w=x['idf']
    selected=[]
    for a in range(0,len(q),1024):
        t=q[a:a+1024]
        mass=w[t].clip(max=7.)
        cs=np.pad(mass.cumsum(1),((0,0),(1,0)))
        first=(cs[:,60:]-cs[:,:-60]).argmax(1)
        selected.append(t[np.arange(len(t))[:,None],first[:,None]+np.arange(60)])
    v=np.vstack(selected).reshape(-1,5,60)
    review=group([v[:,i] for i in range(5)],'query',308)
    if fit:
        assert len(review)==N
        np.savez(cache,fit=review)
        return
    docs=group([x['title'],x['body']],'passage',144)
    assert len(review)==4800 and len(docs)==50000
    np.savez(cache,query=review,passage=docs)
def model(folder):
    assert NAME=='intfloat/e5-large' and 'v2' not in NAME
    cfg=BertConfig.from_json_file(str(folder/'config.json'))
    cfg._attn_implementation='sdpa'
    with torch.device('meta'):
        net=BertModel(cfg)
    a=load_file(folder/'model.safetensors',device='cpu')
    pos=a.pop('embeddings.position_ids')
    assert torch.equal(pos,torch.arange(512).view(1,512))
    assert len(a)==391
    net.load_state_dict(a,strict=True,assign=True)
    net.embeddings.position_ids=pos
    net.embeddings.token_type_ids=torch.zeros_like(pos)
    return net.requires_grad_(False).eval().to('cuda',dtype=torch.float16)

@torch.inference_mode()
def index(*,fit=False,individual=None):
    folder=verify()
    pack(folder,fit=fit)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.32)
    while torch.cuda.mem_get_info()[0]<1400*1024**2:time.sleep(30.)
    torch.cuda.reset_peak_memory_stats()
    net=model(folder)
    print('E5 original loaded',NAME,REV,'MiB',int(torch.cuda.memory_allocated()/2**20),flush=True)
    if individual is None:
        stage=np.load(OUT/('fit_inputs.npz' if fit else 'inputs.npz'))
        fields=['fit'] if fit else ['query','passage']
    else:
        assert not fit and individual.shape==((DEV+4000)*5,96)
        stage={'individual':individual}
        fields=['individual']
    for field in fields:
        a=stage[field]
        dst=OUT/field
        dst.mkdir(exist_ok=True)
        lengths=np.count_nonzero(a,1)
        order=np.argsort(lengths,kind='stable')
        for j in range(0,len(a),1024):
            path=dst/f'{j}.npz'
            if path.exists():continue
            t=time.perf_counter()
            ix=order[j:j+1024]
            buf=[];cursor=0
            while cursor<len(ix):
                n=max(1,2048//int(lengths[ix[-1]]))
                r=ix[cursor:cursor+n]
                cursor+=len(r)
                tok=torch.as_tensor(a[r,:lengths[r[-1]]],device='cuda')
                mask=tok.ne(0)
                h=net(input_ids=tok,attention_mask=mask.long()).last_hidden_state
                mean=(h.float()*mask.unsqueeze(2)).sum(1)/mask.sum(1,keepdim=True)
                buf.append(F.normalize(mean).half().cpu().numpy())
            x=np.vstack(buf)
            np.testing.assert_allclose(np.linalg.norm(x.astype('f'),axis=1),1.,atol=.001)
            peak=torch.cuda.max_memory_allocated()/2**20
            tmp=dst/'partial.npz'
            np.savez(tmp,x=x,ix=ix,seconds=time.perf_counter()-t,peak=peak,revision=REV)
            os.replace(tmp,path)
            print(field,j+len(ix),round(time.perf_counter()-t,2),int(peak),flush=True)
            pace()
if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser()
    cli.add_argument('--fit',action='store_true',help='Only encode the disjoint fit queries')
    with threadpool_limits(2):index(fit=cli.parse_args().fit)
