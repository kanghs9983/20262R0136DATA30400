"""ColBERTv2 local multi-vector encoding using cached WordPiece IDs."""
import json
import string
import time
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import load_file
from transformers import BertConfig,BertModel

from colbert_local import ROOT,OUT,checkpoint
from sparse_memory_encode import load_tokens
from splade_full_mining import split


def pack(tokens,doc,vocab):
    pad,cls,sep,mask=[vocab.index(s) for s in ("[PAD]","[CLS]","[SEP]","[MASK]")]
    out=np.full((len(tokens),tokens.shape[1]+3),pad,np.int64)
    out[:,0]=cls
    out[:,1]=vocab.index("[unused1]" if doc else "[unused0]")
    out[:,2:-1]=tokens
    length=(tokens!=pad).sum(1)
    out[np.arange(len(out)),length+2]=sep
    valid=out!=pad
    if not doc:
        out[~valid]=mask
    return out,valid


def reviews(rv,idf,pad):
    # One contiguous IDF-dense span per review, chosen independently of the candidate.
    rv=rv.reshape(-1,rv.shape[-1])
    weight=np.sqrt(idf[rv]+.15)*(rv!=pad)
    cs=np.pad(weight,((0,0),(1,0))).cumsum(1)
    starts=np.argmax(cs[:,29:]-cs[:,:-29],1)
    return np.take_along_axis(rv,starts[:,None]+np.arange(29),axis=1)


@torch.inference_mode()
def run(official=None,folder=OUT):
    checkpoint()
    torch.set_num_threads(4)
    folder.mkdir(exist_ok=True)
    meta=json.loads((ROOT/"artifact.metadata").read_bytes())
    assert meta["query_maxlen"]==32 and meta["dim"]==128 and not meta["attend_to_mask_tokens"]
    cfg=BertConfig.from_json_file(str(ROOT/"config.json"))
    model=BertModel(cfg)
    weights=load_file(ROOT/"model.safetensors")
    model.load_state_dict({k[5:]:v for k,v in weights.items()
                           if k.startswith("bert.") and k!="bert.embeddings.position_ids"})
    model.eval().half().cuda()
    proj=weights["linear.weight"].cuda().half()
    vocab=(ROOT/"vocab.txt").read_text(encoding="utf8").splitlines()
    punctuation=np.array([vocab.index(s) for s in string.punctuation])
    ids,rv,docs,idf,special=load_tokens()
    assert np.array_equal(ids,split()[0])
    assert list(special)==[vocab.index(t) for t in ("[PAD]","[CLS]","[SEP]")]
    query=reviews(rv[16000:] if official is None else official,idf,int(special[0]))
    for name,source,batch in (("reviews",query,128),("docs",docs,64)):
        doc=name=="docs"
        if doc and official is not None:
            continue
        for start in range(0,len(source),5000):
            path=folder/f"{name}_{start:06}.npz"
            if path.exists():
                continue
            torch.cuda.reset_peak_memory_stats()
            t=time.perf_counter()
            x,valid=pack(source[start:start+5000],doc,vocab)
            active=valid&~np.isin(x,punctuation) if doc else np.ones_like(valid)
            parts=[]
            for i in range(0,len(x),batch):
                sl=slice(i,i+batch)
                h=model(input_ids=torch.as_tensor(x[sl],device="cuda"),
                        attention_mask=torch.as_tensor(valid[sl],device="cuda")).last_hidden_state
                z=F.normalize(F.linear(h,proj).float(),dim=2)
                z*=torch.as_tensor(active[sl],device="cuda")[:,:,None]
                parts.append(z.half().cpu().numpy())
            vectors=np.vstack(parts)
            assert np.isfinite(vectors).all()
            elapsed=time.perf_counter()-t
            peak=torch.cuda.max_memory_allocated()/2**20
            with path.with_suffix(".tmp").open("wb") as out:
                np.savez(out,value=vectors,valid=active,seconds=elapsed,peak=peak)
            path.with_suffix(".tmp").replace(path)
            print(name,start+len(x),round(elapsed,2),round(peak),flush=True)


if __name__=="__main__":
    run()
