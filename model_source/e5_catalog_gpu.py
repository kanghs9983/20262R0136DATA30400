"""v229. Frozen E5 catalog and joint-query shards on a 4 GiB GPU."""
import time
from pathlib import Path
import numpy as np
from sparse_memory_encode import checkpoint, load_tokens, windows

OUT=Path("outputs/v229_e5_catalog")


def encode(official=None,folder=OUT):
    import torch
    from transformers import BertModel
    folder.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    path=checkpoint("e5")
    model=BertModel.from_pretrained(path,local_files_only=True,weights_only=True).eval().half().cuda()
    vocab=(path/"vocab.txt").read_text(encoding="utf8").splitlines()
    ids,rv,docs,idf,special=load_tokens()
    pad,cls,sep=map(int,special)
    if official is not None:
        rv=official
    part=windows(rv,idf,special).reshape(len(rv),5,-1)
    # Preserve review boundaries without padding between the segments.
    reviews=np.concatenate([part,np.full((len(rv),5,1),sep,part.dtype)],2).reshape(len(rv),-1)[:,:-1]
    assert len(ids)==20000 and len(docs)==50000
    for name,data,batch in (("passage",docs,96),("query",reviews,32)):
        if official is not None and name=="passage":
            continue
        prefix=[cls,vocab.index(name),vocab.index(":")]
        for start in range(0,len(data),5000):
            dest=folder/f"{name}_{start:06}.npz"
            if dest.exists():
                continue
            torch.cuda.reset_peak_memory_stats()
            t=time.perf_counter()
            block=data[start:start+5000]
            order=np.argsort((block!=pad).sum(1),kind="stable")
            parts=[]
            for first in range(0,len(block),batch):
                chunk=block[order[first:first+batch]]
                length=(chunk!=pad).sum(1)
                tokens=np.full((len(chunk),len(prefix)+length.max()+1),pad,np.int64)
                tokens[:,:len(prefix)]=prefix
                i,j=np.nonzero(chunk!=pad)
                tokens[i,np.arange(len(i))-np.repeat(length.cumsum()-length,length)+len(prefix)]=chunk[i,j]
                tokens[np.arange(len(chunk)),len(prefix)+length]=sep
                x=torch.as_tensor(tokens,device="cuda")
                mask=x.ne(pad)
                with torch.inference_mode():
                    h=model(input_ids=x,attention_mask=mask).last_hidden_state.float()
                    val=torch.nn.functional.normalize((h*mask[:,:,None]).sum(1),dim=1)
                parts.append(val.cpu().numpy().astype(np.float16))
            value=np.vstack(parts)[np.argsort(order)]
            assert np.isfinite(value).all()
            elapsed=time.perf_counter()-t
            peak=torch.cuda.max_memory_allocated()/2**20
            with dest.with_suffix(".tmp").open("wb") as f:
                np.savez(f,value=value,seconds=elapsed,peak_mib=peak)
            dest.with_suffix(".tmp").replace(dest)
            print(name,start+len(block),round(elapsed,1),round(peak),flush=True)


def vectors(name):
    blocks=[]
    elapsed=peak=0.
    for i in range(0,50000 if name=="passage" else 20000,5000):
        with np.load(OUT/f"{name}_{i:06}.npz") as z:
            blocks.append(z["value"].astype(np.float32))
            elapsed+=float(z["seconds"])
            peak=max(peak,float(z["peak_mib"]))
    return np.vstack(blocks),elapsed,peak


if __name__=="__main__":
    encode()
