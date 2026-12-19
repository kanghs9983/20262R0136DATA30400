"""Replay frozen v222/v224/v228 on the official inputs in local catalog order."""
import time
from pathlib import Path
import numpy as np
import lightgbm as lgb
from scipy import sparse
from threadpoolctl import threadpool_limits
from encode_four_official import OUT,test
from sparse_memory_encode import load_tokens,windows,digest
from memory_views import words,encoding
from splade_full_mining import OUT as MINE
from splade_origin_features import origins
from splade_phrase_support import score as phrase,prepare
from splade_admission import evidence
from train_splade_oof import predict
from joint_splade_panels import token_block,OUT as JOINT
from cross_rival_panels import OUT as CROSS
from joint_splade_worker import JointEvidence
from evaluate_joint_splade import choose
from check_submission import recorded_submission
from main import records
from v04_rival_fusion import read_anchors
from cross_encoder_agreement import OFFICIAL,OFFICIAL_SHA
from cross_encoder_residual import OFFICIAL_AUX_SHA


def wait(path):
    for _ in range(900):
        if path.exists():
            return
        time.sleep(1)
    raise TimeoutError(path.name)


def anchors(qids):
    ids=np.array([x["item_id"] for x in records(Path("data/catalog.json"))])
    result=[]
    for tag in ("v197_title_veto","v170_v103_cross_agreement_balanced"):
        cfg=recorded_submission(tag)
        path=Path(cfg["submission"])
        assert digest(path)==cfg["sha256"]["submission"]
        result.append(read_anchors(path,qids,ids))
    return result


def source(qids,tag):
    # These are pre-Qwen model outputs with v170/v171 checksums.
    path=OFFICIAL/(tag+".npz")
    assert digest(path)==(OFFICIAL_SHA|OFFICIAL_AUX_SHA)[tag]
    with np.load(path) as z:
        assert np.array_equal(z["qids"],qids)
        return (z["test_pool"],z["test"]) if tag in ("landmark","terms") else (z["pool"],z["probability"])


def shard(name,i):
    path=OUT/f"{name}_{i:06}.npz"
    wait(path)
    with np.load(path) as z:
        value=z["value"].astype(np.float32)
        if "index" not in z.files:
            return value
        mat=sparse.csr_matrix((value.ravel(),z["index"].ravel(),np.arange(0,value.size+1,value.shape[1])),
                              shape=(len(value),30522))
        mat.eliminate_zeros()
        mat.sort_indices()
        return mat


def pool(x,bank):
    merged=x[::5]
    for j in range(1,5):
        merged=merged.maximum(x[j::5])
    merged.sort_indices()
    batches=[]
    for i in range(0,len(merged.indptr)-1,64):
        raw=(merged[i:i+64]@bank).toarray()
        idx=np.argpartition(-raw,300,axis=1)[:,:300]
        val=np.take_along_axis(raw,idx,1)
        order=np.argsort(-val,axis=1,kind="stable")
        batches.append((np.take_along_axis(idx,order,1).astype(np.int32),np.take_along_axis(val,order,1)))
    return [np.vstack(z) for z in zip(*batches)]


def run():
    import torch
    torch.set_num_threads(3)
    qids,rv=test()
    anchor,previous=anchors(qids)
    heads=[source(qids,k) for k in ("v119","v121")]
    assert np.array_equal(heads[0][0],heads[1][0])
    _,_,doc,idf,special=load_tokens()
    d=encoding("splade","catalog")
    bank=d.T.tocsr()
    exact=words(doc[:,:64],d.shape[1]).sign()
    rarity=np.log1p(len(doc)/(1+np.bincount(d.indices,minlength=d.shape[1])))
    rarity[special]=0
    with np.load(OUT.parent.parent/"v102_long_cross/training_tokens.npz") as t, \
         np.load(OUT.parent.parent/"v128_transfer/local_mapping.npz") as mapping:
        title=t["title"][mapping["catalog_permutation"]]
    gram=[prepare(rv,field,special,big,len(idf)) for field in (title,doc) for big in (False,True)]
    models=[lgb.Booster(model_file=str(MINE/f"v222_{k}.txt")) for k in range(4)]
    nets=[]
    for ckpt in (JOINT/"joint224.pt",CROSS/"joint228.pt"):
        model=JointEvidence()
        model.load_state_dict(torch.load(ckpt,map_location="cpu",weights_only=True)["model"])
        nets.append(model.eval())
    for start in range(0,len(rv),1000):
        dest=OUT/f"stage_{start:05}.npz"
        if dest.exists():
            continue
        sl=slice(start,min(start+1000,len(rv)))
        x=shard("splade_pilot",start*5)
        idx=np.arange(len(rv[sl]))
        rank,values=pool(x,bank)
        top=rank[:,:40]
        name=f"block{start}"
        origins((name,idx,top),provided=(x,d,rv[sl],doc,idf,special),folder=OUT)
        feats=np.concatenate([evidence(x,d,idx,top),np.load(OUT/(name+"_origin.npy")),
                              *[phrase(*g,idx+start,top) for g in gram]],axis=2)
        logits=np.mean([predict(m,feats) for m in models],axis=0)
        ordered=np.take_along_axis(top,np.argsort(-logits,axis=1,kind="stable"),1)
        h=[(a[sl],b[sl]) for a,b in heads]
        order=np.argsort(-np.sqrt(h[0][1]*h[1][1]),axis=1,kind="stable")[:,:40]
        cross=np.take_along_axis(h[0][0],order,1)
        literal=words(windows(rv[sl],idf,special),d.shape[1]).sign()
        held=anchor[sl]
        result=held.copy()
        seen=[set(row) for row in held]
        for which,(offer,net,tag) in enumerate(zip((ordered,cross),nets,("none_veto","joint_veto"))):
            add=np.array([[p for p in row if p>=0 and p not in old][:6] for row,old in zip(offer,seen)])
            for old,extra in zip(seen,add):
                old.update(extra)
            panel=np.column_stack((held,add))
            parts=[]
            for offset in range(0,len(idx),128):
                sub=idx[offset:offset+128]
                pairs=[token_block(x,d,literal,exact,rarity,sub,panel[sub],j) for j in range(5)]
                with torch.no_grad():
                    inputs=[torch.from_numpy(np.stack(seq,2)).float() for seq in zip(*pairs)]
                    parts.append(net(*inputs).numpy())
            proposed=dict(choose(panel,np.vstack(parts),previous[sl],h))[tag]
            result=np.where((result==held).all(1)[:,None],proposed,result)
        with dest.with_suffix(".tmp").open("wb") as fp:
            np.savez(fp,qids=qids[sl],rank=rank,values=values,base=result,tail=panel[:,5:],logits=logits)
        dest.with_suffix(".tmp").replace(dest)
        print("stage",sl.stop,int((result!=held).any(1).sum()),flush=True)


if __name__=="__main__":
    with threadpool_limits(2):
        run()
