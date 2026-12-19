"""A passage and five candidates jointly attend through a shared review bus.
The item segments are permutation-equivariant, including absolute positions.
Local raw BERT, top four layers trainable; no historical labels or teacher.
"""
import time,os,math,json,subprocess
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from threadpoolctl import threadpool_limits
from setwise_inputs import Q,D,K,OUT,examples,windows
from bert_contexts import encoder,gpu
from pinned_bert import REV

SEED=304447
EPOCHS=3
ACC=4
BATCH=12
def inputs():
    z=np.load(OUT/'windows.npz')
    return {k:gpu(z[k]) for k in ['q','d','pos','typ','mask']}
class Compare(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=encoder()
        # Restore master parameter precision for the blocks being fine-tuned.
        self.net.encoder.layer[-4:].float().requires_grad_(True)
        self.judge=nn.Sequential(nn.LayerNorm(1536),nn.Linear(1536,192),nn.GELU(),
                                 nn.Dropout(.1),nn.Linear(192,1)).cuda()
    def forward(self,data,q,p):
        title=data['d'][p]
        text=torch.column_stack([data['q'][q],title.flatten(1)])
        mask=data['mask'][None,:,:]&(text[:,None,:]!=0)
        y=self.net(input_ids=text,attention_mask=mask,
                   token_type_ids=data['typ'][None].expand(len(q),-1),
                   position_ids=data['pos'][None].expand(len(q),-1)).last_hidden_state
        h=y[:,Q:].reshape(len(q),K,D,768)
        a=(title>103).float()
        v=(h.float()*a[:,:,:,None]).sum(2)/a.sum(2,keepdim=True).clamp(min=1)
        return self.judge(torch.cat([h[:,:,0].float(),v],2)).squeeze(-1).float()
    def train(self,mode=True):
        super().train(mode)
        self.net.embeddings.eval()
        self.net.encoder.layer[:-4].eval()
        return self

def thermal():
    # Only monitor the local GPU. Never change clocks, fan or power limits.
    try:
        r=subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu','--format=csv,noheader,nounits'],
                                  text=True,timeout=5)
        return int(r.strip().splitlines()[0])
    except (ValueError,subprocess.SubprocessError,OSError):return None

def pace():
    t=thermal()
    if t is None or t<84:return t
    time.sleep(5)
    for _ in range(20):
        t=thermal()
        if t is None or t<80:break
        time.sleep(3)
    return t

def restore(model,z):
    assert z['revision']==REV
    names={k for k,v in model.named_parameters() if v.requires_grad}
    assert set(z['trained'])==names
    status=model.load_state_dict(z['trained'],strict=False)
    assert not status.unexpected_keys and not names.intersection(status.missing_keys)

@torch.inference_mode()
def check(net,d,q,p):
    net.eval()
    with torch.autocast('cuda',dtype=torch.float16):
        a=net(d,q,p)
        b=net(d,q,p.flip(1)).flip(1)
    err=float((a-b).abs().max())
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    print('permutation numerical deviation',round(err,5),'logit scale',round(float(a.std()),5),flush=True)
    return err

def train(*,prepare=windows,loader=inputs,factory=Compare,OUT=OUT,BATCH=BATCH,ACC=ACC,SEED=SEED,
          sample=examples,EPOCHS=EPOCHS,checkpoint_every=128):
    prepare()
    dest=OUT/'done.pt'
    if dest.exists():return
    torch.manual_seed(SEED);torch.set_num_threads(3);torch.cuda.reset_peak_memory_stats()
    data=loader();net=factory()
    groups=[dict(params=[v for v in net.net.parameters() if v.requires_grad],lr=2.e-5),
            dict(params=list(net.judge.parameters()),lr=3.e-4)]
    optim=torch.optim.AdamW(groups,weight_decay=.015,fused=True)
    scaler=torch.amp.GradScaler('cuda',init_scale=256.)
    params={k:v for k,v in net.named_parameters() if v.requires_grad}
    print('trainable',sum(v.numel() for v in params.values()),flush=True)
    resume=OUT/'resume.pt'
    elapsed=0.;first=0;curves=[]
    if resume.exists():
        z=torch.load(resume,map_location='cpu',weights_only=True)
        restore(net,z)
        optim.load_state_dict(z['optim']);scaler.load_state_dict(z['scaler'])
        elapsed=z['elapsed'];first=z['next_step'];curves=z['curves']
        del z
    t=time.perf_counter()
    for epoch in range(EPOCHS):
        q,p,y=map(gpu,sample(epoch))
        steps=math.ceil(len(q)/(BATCH*ACC))
        if first>=(epoch+1)*steps:continue
        if first==0:
            check(net,data,q[:min(8,BATCH)],p[:min(8,BATCH)])
        net.train()
        stats=[]
        # Reruns use a deterministic seed at each accumulated update.
        for j in range(steps):
            step=epoch*steps+j
            if step<first:continue
            torch.manual_seed(SEED+step)
            frac=(step+1)/(steps*EPOCHS)
            mult=min(1.,frac/.08)*(.16+.84*math.cos(frac*math.pi/2)**2)
            for group,lr in zip(optim.param_groups,[2.e-5,3.e-4]):group['lr']=mult*lr
            optim.zero_grad(set_to_none=True)
            start=j*BATCH*ACC;end=min(len(q),start+BATCH*ACC)
            for i in range(start,end,BATCH):
                sl=slice(i,min(end,i+BATCH))
                with torch.autocast('cuda',dtype=torch.float16):
                    scores=net(data,q[sl],p[sl])
                    loss=F.cross_entropy(scores,y[sl],reduction='sum')
                scaler.scale(loss/(end-start)).backward()
                stats.append(torch.stack([loss.detach(),(scores.argmax(1)==y[sl]).sum(),
                                          torch.as_tensor(len(scores),device='cuda')]))
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(params.values(),1.)
            scaler.step(optim);scaler.update()
            if j==0 or (j+1)%32==0 or j==steps-1:
                loss,correct,n=torch.stack(stats).sum(0).cpu().tolist()
                assert np.isfinite(loss)
                stats=[]
                row=dict(epoch=epoch+1,step=j+1,of=steps,loss=loss/n,accuracy=correct/n,
                         seconds=time.perf_counter()-t+elapsed,peak=float(torch.cuda.max_memory_allocated()/2**20))
                curves.append(row)
                print('sets',epoch+1,j+1,steps,round(loss/n,4),round(correct/n,3),round(row['seconds']),round(row['peak']),flush=True)
                tmp=OUT/'trainlog.tmp'
                tmp.write_text(json.dumps(curves,indent=2))
                os.replace(tmp,OUT/'learning.json')
            if (j+1)%checkpoint_every==0 or j==steps-1:
                state=dict(trained={k:v.detach() for k,v in params.items()},next_step=step+1,
                      elapsed=time.perf_counter()-t+elapsed,curves=curves,revision=REV)
                tmp=OUT/'state.tmp'
                torch.save(dict(**state,optim=optim.state_dict(),scaler=scaler.state_dict()),tmp)
                os.replace(tmp,resume)
            if j==0 or (j+1)%32==0 or j==steps-1:
                pace()
    check(net,data,q[:min(8,BATCH)],p[:min(8,BATCH)])
    z=torch.load(resume,map_location='cpu',weights_only=True)
    z.pop('optim');z.pop('scaler')
    torch.save(z,OUT/'final.tmp')
    os.replace(OUT/'final.tmp',dest)
if __name__=='__main__':
    with threadpool_limits(3):train()
