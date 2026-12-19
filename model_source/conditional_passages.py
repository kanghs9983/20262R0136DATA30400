"""v458. Use all BERT attention layers across one candidate and five passages.
The candidate itself selects the matching evidence before encoding. Unrelated
candidates can never change the input or the logit of a given pair.
"""
import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits
from bert_contexts import encoder,gpu
from pinned_bert import OUT as B
from setwise_train import train,pace
from setwise_inputs import examples
OUT=B.parent/'v458_passages'
Q=1+5*33
L=Q+50+40
assert L==256
def data(device='cuda'):
    z=np.load(B/'pieces.npz')
    f=lambda a:torch.as_tensor(a,device=device)
    return dict(q=f(z['review'].reshape(-1,5,96)),title=f(z['title']),body=f(z['body']),
                idf=f(np.minimum(z['idf'],7.)),seg=f(np.arange(L)>=Q).int())

def window(x,relevance,width):
    # Drop CLS, preserve parent positions inside one passage. A short passage
    # is right padded. Never concatenate two non-adjacent text fragments.
    n=width-1
    start=relevance[...,1:].unfold(-1,n,1).sum(-1).argmax(-1,keepdim=True)+1
    a=x.gather(-1,start+torch.arange(n,device=x.device))
    a=a.masked_fill(a==102,0)
    result=nn.functional.pad(a,(0,1))
    result.scatter_(-1,(a!=0).sum(-1,keepdim=True),102)
    return result

def pair(z,q,p):
    query=z['q'][q].flatten(1)
    title=z['title'][p];body=z['body'][p]
    all_doc=torch.cat([title,body],1)
    # Avoid query-dependent vocabulary, IDF estimated from the whole catalog.
    k=torch.arange(len(q),device=q.device)[:,None]
    weight=z['idf']
    hits=torch.zeros(len(q),len(weight),device=q.device)
    hits[k,body]=1.
    hits[k,title]=2.
    rel=weight[query]*(.30+hits[k,query])
    selected=window(query.view(-1,5,96),rel.view(-1,5,96),33)
    hits.zero_()
    hits[k,query]=1.
    salience=weight[all_doc]*(.30+hits[k,all_doc])
    # Force title prefix coverage by prioritizing it in otherwise tied windows.
    first=window(title,salience[:,:title.shape[1]],50)
    second=window(body,salience[:,title.shape[1]:],40)
    return torch.cat([query[:,:1],selected.flatten(1),first,second],1)

class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=encoder()
        self.net.encoder.layer[-6:].float().requires_grad_(True)
        self.judge=nn.Sequential(nn.LayerNorm(1536),nn.Linear(1536,192),nn.GELU(),nn.Dropout(.12),
                                 nn.Linear(192,1)).cuda()
    def train(self,mode=True):
        super().train(mode)
        self.net.embeddings.eval()
        self.net.encoder.layer[:-6].eval()
        return self
    def forward(self,z,q,p):
        ids=pair(z,q.repeat_interleave(p.shape[1]),p.flatten())
        y=self.net(input_ids=ids,attention_mask=(ids!=0).long(),
                   token_type_ids=z['seg'][None].expand(len(ids),-1)).last_hidden_state
        support=(ids[:,Q:]>103).float()
        doc=torch.bmm(support.unsqueeze(1),y[:,Q:].float()).squeeze(1)
        doc=doc.float()/support.sum(1,keepdim=True).clamp(min=1)
        return self.judge(torch.cat([doc,y[:,0].float()],1)).reshape_as(p).float()

def validate():
    z=data('cpu')
    q,p,y=examples(0)
    assert len(q)==len(np.unique(q)) and p.shape==(len(q),5)
    q=torch.tensor(q[:256]);p=torch.tensor(p[:256])
    a=pair(z,q,p[:,0])
    b=pair(z,q.flip(0),p.flip(0)[:,0]).flip(0)
    assert torch.equal(a,b) and a.shape==(256,L) and a[:,0].eq(101).all()
    assert (a.eq(102).sum(1)==7).all()
    print('independent pair windows',tuple(a.shape),'nonpad',float(a.ne(0).sum(1).float().mean()),flush=True)
def prepare():
    OUT.mkdir(exist_ok=True)
    if not (OUT/'done.pt').exists():pace()
if __name__=='__main__':
    import sys
    with threadpool_limits(3):
        if '--check' in sys.argv:validate()
        else:train(prepare=prepare,loader=data,factory=Reader,OUT=OUT,BATCH=3,ACC=16,SEED=304458,
                   checkpoint_every=32)
