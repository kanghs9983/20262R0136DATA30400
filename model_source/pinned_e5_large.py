"""Pinned original E5-large (v1). Read published weights, no remote code.
Run this process independently of all local corpus handling.
"""
from pathlib import Path
import json,os
from pinned_bert import check
NAME='intfloat/e5-large'
REV='4dc6d853a804b9c8886ede6dda8a073b7dc08a81'
FILES={'config.json':(611,'bd7f921f0044c2b6138e326b955bad8e91856557'),
       'vocab.txt':(231508,'fb140275c155a9c7c5a3b3e0e77a9e839594a938'),
       'tokenizer.json':(466081,'40c4a0f6c414c8218190234bbce9bf4cc04fa3ac'),
       'model.safetensors':(1340616616,'93e04bd3ec4911982905395e3c48ee739ddb8aa88380b8ce27f1fd20bfa5fa8e')}
FOLDER=Path('cache/v469_e5')/REV
OUT=Path('outputs/v469_e5')
OUT.mkdir(exist_ok=True)
def verify():
    for name,(size,key) in FILES.items():check(FOLDER/name,size,key)
    cfg=json.loads((FOLDER/'config.json').read_bytes())
    assert cfg['model_type']=='bert' and cfg['num_hidden_layers']==24
    assert cfg['hidden_size']==1024 and cfg['vocab_size']==30522
    return FOLDER
def fetch():
    import requests
    FOLDER.mkdir(exist_ok=True,parents=True)
    for name,(size,key) in FILES.items():
        path=FOLDER/name
        if not path.exists():
            tmp=FOLDER/(name+'.partial')
            start=tmp.stat().st_size if tmp.exists() else 0
            if start<size:
                headers={'Range':f'bytes={start}-'} if start else {}
                url=f'https://huggingface.co/{NAME}/resolve/{REV}/{name}'
                with requests.get(url,stream=True,headers=headers,timeout=(20,120)) as r:
                    if r.status_code not in (200,206):raise RuntimeError(f'{name}: HTTP {r.status_code}')
                    if r.status_code==206:assert r.headers['Content-Range'].startswith(f'bytes {start}-')
                    with tmp.open('ab' if r.status_code==206 else 'wb') as f:
                        for chunk in r.iter_content(2**20):f.write(chunk)
            check(tmp,size,key)
            os.replace(tmp,path)
        check(path,size,key)
        print('verified',name,size,flush=True)
    verify()
    report=dict(checkpoint=NAME,revision=REV,files=FILES,
      policy='User clarification 2026-12-13 allows original E5 v1 including large. Excludes E5 base v2. No independent instructor endorsement asserted.',
      source=['https://huggingface.co/intfloat/e5-large','https://arxiv.org/abs/2212.03533'],
      training='bert-large-uncased-whole-word-masking, CCPairs (Reddit, StackExchange, Wikipedia, scientific papers, Common Crawl and news), NLI, MS MARCO, Natural Questions.',
      scope='No Amazon-specific tuning listed. Web pretraining membership is not individually enumerable. MTEB results are evaluations.')
    (OUT/'provenance.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':fetch()
