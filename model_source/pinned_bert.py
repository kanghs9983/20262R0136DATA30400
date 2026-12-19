"""Fetch only the pinned raw masked-language checkpoint. No datasets,
model code, custom tokenizers, inference calls, credentials or task inputs.
All subsequent model handling is offline. Run from DATA304.
"""
from pathlib import Path
import hashlib,os,json
NAME='google-bert/bert-base-uncased'
REV='86b5e0934494bd15c9632b12f734a8a67f723594'
FILES={'config.json':(570,'45a2321a7ecfdaaf60a6c1fd7f5463994cc8907d'),
       'vocab.txt':(231508,'fb140275c155a9c7c5a3b3e0e77a9e839594a938'),
       'model.safetensors':(440449768,'68d45e234eb4a928074dfd868cead0219ab85354cc53d20e772753c6bb9169d3')}
FOLDER=Path('cache/v444_base')/REV
OUT=Path('outputs/v444_base')
OUT.mkdir(exist_ok=True)
def check(path,size,key):
    assert path.stat().st_size==size
    h=hashlib.sha256() if len(key)==64 else hashlib.sha1(f'blob {size}\0'.encode())
    with path.open('rb') as f:
        while chunk:=f.read(2**20):h.update(chunk)
    assert h.hexdigest()==key
def verify():
    for name,(size,key) in FILES.items():check(FOLDER/name,size,key)
    cfg=json.loads((FOLDER/'config.json').read_text())
    assert cfg['model_type']=='bert' and cfg['num_hidden_layers']==12 and cfg['vocab_size']==30522
    assert cfg['architectures']==['BertForMaskedLM']
    return FOLDER
def fetch():
    import requests
    FOLDER.mkdir(exist_ok=True,parents=True)
    url=f'https://huggingface.co/{NAME}/resolve/{REV}/'
    for name,(size,key) in FILES.items():
        path=FOLDER/name
        if not path.exists():
            partial=FOLDER/(name+'.partial')
            start=partial.stat().st_size if partial.exists() else 0
            if start<size:
                headers={'Range':f'bytes={start}-'} if start else {}
                with requests.get(url+name,stream=True,headers=headers,timeout=(15,90)) as r:
                    if r.status_code not in (200,206):raise RuntimeError(f'{name} HTTP {r.status_code}')
                    with partial.open('ab' if r.status_code==206 and start else 'wb') as f:
                        for chunk in r.iter_content(2**20):f.write(chunk)
            check(partial,size,key)
            os.replace(partial,path)
        check(path,size,key)
        print(name,size,'verified',flush=True)
    verify()
    report=dict(checkpoint=NAME,revision=REV,files=FILES,training='BookCorpus and English Wikipedia',
        sources=['https://huggingface.co/'+NAME+'#training-data','https://arxiv.org/abs/1810.04805'],
        policy='Provided assignment page 2 and user-supplied Nov 12 clarification. Publicly documented raw MLM only. No Amazon tuning listed. No instructor approval claimed.')
    (OUT/'provenance.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':fetch()
