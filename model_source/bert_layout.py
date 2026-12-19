"""Local WordPiece batches, fixed upstream vocabulary only. No API calls."""
import os,time,numpy as np
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ.setdefault('RAYON_NUM_THREADS','4')
from pinned_bert import verify,OUT
from tokenizers import BertWordPieceTokenizer
from local_postings import groups,OUT as LOCAL,N,DEV
from main import words
def layout():
    path=OUT/'pieces.npz'
    if path.exists():return
    t=time.perf_counter()
    f=verify()
    tok=BertWordPieceTokenizer(str(f/'vocab.txt'),lowercase=True)
    docs,rows,g=groups()
    assert np.array_equal(g,np.load(LOCAL/'layout.npz')['gold'])
    def pack(n,m,seq):
        a=np.zeros((n,m),dtype='int32')
        chunk=[]
        for i,text in enumerate(seq):
            chunk.append(text)
            if len(chunk)==256 or i+1==n:
                v=tok.encode_batch(chunk,add_special_tokens=True)
                for j,out in enumerate(v):
                    ids=out.ids
                    if len(ids)>m:ids=ids[:m-1]+[102]
                    a[i-len(chunk)+j+1,:len(ids)]=ids
                chunk=[]
        assert i+1==n and (a[:,0]==101).all() and (a==102).any(1).all()
        print('encoded pieces',n,m,round(time.perf_counter()-t,1),flush=True)
        return a
    titles=pack(50000,56,(words(d['title'])+' [SEP] '+words(d['store']) for d in docs))
    body=pack(50000,112,(words(d['features'])+' [SEP] '+words(d['description']) for d in docs))
    review=pack(len(rows)*5,96,(s['text'] for r in rows for s in r['reviews']))
    v=30522
    ids=np.unique((np.arange(50000)[:,None]*v+np.column_stack([titles,body])).ravel())
    df=np.bincount(ids%v,minlength=v)
    idf=np.log(50001./(df+.5)).astype('f')
    idf[:104]=0.
    np.savez(path,title=titles,body=body,review=review,idf=idf,seconds=time.perf_counter()-t)
if __name__=='__main__':layout()
