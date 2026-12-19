"""Local vocabulary fitted to 50k catalog items and 15199 training products.
No downloaded checkpoints, pretrained tokenizer, pseudo-targets or eval text in fit.
"""
import os,time
os.environ.setdefault('RAYON_NUM_THREADS','4')
from tokenizers import Tokenizer,models,normalizers,pre_tokenizers,trainers
import numpy as np
from local_postings import OUT as L,groups,N,DEV
from main import words
OUT=L.parent/'v428_encoder'
OUT.mkdir(exist_ok=True)
PAD,UNK,MASK,SEP=0,1,2,3
VOCAB=12288
def corpus():
    t=time.perf_counter()
    path=OUT/'pieces.npz'
    if path.exists():return
    docs,r,g=groups()
    assert len(np.unique(g))==len(g) and np.array_equal(g,np.load(L/'layout.npz')['gold'])
    def clean(text):return ' '.join(text.split())
    def names():
        for d in docs:yield clean(words(d['title']))+' [SEP] '+clean(words(d['store']))
    def desc():
        for d in docs:yield clean(words(d['features']))+' [SEP] '+clean(words(d['description']))
    def reviews(n):
        for row in r[:n]:
            for e in row['reviews']:yield clean(e['text'])
    def training():
        yield from names()
        yield from desc()
        yield from reviews(N)
    tokfile=OUT/'tokenizer.json'
    if not tokfile.exists():
        tok=Tokenizer(models.BPE(unk_token='[UNK]'))
        tok.normalizer=normalizers.Sequence([normalizers.NFKC(),normalizers.Lowercase()])
        tok.pre_tokenizer=pre_tokenizers.Sequence([pre_tokenizers.BertPreTokenizer(),pre_tokenizers.Digits()])
        trainer=trainers.BpeTrainer(vocab_size=VOCAB,min_frequency=6,show_progress=False,
                    special_tokens=['[PAD]','[UNK]','[MASK]','[SEP]'],continuing_subword_prefix='##',limit_alphabet=650)
        tok.train_from_iterator(training(),trainer=trainer,length=2*len(docs)+5*N)
        tok.save(str(tokfile))
    tok=Tokenizer.from_file(str(tokfile))
    assert tok.get_vocab_size()==VOCAB
    print('task BPE fitted',round(time.perf_counter()-t,1),flush=True)
    def pack(seq,n,length):
        dst=np.zeros((n,length),'i')
        block=[]
        for i,text in enumerate(seq):
            block.append(text)
            if len(block)==256 or i+1==n:
                offset=i-len(block)+1
                for j,value in enumerate(tok.encode_batch(block)):
                    ids=value.ids
                    if len(ids)>length:
                        tail=length//4
                        ids=ids[:length-tail-1]+[SEP]+ids[-tail:]
                    dst[offset+j,:len(ids)]=ids
                block=[]
        assert i+1==n and not block
        return dst
    title=pack(names(),50000,48)
    body=pack(desc(),50000,144)
    review=pack(reviews(len(r)),len(r)*5,96).reshape(len(r),5,96)
    # IDF for later interaction analysis is catalog-only.
    df=np.bincount(np.unique((np.arange(len(docs))[:,None]*VOCAB+
                     np.column_stack([title,body])).ravel())%VOCAB,minlength=VOCAB)
    idf=np.log(50001./(df+.5)).astype('f');idf[:4]=0.
    np.savez(path,title=title,body=body,review=review,idf=idf,seconds=time.perf_counter()-t)
    print('fitting nonpad tokens',sum(int((m>0).sum()) for m in [title,body,review[:N]]),
          'seconds',round(time.perf_counter()-t,1),flush=True)
if __name__=='__main__':corpus()
