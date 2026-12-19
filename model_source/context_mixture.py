"""Combine the contextual encoder with the three independent innovation
channels, measuring additional information on product-grouped development folds.
"""
import json
import numpy as np
from threadpoolctl import threadpool_limits
from omitted_gate import OUT
from omitted_gate import evaluate,historical,VIEWS
from evidence_innovation import novel
from corpus_search import Dense
from reciprocal_reader import OUT as R
CMD='python evidence_innovation.py && python corpus_search.py && python reciprocal_reader.py && python context_mixture.py'
class Bundle:
    def __init__(self):
        self.dense=Dense()
        self.mutual=json.loads((OUT/'v432_reciprocal.json').read_bytes())['transfer']
    def __call__(self,p,q,k,v,dev):
        x=novel(p,q,k,v,dev)
        dense=self.dense(p,q,k,v,dev)
        a=[x,dense]
        if self.mutual:
            z=np.load(R/f'pred_{v}_{dev}.npz')
            assert np.array_equal(z['p'],p)
            a.append(z['x'][:,:,None])
        return np.concatenate(a,axis=2)
def run():
    if not json.loads((OUT/'v429_masked_panel.json').read_bytes())['transfer']:return
    fn=Bundle()
    sources=['v422_innovation','v432_reciprocal' if fn.mutual else 'v429_masked_panel']
    s=[json.loads((OUT/(k+'.json')).read_bytes())['rows'][0] for k in sources]
    key='v435_bundle'
    report=evaluate(key,fn,CMD,'Task-trained context and three complementary innovation channels',
                    train=sum(c['train_seconds'] for c in s),peak=max(c['gpu_peak_mib'] for c in s),
                    extra=dict(mutual=fn.mutual))
    if report['transfer']:
        historical('v436_bundle_market',fn,key,CMD,'Joint task-only contextual market with shared relevance removed')
if __name__=='__main__':
    with threadpool_limits(3):run()
