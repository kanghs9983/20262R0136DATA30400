"""Requested local v649 CSV and audit receipt. No training, promotion or upload."""
import json
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
import official_649_origin as origin
import official_649_panel as panel
import official_649_calendar as calendar
import official_649_duel as duel
import official_649_market as market
from export_v571 import OUT,ROOT,LOCAL,anchor,load
from release_clock import read_anchors,sha,export

NAME='v649_protected_origin'
OLD='v586_buyer'
PIN='77542de46971f792ac6d6b505e2cc13496342db096d4d94d3e10ba6f712c56cc'

def check_local():
    gold=np.load(LOCAL/'layout.npz')['gold'][-4000:]
    assert len(np.unique(gold))==4000
    rows=json.loads((OUT/f'{NAME}.json').read_bytes())['rows']
    checked={}
    for row in rows:
        view=row['partition']
        def answers(key):
            pred=np.load(OUT/f'{key}.npz')[view][:,:10]
            assert pred.shape==(4000,10) and (np.diff(np.sort(pred,1),axis=1)>0).all()
            return (pred==gold[:,None]).any(1)
        before=answers(OLD)
        after=answers(NAME)
        assert int((after&~before).sum())==row['new_hits']
        assert int((before&~after).sum())==row['lost_hits']
        assert int(after.sum()-before.sum())==row['delta_hits']
        assert after.mean()==row['r10']
        checked[view]={NAME:int(after.sum())}
        print(view,int(after.sum()),row['new_hits'],row['lost_hits'],flush=True)
    assert set(checked)=={'main','alternate'}
    return checked

def release():
    checked=check_local()
    origin.run()
    panel.run()
    calendar.run()
    duel.run()
    for tag in ('633','649'):market.run(tag)
    pred=market.combine()
    ids,cat,k,_,_=anchor()
    q,p,known=origin.inputs()
    assert np.array_equal(ids,q) and np.array_equal(known,k)
    cfg=json.loads(Path('releases/v586_buyer/submission_check.json').read_bytes())
    path=Path(cfg['submission'])
    assert cfg['version']==OLD and sha(path)==cfg['sha256']['submission']==PIN
    base=read_anchors(path,ids,cat)
    assert np.array_equal(base,load(ROOT/'v586_official/predictions.npz',ids)['final'])
    assert pred.shape==base.shape and not np.array_equal(base,pred)
    export(NAME,base,cfg,ids,cat,pred,checked,ledger=OUT,compliance=
           'Local comparison on frozen v586 inputs plus v632 and protected v645. '
           'Checked E5 v1 vectors. No new training, Qwen or E5 v2. No upload.')
    receipt=json.loads((Path('releases')/NAME/'submission_check.json').read_bytes())
    csv=Path(receipt['submission'])
    assert not receipt['submitted'] and sha(path)==PIN
    assert sha(csv)==receipt['sha256']['submission']
    assert np.array_equal(read_anchors(csv,ids,cat),pred)
    print('PASS v649 round trip, v586 preserved',flush=True)

if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):release()
