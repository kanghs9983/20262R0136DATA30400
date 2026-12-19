"""All title/store vectors in catalog order. No pilot selection indices are
ever consulted by the production encoder or its consumers.
"""
from aspect_probe import DIR,REV,encode,torch,np,threadpool_limits,verified,verify,sha,save,time
from scope_data import unpack

def chunks():
    return list(range(0,50000,2048))
def part(j):return DIR/f'title_{j}.npz'

def read_title():
    x=np.empty((50000,1024),'f')
    src=sha(DIR/'inputs.npz')
    for j in chunks():
        z=np.load(part(j))
        assert z['source']==src and z['revision']==REV and int(z['offset'])==j
        x[j:j+2048]=z['x']
    assert np.isfinite(x).all() and np.abs(np.linalg.norm(x,axis=1)-1).max()<.001
    return x

def run():
    verified()
    src=DIR/'inputs.npz'
    a=np.load(src)
    assert a['names'][0]=='headed' and a['revision']==REV
    rows=a['rows'][0]
    key=sha(src)
    net=None
    for j in chunks():
        path=part(j)
        if path.exists():continue
        if net is None:
            from e5_v1_index import model
            net=model(verify())
        t=time.perf_counter()
        y=encode(net,rows[j:j+2048])
        save(path,x=y,offset=j,seconds=time.perf_counter()-t,peak=torch.cuda.max_memory_allocated()/2**20,
             source=key,revision=REV)
        if j%10240==0:print('titles',j+len(y),round(time.perf_counter()-t,1),flush=True)
    read_title()
    print('title gallery verified',len(rows),flush=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):run()
