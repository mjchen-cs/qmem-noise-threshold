"""Decoder scores of all 4^12 Pauli strings for the first hidden operator of the n = 12 run (no storage),
from its first N recorded uses (no selection)."""
import json, sys, numpy as np, os
sys.path.insert(0,'../../hardware'); import ibm_run as R
d=os.path.join(os.environ.get('DATA_DIR','../../data'),'IBM_ibm_kingston_a2_n12')
man=json.load(open(d+'/manifest.json')); bits=R.load_bits(d); n=12
hid=R.hidden_ops(n,man['extra']['nP'],2000+n); pb=man['pubs'][0]; B=bits[0]
hs=np.array(pb['meta']['h']); obs=np.stack([B[:,0,0::2],B[:,0,1::2]],-1); out={'store':pb['store_us'],'n':n}
w=2**np.arange(n)[::-1]
res=[]
for h,(P,s) in enumerate(hid):
    pool=obs[hs==h]; t=R.p_index(P,n)
    for N in (32,64,128,256,512):
        z=pool[:N]; idx=(z[:,:,0]@w)*2**n+(z[:,:,1]@w)
        a=np.abs(R.wht(np.bincount(idx,minlength=4**n))).astype(float); a[0]=-1
        o=np.delete(a,[0,t]); res.append((h,N,float(a[t]),float(o.max())))
        if h==0 and N in(32,64,128,256):
            v,c=np.unique(np.round(o).astype(int),return_counts=True); out[str(N)]=dict(v=v.tolist(),c=c.tolist(),true=float(a[t]),P=P,s=s)
            if N==128: out['uses']=pool[:6].reshape(6,-1).tolist()
out['all']=res; json.dump(out,open('numbers/scores.json','w')); print(out['store'],hid[0])
for r in res[:5]+[r for r in res if r[1]==128]: print(r)
