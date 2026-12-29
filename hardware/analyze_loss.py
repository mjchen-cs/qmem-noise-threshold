"""Loss experiment (run IBM_ibm_kingston_loss, Fig. 2): per-site factors with known loss flags, growth rates with bootstrap intervals,
parameter-free prediction from the lossless circuits, joint advantage from products of outcomes in the same shot.
Writes figures/main/numbers/loss.json."""
import numpy as np, json
import os; U=os.path.join(os.environ.get('DATA_DIR',os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','data')),'IBM_ibm_kingston_loss','')
if not os.path.exists(U+'loss_compact.npz'):                     # build the compact file from the raw records
    r=json.load(open(U+'raw.json')); b=np.array(r[list(r)[0]]['bits'][0],dtype=np.uint8); m=json.load(open(U+'manifest.json')); g=m['pubs'][0]['meta']
    np.savez_compressed(U+'loss_compact.npz',bits=np.packbits(b,axis=-1),eps=np.array(g['eps']),lost=np.array(g['lost'],dtype=np.uint8),pairs=np.array(m['pairs']))
d=np.load(U+'loss_compact.npz'); B=np.unpackbits(d['bits'],axis=-1); eps=d['eps']; lost=d['lost']; n=16
z=B[...,0::2].astype(np.int8); x=B[...,1::2].astype(np.int8); s3=np.stack([1-2*z,1-2*(x^z),1-2*x]).astype(np.float32); M=s3.mean(2)
rng=np.random.default_rng(1); E=sorted(set(eps)); out={}
def lam(idx):
    K=1-lost[idx]; return (M[:,idx]*K).sum(1)/K.sum(0)
def mu(idx,f=None):
    K=1-lost[idx]; l=lam(idx); v=(((M[:,idx]-l[:,None])**2)*K).sum(1)/(K.sum(0)*(K.sum(0)-1)); f=K.mean(0) if f is None else f
    return np.exp(np.log(f*(l**2-v)).sum(0)/4)
i0=np.flatnonzero(eps==0); T={e:np.flatnonzero(eps==e) for e in E}
for e in E:
    idx=T[e]; nom=np.log2(2*mu(idx,1-e)); mea=np.log2(2*mu(idx)); bs=[];df=[]
    for _ in range(2000):
        a=rng.choice(idx,len(idx)); b=rng.choice(i0,len(i0)); s=np.log2(2*mu(a,1-e)).mean(); bs.append(s); df.append(s-(np.log2(2*mu(b,1.)).mean()+.75*np.log2(1-e) if e<1 else 0))
    pred=np.log2(2*mu(i0,1.)).mean()+.75*np.log2(1-e)
    gone=np.nan
    if e>0:
        L=lost[idx]; g=(M[:,idx]*L).sum(1)/L.sum(0); se=np.sqrt((((M[:,idx]-g[:,None])**2)*L).sum(1))/L.sum(0); gone=((g/se)**2).mean()
    l=np.abs(lam(idx)); F=.5+(1-e)*l.sum(0)/6
    out[e]=dict(growth=nom.mean(),growth_measured_fraction=mea.mean(),ci=np.percentile(bs,[2.5,97.5]).tolist(),pred=pred,diff_ci=np.percentile(df,[2.5,97.5]).tolist(),mu=(2**nom/2).tolist(),lam=l.tolist(),chi2_lost=float(gone),F=F.tolist())
    print(e,'growth %.4f (measured fraction %.4f) ci %s pred %.4f diff ci %s min mu %.4f n>1/2 %d; lost-site chi2/dof %.3f; F mean %.3f max %.3f'%(nom.mean(),mea.mean(),np.round(out[e]['ci'],4),pred,np.round(out[e]['diff_ci'],4),min(out[e]['mu']),sum(np.array(out[e]['mu'])>.5),gone,F.mean(),F.max()))
# joint: products of outcomes in the same shot. For random subsets and letters; per (e,w): mean over draws of log2 of unbiased squared signal, only while every draw is resolved (>3 s.e.)
sg=np.sign(lam(i0)); J={}
for e in E:
    idx=T[e]; J[e]={}
    for w in range(1,17):
        v=[];pr=[];bad=0;W=[]
        for _ in range(300):
            S=rng.choice(16,w,replace=False); L=rng.integers(4,size=w); a=S[L>0]; l=L[L>0]-1
            if len(a)==0: v.append(0.);pr.append(0.);continue
            ok=idx[(lost[idx][:,a]==0).all(1)]
            if len(ok)<20: bad+=1;continue
            p=np.ones((len(ok),32),np.float32)
            for q,j in zip(a,l): p*=s3[j,ok,:,q]*sg[j,q]
            r=p.mean(1); m,se=r.mean(),r.std(ddof=1)/len(ok)**.5
            if m<3*se: bad+=1;continue
            v.append(np.log2(m*m-se*se)+len(a)*np.log2(1-e)); pr.append(2*np.log2(np.abs(lam(idx))[l,a]).sum()+len(a)*np.log2(1-e))
        if bad: break
        # control variate: product of marginals averaged exactly = w*growth
        J[e][w]=(w*out[e]['growth']+float(np.mean(np.array(v)-np.array(pr))), float(np.std(np.array(v)-np.array(pr))/300**.5))
    print(e,{k:round(t[0],2) for k,t in J[e].items()})
c=-1; g0=out[0.0]['growth']; print('reversal predicted',1-2**(-g0/.75)); xs=np.array(E);gs=np.array([out[e]['growth'] for e in E]); i=np.argmax(gs<0); t=gs[i-1]/(gs[i-1]-gs[i])
# interpolate residual, not curve
res=gs-np.array([out[e]['pred'] for e in E]); from scipy.optimize import brentq
print('reversal measured',brentq(lambda y:g0+.75*np.log2(1-y)+np.interp(y,xs,res),.4,.65))
json.dump(dict(E=E,out={str(k):v for k,v in out.items()},J={str(k):v for k,v in J.items()}),open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','figures','main','numbers','loss.json'),'w'))
