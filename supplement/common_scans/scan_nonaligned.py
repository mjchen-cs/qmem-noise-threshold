# Supplementary scan: non-aligned Schmidt axis, m = 3 bit-flip memory, n = 1, 2 sites.
# Probe: (I x V_theta) |pair_state(r)> per site, V_theta = exp(-i theta n.sigma/2) with a fixed random unit axis n per channel.
# theta = 0 is the aligned case covered by the theorem. Lower bounds on K_c via Riemannian ascent over rank-one
# projective measurements (multi-start); SLD and Petz upper bounds alongside. Reports per-site value K_c(n)^(1/n).
import sys, json, time, itertools, numpy as np
from d1_concat import inner_classes, pair_state
from collective import apply_pauli, sector_ops, bounds, kron
from warmstart_lib import ascend
from scipy.linalg import expm
X=np.array([[0,1],[1,0]],complex); Y=np.array([[0,-1j],[1j,0]]); Z=np.diag([1.,-1]).astype(complex); I2=np.eye(2)
def rotV(theta,n): return expm(-0.5j*theta*(n[0]*X+n[1]*Y+n[2]*Z))
def sectors(classes,r,V,nsite):
    psi1=np.kron(I2,V)@pair_state(r); psi=psi1
    for _ in range(nsite-1): psi=np.kron(psi,psi1)
    rho0=np.outer(psi,psi.conj()); n=2*nsite; perm=list(range(0,n,2))+list(range(1,n,2)); out=[]
    for conf in itertools.product(range(len(classes)),repeat=nsite):
        w=np.prod([classes[c][0] for c in conf])
        if w<1e-14: continue
        rho=rho0.copy()
        for i,c in enumerate(conf): rho=apply_pauli(rho,classes[c][1],2*i+1,n)
        rho=rho.reshape([2]*(2*n)).transpose(perm+[p+n for p in perm]).reshape(2**n,2**n)
        out.append((conf,w*rho))
    return out
def best(w0,Ds,R,rng,U0s=()):
    D=w0.shape[0]; b=-1; bu=None
    starts=list(U0s)+[np.linalg.qr(rng.normal(size=(D,D))+1j*rng.normal(size=(D,D)))[0] for _ in range(R)]
    for S in starts:
        U,v,_=ascend(S,w0,Ds,1500)
        if v>b: b,bu=v,U
    return b,bu
def Kc(classes,r,V,nsite,R,rng,U1=None):
    d=2**nsite; tot=sld=petz=0; Us={}
    for conf,rho in sectors(classes,r,V,nsite):
        w0,Ds=sector_ops(rho,nsite)
        U0s=[np.kron(U1[conf[0]],U1[conf[1]])] if (U1 is not None and nsite==2) else []
        b,U=best(w0,Ds,R,rng,U0s); s,p=bounds(w0,Ds); tot+=b; sld+=s; petz+=p; Us[conf[0] if nsite==1 else conf]=U
    return tot/d, sld/d, petz/d, Us
if __name__=="__main__":
    nchan=int(sys.argv[1]); two=sys.argv[2]=='2'; rng=np.random.default_rng(5); out_path=f'scan_nonaligned_n{sys.argv[2]}.jsonl'
    thetas=np.linspace(0,np.pi/2,4 if two else 7); rs=[0.6,0.9,0.99] if two else [0.3,0.6,0.85,0.95,0.99,0.999]
    chans=[('Newton',np.array([2/3,1/6,1/6,0.0]))]
    while len(chans)<nchan:
        v=rng.normal(size=3); v*=rng.uniform(0.3,1)**(1/3)/np.linalg.norm(v)
        p=np.array([1+v.sum(),1+v[0]-v[1]-v[2],1-v[0]+v[1]-v[2],1-v[0]-v[1]+v[2]])/4
        if p.min()>=0: chans.append(('rand',p))
    axes=[]
    for _ in chans:
        nax=rng.normal(size=3); axes.append(nax/np.linalg.norm(nax))
    import os
    done=set()
    if os.path.exists(out_path):
        for line in open(out_path): d=json.loads(line); done.add((d['idx'],round(d['theta'],6)))
    for idx,((name,p),nax) in enumerate(zip(chans,axes)):
        cl=inner_classes(3,list(p)); classes=[(w,pr) for w,pr,lam in cl]
        for th in thetas:
            if (idx,round(float(th),6)) in done: continue
            orng=np.random.default_rng([idx,int(th*1e6)])
            V=rotV(th,nax); row=dict(idx=idx,channel=name,p=list(np.round(p,6)),axis=list(np.round(nax,6)),theta=float(th),r=rs,K1=[],K2=[])
            t0=time.time()
            for r in rs:
                k1,s1,p1,U1=Kc(classes,r,V,1,6,orng); row['K1'].append(k1)
                if two: k2,s2,p2,_=Kc(classes,r,V,2,2,orng,U1); row['K2'].append(k2)
            e=1-np.array(rs)**2
            row['min_deficit1']=float(np.min((1-np.array(row['K1']))/e))
            msg=f"theta={th:.3f}: max K_c(1)-1 = {max(row['K1'])-1:+.2e}, min (1-K_c(1))/(1-r^2) = {row['min_deficit1']:.5f}"
            if two:
                k2=np.array(row['K2']); row['min_deficit2']=float(np.min((1-np.sqrt(k2))/e)); row['max_ratio']=float(np.max(k2/np.array(row['K1'])**2))
                msg+=f" | max K_c(2)^(1/2)-1 = {np.sqrt(k2).max()-1:+.2e}, min deficit {row['min_deficit2']:.5f}, max K_c(2)/K_c(1)^2 = {row['max_ratio']:.6f}"
            with open(out_path,'a') as fo: fo.write(json.dumps(row)+"\n")
            print(idx,name,np.round(p,3),msg,f"[{time.time()-t0:.0f}s]",flush=True)
