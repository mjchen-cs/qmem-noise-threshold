"""Supplementary Table S22. Bell pairs + a uniformly random Clifford on the system before/after the channel. Hidden (P,s); exact ML decoding over all 2(4^n-1) hypotheses.
Noise on memory: depolarizing eta (unflagged) or loss eps (flagged). P = worst case X...X (weight n)."""
import numpy as np, stim, itertools, sys
rng=np.random.default_rng(1)
def symp(n): # rows: images of X_i, Z_i under conjugation, signs
    t=stim.Tableau.random(n);xx,xz,zx,zz,sx,sz=t.to_numpy()
    return np.block([[xx,xz],[zx,zz]]).astype(np.int64),np.r_[sx,sz].astype(np.int64),t
def run(n,kind,par,N,trials,cliff):
    v=np.array(list(itertools.product([0,1],repeat=2*n)))[1:]   # (x|z)
    J=lambda a:np.concatenate([a[...,n:],a[...,:n]],-1)
    P=np.r_[np.ones(n,int),np.zeros(n,int)];iP=int(np.where((v==P).all(1))[0][0]);ok=0
    pw=1<<np.arange(2*n)[::-1]
    for _ in range(trials):
        s=rng.choice([1,-1]);ll=np.zeros((2,len(v)))
        for _u in range(N):
            if cliff: S,_,_t=symp(n);w=v@S%2      # symplectic image of every Pauli string; its sign is averaged by a random Pauli below
            else: w=v
            sg=1-2*((v@rng.integers(0,2,2*n))%2) if cliff else np.ones(len(v),int)   # signs eta_C(Q): uniform characters
            wt=(w[:,:n]|w[:,n:])
            # channel: outcome R uniform with chi_{P'}(R)=s*eta ; then memory error L
            Pp=w[iP]
            while True:
                R=rng.integers(0,2,2*n)
                if 1-2*(R@J(Pp)%2)==s*sg[iP]:break
            if kind=='dep':
                q=(1-par)*3/4;er=rng.random(n)<q;t=rng.integers(1,4,n)*er;L=np.r_[t&1,(t>>1)&1];mu=par**wt.sum(1)
            else:
                lost=rng.random(n)<par;L=np.r_[rng.integers(0,2,n)*lost,rng.integers(0,2,n)*lost];mu=1.*(~((wt[:,lost]).any(1)))
            chi=1-2*(((R+L)%2)@J(w).T%2)
            for i,ss in enumerate((1,-1)): ll[i]+=np.log(np.maximum(1+ss*sg*chi*mu,1e-300))
        i=np.unravel_index((ll+1e-9*rng.random(ll.shape)).argmax(),ll.shape);ok+=(i[1]==iP and (1,-1)[i[0]]==s)
    return ok/trials
n=4
for kind,par in(('dep',.6),('loss',.63)):
    k=(1+3*par**2)/2 if kind=='dep' else 2-1.5*par
    g=par**(2*n) if kind=='dep' else (1-par)**n
    print(kind,par,'signal of XXXX fixed frame',round(g,4),' mean signal with Clifford G',round((2**n*k**n-1)/(4**n-1),4))
    for N in(50,100,200,400,800):
        print('  uses',N,'fixed frame',run(n,kind,par,N,60,0),' random Clifford',run(n,kind,par,N,60,1),flush=True)
