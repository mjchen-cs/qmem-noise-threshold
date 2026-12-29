"""Checks of Lemma S24.1 (dense-coding form) and of the bound 1-G/8 on the Bhattacharyya coefficient in Theorem S24.2, on random states and measurements."""
import numpy as np, itertools
P1=[np.eye(2),np.array([[0,1],[1,0]]),np.array([[0,-1j],[1j,0]]),np.diag([1,-1])]
rng=np.random.default_rng(0)
for n,da,no in((1,2,6),(2,2,12),(2,4,24)):
    d=2**n;PS=[]
    for t in itertools.product(range(4),repeat=n):
        M=np.eye(1)
        for i in t:M=np.kron(M,P1[i])
        PS.append(M)
    worst=9
    for rep in range(20):
        g=rng.normal(size=(d*da,2))+1j*rng.normal(size=(d*da,2));rho=g@g.conj().T;rho/=np.trace(rho).real
        W=rng.normal(size=(d*da,no))+1j*rng.normal(size=(d*da,no));W=np.linalg.inv(np.linalg.cholesky(W@W.conj().T))@W
        r4=rho.reshape(d,da,d,da);D=[np.kron(P,np.einsum('ji,iajb->ab',P,r4))/d for P in PS]
        ex=lambda X:np.real(np.einsum('ix,ij,jx->x',W.conj(),X,W))
        T=np.array([ex(X) for X in D]);q=T[0];e=T/q
        r=np.array([ex(np.kron(B,np.eye(da))@rho@np.kron(B,np.eye(da)).conj().T) for B in PS])
        K=(T**2/q).sum()/d;assert abs(K-((r**2).sum(0)/r.sum(0)).sum()/d)<1e-12
        G=(d*K-1)/(d*d-1);assert abs(G-(q*e[1:]**2).sum(1).mean())<1e-12
        f=lambda a:.5*(np.sqrt(1+a)+np.sqrt(np.clip(1-a,0,None)))
        for comm in(1,0):
            pr=[(i,j) for i in range(1,d*d) for j in range(1,d*d) if i!=j and np.allclose(PS[i]@PS[j],PS[j]@PS[i])==bool(comm)]
            if pr: worst=min(worst,1-G/8-np.mean([(q*f(e[i])*f(e[j])).sum() for i,j in pr]))
        worst=min(worst,1-G/8-np.mean([(q*np.sqrt(np.clip(1-e[i]**2,0,None))).sum() for i in range(1,d*d)]))
    print('Lemma S24.1, Theorem S24.2: n',n,'dim A',da,'min slack of BC bound',worst)
