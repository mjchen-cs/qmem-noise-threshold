# Self-contained construction of the qubit-block "letters" (omega block and the distinct D_P blocks) for the aligned
# probe psi = sqrt(a)|00> + sqrt(b)|11>, a - b = r, with a single-qubit Pauli channel lambda on the memory qubit.
# Parity Z_S Z_L commutes with omega and every D_P, so one parity block (2 x 2) carries everything.
import numpy as np, itertools
I2=np.eye(2); X=np.array([[0,1],[1,0.]]); Y=np.array([[0,-1j],[1j,0]]); Z=np.diag([1,-1.])
PA=[I2,X,Y,Z]
def state(r,lam):
    a,b=(1+r)/2,(1-r)/2; psi=np.zeros(4); psi[0]=np.sqrt(a); psi[3]=np.sqrt(b); rho=np.outer(psi,psi).astype(complex)
    lx,ly,lz=lam; pr=np.array([1+lx+ly+lz,1+lx-ly-lz,1-lx+ly-lz,1-lx-ly+lz])/4
    assert pr.min()>-1e-12, "not CP"
    return sum(p*np.kron(I2,P)@rho@np.kron(I2,P).conj().T for p,P in zip(pr,PA))
def sector_ops(rho):
    d=2; R4=rho.reshape(d,d,d,d); rA=np.einsum('iaib->ab',R4); w0=np.kron(np.eye(d)/d,rA)
    Ds=[np.kron(P,np.einsum('ji,iajb->ab',P,R4))/d for P in PA]
    return w0,Ds
def letters(r,lam):
    w0,Ds=sector_ops(state(r,lam)); Pi=np.kron(Z,Z)
    assert max(np.linalg.norm(D@Pi-Pi@D) for D in [w0]+Ds)<1e-12
    B=np.eye(4)[:,[0,3]]
    w=np.real(B.T@w0@B); L=[B.T@D@B for D in Ds]
    off=np.sqrt(sum(abs(D[0,1])**2 for D in L)); dg=[np.real(np.diag(D)) for D in L]
    diagL=[d for d in dg if np.linalg.norm(d)>1e-14 and not np.allclose(np.diag(d),w)]
    return w,[w]+[np.diag(d) for d in diagL]+[off*X]
def kfold(w,Ds,k):
    def kr(ms):
        o=np.array([[1.0]])
        for m in ms: o=np.kron(o,m)
        return o
    return kr([w]*k),[kr(t) for t in itertools.product(Ds,repeat=k)]
