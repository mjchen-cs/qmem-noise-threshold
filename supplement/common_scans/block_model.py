# Large-n reduction. After the syndrome, a site is a (system, logical) qubit pair in class c. Pi = Z_S X_L commutes with
# omega and every D_P (Schmidt axis of L is x here), so each site splits into two qubit blocks (lossless, P-independent).
# Classes whose D_P all commute with omega factor out (dephasing them is lossless for common measurements), so the only
# possible collective gain is among the sites of the nontrivial class: k identical qubit blocks.
import numpy as np, itertools, sys
from collective import sector_states, sector_ops, bounds
from d1_concat import inner_classes
I2=np.eye(2); X=np.array([[0,1],[1,0.]]); Z=np.diag([1,-1.])
def blocks(r=63/65, probs=(2/3,1/6,1/6,0.0), c=0):
    cl=inner_classes(3,list(probs)); classes=[(w,pr) for w,pr,lam in cl]
    w,rho=sector_states(classes,r,1)[c]; w0,Ds=sector_ops(rho,1)
    Pi=np.kron(Z,X); assert max(np.linalg.norm(D@Pi-Pi@D) for D in [w0]+Ds)<1e-12
    ev,V=np.linalg.eigh(Pi); out={}
    for s in (-1,1):
        B=V[:,np.isclose(ev,s)]
        out[s]=(np.real(B.conj().T@w0@B), [np.real(B.conj().T@D@B) for D in Ds])
    return out
def kron_list(ms):
    o=np.array([[1.0]])
    for m in ms: o=np.kron(o,m)
    return o
def kfold(w,Ds,k):
    W=kron_list([w]*k); DD=[kron_list(t) for t in itertools.product(Ds,repeat=k)]
    return W,DD
if __name__=="__main__":
    np.set_printoptions(precision=5,suppress=True)
    b=blocks()
    for s in (1,-1):
        w,Ds=b[s]; print("block",s,"omega=\n",w); [print(D) for D in Ds]
