import numpy as np
from scipy.linalg import expm
from collective_fast import f_and_grad
def ascend(U,w0,Ds,iters=3000):
    val,G=f_and_grad(U,w0,Ds); eta=0.05
    for it in range(iters):
        A=U.conj().T@G; A=A-A.conj().T; nrm=np.linalg.norm(A)
        if nrm<1e-11: break
        while eta>1e-10:
            Un=U@expm(eta*A/nrm*0.5); vn,Gn=f_and_grad(Un,w0,Ds)
            if vn>val+1e-15: U,val,G=Un,vn,Gn; eta*=1.3; break
            eta*=0.5
        else: break
    return U,val,nrm
