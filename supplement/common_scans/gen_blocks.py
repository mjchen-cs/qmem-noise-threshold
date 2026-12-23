# General aligned case: probe psi = sqrt(a)|00> + sqrt(b)|11> (a-b = r), Pauli channel lambda on L (axis z = Schmidt axis).
# Parity Z_S Z_L commutes with omega and all D_P -> qubit blocks. Closed-form condition (C):
#   (1-r^2)(1 + l_par^2 + 2 l_perp^2) <= sqrt((1+r^2)^2 (1+l_par^2)^2 - 16 r^2 l_par^2)
import numpy as np, itertools, sys, time
from scipy.linalg import expm
from collective import sector_ops, bounds
from collective_fast import f_and_grad
from warmstart_lib import ascend
from block_model import kfold
I2=np.eye(2); X=np.array([[0,1],[1,0.]]); Y=np.array([[0,-1j],[1j,0]]); Z=np.diag([1,-1.])
def state(r,lam):
    a,b=(1+r)/2,(1-r)/2; psi=np.zeros(4); psi[0]=np.sqrt(a); psi[3]=np.sqrt(b); rho=np.outer(psi,psi).astype(complex)
    lx,ly,lz=lam; pr=np.array([1+lx+ly+lz,1+lx-ly-lz,1-lx+ly-lz,1-lx-ly+lz])/4
    assert pr.min()>-1e-12, "not CP"
    return sum(p*np.kron(I2,P)@rho@np.kron(I2,P).conj().T for p,P in zip(pr,[I2,X,Y,Z]))
def block(r,lam):
    w0,Ds=sector_ops(state(r,lam),1); Pi=np.kron(Z,Z)
    assert max(np.linalg.norm(D@Pi-Pi@D) for D in [w0]+Ds)<1e-12
    B=np.eye(4)[:,[0,3]]           # parity +1 block
    w=np.real(B.T@w0@B); L=[B.T@D@B for D in Ds]
    off=np.sqrt(sum(abs(D[0,1])**2 for D in L)); dg=[np.real(np.diag(D)) for D in L]
    diagL=[d for d in dg if np.linalg.norm(d)>1e-14 and not np.allclose(np.diag(d),w)]
    return w, diagL, off
def cond(r,lam):
    lp=lam[2]; lq=lam[0]**2+lam[1]**2
    return (1-r*r)*(1+lp*lp+2*lq), np.sqrt((1+r*r)**2*(1+lp*lp)**2-16*r*r*lp*lp)
def letters(r,lam):
    w,diagL,off=block(r,lam)
    return w,[w]+[np.diag(d) for d in diagL]+[off*X]
