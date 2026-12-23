# Closed-form syndrome classes of the m-qubit bit-flip repetition code (m odd) under i.i.d. Pauli noise.
# s = pI+pZ, f = pX+pY, alpha = pI-pZ, beta = pX-pY. A class is a flip pattern with k < m/2 flips (and its complement).
#   w = s^(m-k) f^k + s^k f^(m-k),
#   N = ( alpha^(m-k) beta^k + alpha^k beta^(m-k),  alpha^(m-k) beta^k - alpha^k beta^(m-k),  s^(m-k) f^k - s^k f^(m-k) ),
# multiplicity C(m,k).  (Generalizes the m = 3 formulas; checked against brute force below.)
import numpy as np
from math import comb
def classes(p,m):
    pI,pX,pY,pZ=p; s=pI+pZ; f=pX+pY; a=pI-pZ; b=pX-pY; out=[]
    for k in range((m+1)//2):
        w=s**(m-k)*f**k+s**k*f**(m-k)
        N=np.array([a**(m-k)*b**k+a**k*b**(m-k), a**(m-k)*b**k-a**k*b**(m-k), s**(m-k)*f**k-s**k*f**(m-k)])
        out.append((comb(m,k),w,N))
    return out
if __name__=="__main__":
    import sys
    from d1_concat import inner_classes
    rng=np.random.default_rng(0); err=0
    for t in range(5):
        p=rng.dirichlet(np.ones(4))
        bf=inner_classes(5,list(p))
        cf=[]
        for mult,w,N in classes(p,5): cf+= [(w,tuple(np.round(np.abs(N/w),10)))]*mult
        b2=sorted((round(w,10),tuple(np.round(np.abs(lam),10))) for w,pr,lam in bf)
        c2=sorted((round(w,10),l) for w,l in cf)
        err=max(err,max(abs(x[0]-y[0])+max(abs(np.array(x[1])-np.array(y[1]))) for x,y in zip(b2,c2)))
    print("m=5: max deviation closed form vs brute force (weights, |lambda| components):",err)
