# K_code <= 1 for [[5,1,3]] near the z-dephasing corner (all corners are equivalent under the A4 symmetry; F(0) is axis free).
# F(0)/sigma^2 = sum_c m_c e_c / w_c = P / Q, Q = prod_c w_c > 0.  Reduce mu^2 = 2 - zeta - sigma^2 c(tau), c = 4tau^2-4tau+3,
# P = A(sigma,tau,zeta) + mu B(sigma,tau,zeta). Weighted blow-up (sigma: 1, zeta: 2): chart I  zeta = theta sigma^2,
# chart II sigma = t u, zeta = u^2. In both charts divide by the weighted degree 2.
import sympy as sp, pickle, time, os
HERE=os.path.dirname(os.path.abspath(__file__))
S=pickle.load(open(os.path.join(HERE,'sym513.pkl'),'rb')); sig,tau,mu=sp.symbols('sigma tau mu',real=True)
zeta,theta,u,t=sp.symbols('zeta theta u t',nonnegative=True)
t0=time.time()
cl=[(m,sp.expand(w),sp.cancel(sp.expand(w**2-N[0]**2-N[1]**2-N[2]**2)/sig**2)) for m,w,N,info in S['z']]
Q=sp.Mul(*[w for m,w,e in cl])
P=sp.expand(sum(m*e*sp.Mul(*[w2 for j,(m2,w2,e2) in enumerate(cl) if j!=i]) for i,(m,w,e) in enumerate(cl)))
print("P terms",len(sp.Poly(P,sig,tau,mu).terms()),"[%.0fs]"%(time.time()-t0),flush=True)
c=4*tau**2-4*tau+3
Pp=sp.Poly(P,mu); A=0; B=0
for (k,),coef in zip(Pp.monoms(),Pp.coeffs()):
    red=(2-zeta-sig**2*c)**(k//2)
    if k%2==0: A+=coef*red
    else: B+=coef*red
A=sp.expand(A); B=sp.expand(B)
def wdeg_min(expr):
    Pq=sp.Poly(expr,sig,zeta); return min(a+2*b for (a,b) in Pq.monoms())
print("min weighted degree: A",wdeg_min(A)," B",wdeg_min(B),"[%.0fs]"%(time.time()-t0),flush=True)
lead=sp.expand(sum(coef*sig**a*zeta**b for (a,b),coef in zip(sp.Poly(A,sig,zeta).monoms(),sp.Poly(A,sig,zeta).coeffs()) if a+2*b==2))
Q0=sp.expand(Q.subs(sig,0)); print("leading part of A:",sp.factor(lead),"   Q at sigma=0:",Q0)
pickle.dump(dict(A=A,B=B,Q=sp.expand(Q),cl=cl),open(os.path.join(HERE,'blowup513.pkl'),'wb'))
