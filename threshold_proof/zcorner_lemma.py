# Rigorous z-corner lemma (axis z), Arb ball arithmetic, depth-first.
# Coordinates: f = phi^2 (s = 1 - phi^2), alpha = phi*rho (rho in [0, sqrt 2]), beta = phi^2*kap (kap in [0,1]);
# ball: rho^2 + phi^2 kap^2 <= 2(1 - phi^2). Class 0: delta0, q0 = O(phi^6); classes 1-3: delta1 = 4 s phi^2, q1 = O(phi^4).
# Sufficient condition: th1 <= 1 and [ th0 <= 1  or  3 w1 (1-th1) d1 >= w0 (th0-1) d0 ], with th_c the excess bound.
# In the second case eps' > 0 on the box and we use the normalized form (divide by eps' phi^4):
#   12 s^2 (1-th1)/(eps' + 4 s phi^2 (1-eps')) ... (exact D1) - w0 (th0-1) (delta0/phi^6) phi^2 / D0 * ... >= 0
import sympy as sp, sys, time
from audit import Audit, dfs
from flint import arb
phi,rho,kap=sp.symbols('phi rho kap',nonnegative=True)
f=phi**2; s=1-f; al=phi*rho; be=phi**2*kap
w0=sp.expand(1-3*s*f); N0=[sp.expand(e) for e in (al**3+be**3, al**3-be**3, (2*s-1)*(1-s*f))]
dw0=sp.cancel(sp.expand(w0**2-N0[2]**2)/phi**6); qw0=sp.cancel(sp.expand(N0[0]**2+N0[1]**2)/phi**6)
if __name__=='__main__': print("class0: (w0^2-N0z^2)/phi^6 at phi=0:",sp.factor(dw0.subs(phi,0)),"; (N0x^2+N0y^2)/phi^6 at phi=0:",sp.factor(qw0.subs(phi,0)))
def comp(expr):
    P=sp.Poly(sp.expand(expr),phi,rho,kap); T=[(m,arb(sp.Rational(c).p)/arb(sp.Rational(c).q)) for m,c in zip(P.monoms(),P.coeffs())]
    def F(x):
        acc=arb(0)
        for (i,j,k),c in T: acc+=c*x[0]**i*x[1]**j*x[2]**k
        return acc
    return F
W0,DW0,QW0=comp(w0),comp(dw0),comp(qw0)
NZ0=comp(N0[2]); BALL=comp(2*(1-phi**2)-rho**2-phi**2*kap**2)
# class 1: A = alpha beta/(s f) = phi*rho*kap/s ; lambda_x^2+lambda_y^2 = 2(alpha^2+beta^2) = 2 phi^2 (rho^2 + phi^2 kap^2)
def iv(lo,hi): return arb((lo+hi)/2,(hi-lo)/2+1e-14*(1+abs(lo)+abs(hi)))
def check(box):
    P,R,K,r=[iv(*b) for b in box]; x=(P,R,K)
    if BALL(x).upper()<0: return ('discard_outside_ball',None)
    ep=1-r*r; S=1-P*P
    # class 0
    w=W0(x); dh=DW0(x); qh=QW0(x)
    if dh.lower()<=0: return (None,None)
    l0=NZ0(x)/w; P6=P**6; d0n=dh/(w*w)            # delta0 / phi^6
    delta0=P6*d0n; q0=P6*qh/(w*w)
    th0=2*ep/(1+r*l0)*(qh/dh)*(2-delta0+q0)
    # class 1 (three of them)
    l1=1-2*P*P; delta1=4*S*P*P; A=P*R*K/S; q1=A*A*2*P*P*(R*R+P*P*K*K)
    q1_over_d1=A*A*2*(R*R+P*P*K*K)/(4*S)
    th1=2*ep/(1+r*l1)*q1_over_d1*(2-delta1+q1)
    if (1-th1).lower()<=0: return (None,None)
    if (th0-1).upper()<=0: return ('th0<=1 and th1<1',min((1-th1).lower(),-(th0-1).upper()))
    if ep.lower()<=0: return (None,None)
    D0=ep+delta0-ep*delta0; D1=ep+delta1-ep*delta1
    # 3 w1 (1-th1) d1 - w0 (th0-1) d0 , divided by eps' phi^4 (w1 = S phi^2, d1 = eps' delta1/D1, d0 = eps' delta0/D0):
    lhs=3*S*(1-th1)*4*S/D1 - w*(th0-1)*d0n*P*P/D0
    if lhs.lower()>0: return ('compensation',lhs.lower())
    return (None,None)
def prove(f0,maxdepth=44):
    root=[(0.0,f0**0.5+1e-9),(0.0,2**0.5+1e-9),(0.0,1.0),(0.8,1.0)]
    return dfs(check,root,(f0**0.5,1.4,1.0,0.2),maxdepth,Audit())
if __name__=="__main__":
    f0=float(sys.argv[1]) if len(sys.argv)>1 else 0.25
    t0=time.time(); aud=prove(f0)
    aud.report('ineq2_zcorner_lemma',f"Inequality 2, z corner, axis z: relaxed bound <= 1 for s >= {1-f0}, r in [0.8,1]",
               f"(phi,rho,kap,r) in [0,sqrt({f0})] x [0,sqrt 2] x [0,1] x [0.8,1]; boxes outside the ball discarded",t0)
