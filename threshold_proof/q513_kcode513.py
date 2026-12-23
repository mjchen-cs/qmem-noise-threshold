# Theorem (r = 0): for the [[5,1,3]] code under every Pauli channel with |lambda| <= 1, K_code = sum_c |N_c|^2 / w_c <= 1,
# i.e. F(0) = sum_c (w_c^2 - |N_c|^2)/w_c >= 0.  Symmetries: transversal X->Y->Z (cyclic on (pX,pY,pZ)) and the logicals
# XXXXX, YYYYY, ZZZZZ (sign flips of two lambda components): fundamental domain lambda_x, lambda_z >= 0.
#  corner lemma (z corner; the other five corners are images under the symmetries), two charts of a weighted blow-up;
#  main region: depth-first Arb bisection in lambda coordinates outside the six corner regions lambda_i^2... |lambda_i| >= 1-2h.
import pickle, sys, time, os, sympy as sp
HERE=os.path.dirname(os.path.abspath(__file__))
from flint import arb
from audit import Audit, dfs
PAD=1e-14
def iv(lo,hi): return arb((lo+hi)/2,(hi-lo)/2+PAD*(1+abs(lo)+abs(hi)))
def comp_naive(expr,syms):
    P=sp.Poly(sp.expand(expr),*syms); T=[(m,arb(sp.Rational(c).p)/arb(sp.Rational(c).q)) for m,c in zip(P.monoms(),P.coeffs())]
    def F(x):
        acc=arb(0)
        for e,c in T:
            tt=c
            for xi,ei in zip(x,e):
                if ei: tt*=xi**ei
            acc+=tt
        return acc
    return F
def comp(expr,syms):
    """Mean-value form: f(X) is contained in f(c) + sum_i df/dx_i(X) (X_i - c_i), c = midpoint of the box (exact)."""
    f0=comp_naive(expr,syms); grads=[comp_naive(sp.diff(expr,s_),syms) for s_ in syms]
    def F(x):
        c=[arb(xi.mid()) for xi in x]
        val=f0(c)
        for g,xi,ci in zip(grads,x,c):
            val+=g(x)*(xi-ci)
        naive=f0(x)
        lo=max(float(val.lower()),float(naive.lower())); hi=min(float(val.upper()),float(naive.upper()))
        lo-=PAD*(1+abs(lo)); hi+=PAD*(1+abs(hi))
        return arb((lo+hi)/2,(hi-lo)/2)
    return F
def _unused(expr,syms):
    P=sp.Poly(sp.expand(expr),*syms); T=[(m,arb(sp.Rational(c).p)/arb(sp.Rational(c).q)) for m,c in zip(P.monoms(),P.coeffs())]
    def F(x):
        acc=arb(0)
        for e,c in T:
            tt=c
            for xi,ei in zip(x,e):
                if ei: tt*=xi**ei
            acc+=tt
        return acc
    return F
sig,tau=sp.symbols('sigma tau',real=True); zeta,theta,u,t=sp.symbols('zeta theta u t',nonnegative=True)
B=pickle.load(open(os.path.join(HERE,'blowup513.pkl'),'rb')); A=B['A']; Q=B['Q']
cc=4*tau**2-4*tau+3
A1=sp.cancel(sp.expand(A.subs(zeta,theta*sig**2))/sig**2)            # chart I
A2=sp.cancel(sp.expand(A.subs({sig:t*u,zeta:u**2}))/u**2)             # chart II
QI=sp.expand(Q.subs(sig,sig)); QII=sp.expand(Q.subs(sig,t*u))
FA1=comp(A1,(sig,tau,theta)); FA2=comp(A2,(u,t,tau))
FQ1=comp(Q,(sig,tau,sp.Symbol('mu',real=True))) if False else None
REAL1=comp(2-sig**2*(theta+cc),(sig,tau,theta)); REAL2=comp(2-u**2-t**2*u**2*cc,(u,t,tau))
# Q: product of class weights; it contains mu -> evaluate via mu^2 reduction is not needed: Q > 0 is proved directly from
# w_c >= sum of products of probabilities; near the corner every w_c is within 1/16 +- O(sigma): bound below by Arb on mu-boxes.
S=pickle.load(open(os.path.join(HERE,'sym513.pkl'),'rb')); mu=sp.Symbol('mu',real=True)
W=[comp(w,(sig,tau,mu)) for m,w,N,info in S['z']]
def wpos(s_,t_,pieces=16):  # all class weights > 0 on the box, for every mu in [-sqrt2, sqrt2] (mu split into pieces)
    M=2**0.5+1e-9; edges=[-M+2*M*k/pieces for k in range(pieces+1)]
    return all(Wc((s_,t_,iv(edges[k],edges[k+1]))).lower()>0 for k in range(pieces) for Wc in W)
def chk1(box):
    s_,t_,th=[iv(*b) for b in box]
    if REAL1((s_,t_,th)).upper()<0: return ('discard_outside_ball',None)
    v=FA1((s_,t_,th)).lower()
    if v>0 and wpos(s_,t_): return ('A/sigma^2>0 (chart I)',v)
    return (None,None)
def chk2(box,h):
    u_,t_,ta=[iv(*b) for b in box]
    if REAL2((u_,t_,ta)).upper()<0: return ('discard_outside_ball',None)
    if max(0.0,float((t_*u_).lower()))**2>h: return ('discard_outside_corner',None)
    v=FA2((u_,t_,ta)).lower()
    sg=t_*u_
    if v>0 and wpos(iv(max(0.0,float(sg.lower())),float(sg.upper())),ta): return ('A/u^2>0 (chart II)',v)
    return (None,None)
# ---- main region in lambda coordinates
lx,ly,lz=sp.symbols('lx ly lz',real=True)
CL=[(m,comp(w,(lx,ly,lz)),[comp(n,(lx,ly,lz)) for n in N]) for m,w,N in S['LAM']]
def chkmain(box,h):
    X,Y,Z=[iv(*b) for b in box]
    p=[(1+X+Y+Z)/4,(1+X-Y-Z)/4,(1-X+Y-Z)/4,(1-X-Y+Z)/4]
    if any(pp.upper()<0 for pp in p) or (1-X*X-Y*Y-Z*Z).upper()<0: return ('discard_outside_domain',None)
    lo=1-2*h
    if X.lower()>=lo or Z.lower()>=lo or Y.lower()>=lo or (-Y).lower()>=lo: return ('corner_lemma',None)
    tot=arb(0)
    for m,Wf,Nf in CL:
        w=Wf((X,Y,Z))
        if w.lower()<=0: return (None,None)
        tot+=m*(w*w-sum(f((X,Y,Z))**2 for f in Nf))/w
    v=tot.lower()
    return ('F(0)>0',v) if v>0 else (None,None)
if __name__=="__main__":
    h=float(sys.argv[1]) if len(sys.argv)>1 else 0.1
    which=sys.argv[2] if len(sys.argv)>2 else 'corner,main'
    if 'corner' in which:
        t0=time.time(); sm=h**0.5+1e-9
        a1=dfs(chk1,[(0.0,sm),(0.0,1.0),(0.0,1.0)],(sm,1.0,1.0),40,Audit())
        a1.report('q513_kcode_corner_chartI',f"[[5,1,3]] K_code<=1 near the z corner, zeta <= sigma^2, sigma^2 <= {h}",f"(sigma,tau,theta) in [0,sqrt({h})] x [0,1] x [0,1]",t0)
        t0=time.time()
        a2=dfs(lambda b: chk2(b,h),[(0.0,2**0.5+1e-9),(0.0,1.0),(0.0,1.0)],(1.4,1.0,1.0),40,Audit())
        a2.report('q513_kcode_corner_chartII',f"[[5,1,3]] K_code<=1 near the z corner, zeta >= sigma^2, sigma^2 <= {h}",f"(u,t,tau) in [0,sqrt2] x [0,1] x [0,1], sigma=t u, zeta=u^2",t0)
    if 'main' in which:
        t0=time.time()
        a3=dfs(lambda b: chkmain(b,h),[(0.0,1.0),(-1.0,1.0),(0.0,1.0)],(1.0,2.0,1.0),40,Audit())
        a3.report('q513_kcode_main',f"[[5,1,3]] K_code<=1 outside the corner regions |lambda_i| >= {1-2*h}",
                  "(lambda_x,lambda_y,lambda_z) in [0,1] x [-1,1] x [0,1] (Klein-reduced), outside ball/tetrahedron discarded",t0)
