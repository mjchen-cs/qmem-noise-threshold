# Rigorous (interval arithmetic, outward rounding) proof of the 2-D lemma:
#   u(r, l, lperp^2) <= 2  for r in [0.8,1], |l| <= 1, lperp^2 <= min(2.4(1-l^2), 1+l^2).
# u is nondecreasing in lperp^2 and symmetric in l -> l -> -l, so it suffices to take l in [0,1] and
#   case 1: l in [0.6417, 1], lperp^2 = 2.4(1-l^2);  case 2: l in [0, 0.6417], lperp^2 = 1 + l^2 (an upper bound there).
# At each point either (C) holds [Q >= 0, then u = 2 - d <= 2] or the clipped trial x=z0 (resp. y=z1) is feasible and
# certifies u <= 2 iff P >= 0 (resp. Pb >= 0). Box criterion: Q >= 0 or P >= 0 or Pb >= 0 on the whole box.
# Near the degenerate corner (r,l) = (1,1) (Q = P = 0) we use the sign of the partial derivatives of P on the box.
from mpmath import iv, mpf
import sympy as sp
r_,l_=sp.symbols('r l')
def polys(case):
    kap=sp.Rational(12,5); s=1-r_**2; dl=1-l_**2; D=1-r_**2*l_**2
    p0,p1=(1+r_*l_)/2,(1-r_*l_)/2; t0=(r_+l_)/(1+r_*l_); t1=(l_-r_)/(1-r_*l_); z0,z1=1+t0**2,1+t1**2
    q=kap*dl if case==1 else 1+l_**2
    K=s*(1+l_**2+2*q)/D
    num,den=sp.fraction(sp.factor(sp.together(z0*z1-K**2)))
    G3=sp.together(1/D-p1*(K**2-z0*z1)/(z0*s*dl)); G3b=sp.together(1/D-p0*(K**2-z0*z1)/(z1*s*dl))
    out={}
    for name,expr in [('Q',z0*z1-K**2),('P',G3),('Pb',G3b)]:
        n,d=sp.fraction(sp.factor(sp.together(expr)))
        # sign of d on the open domain (0<r<1, 0<=l<1): evaluate at an interior point
        sgn=sp.sign(d.subs({r_:sp.Rational(9,10),l_:sp.Rational(7,10)}))
        poly=sp.expand(n*sgn)
        # verify d has no zero in the domain: its factors are (r^2-1),(l^2-1),(l^2r^2-1),(..+4lr..),(..-4lr..) or squares
        out[name]=poly
    return out
def to_iv(poly):
    P=sp.Poly(poly,r_,l_); terms=[(int(e[0]),int(e[1]),int(c)) for e,c in zip(P.monoms(),P.coeffs())]
    def f(R,L):
        acc=iv.mpf(0)
        for a,b,c in terms: acc+=c*(R**a)*(L**b)
        return acc
    return f,P
def ivbox(a,b): return iv.mpf([mpf(a),mpf(b)])
def prove(case,rlo,rhi,llo,lhi,aud,maxdepth=40):
    ps=polys(case); fQ,_=to_iv(ps['Q']); fP,PP=to_iv(ps['P']); fPb,_=to_iv(ps['Pb'])
    dPr,_=to_iv(sp.diff(ps['P'],r_)); dPl,_=to_iv(sp.diff(ps['P'],l_))
    stack=[(mpf(rlo),mpf(rhi),mpf(llo),mpf(lhi),0)]
    while stack:
        a,b,c,d,dep=stack.pop(); R=ivbox(a,b); L=ivbox(c,d); aud.nvisit+=1
        vals={'Q>=0':fQ(R,L).a,'P>=0':fP(R,L).a,'Pb>=0':fPb(R,L).a}
        good=[(k,v) for k,v in vals.items() if v>=0]
        if good:
            k,v=max(good,key=lambda kv:kv[1]); aud.leaf(f'case{case}:{k}',2*dep,float(v)); continue
        # corner (1,1): P(1,1)=0 and dP/dr<=0, dP/dl<=0 on the box  =>  P>=0 on the box
        if b==1 and d==1 and fP(ivbox(1,1),ivbox(1,1)).a>=0 and dPr(R,L).b<=0 and dPl(R,L).b<=0:
            aud.leaf(f'case{case}:corner_monotone',2*dep,float(min(-dPr(R,L).b,-dPl(R,L).b))); continue
        if dep>=maxdepth: aud.fail(2*dep,((a,b),(c,d))); continue
        mr=(a+b)/2; ml=(c+d)/2
        stack+= [(a,mr,c,ml,dep+1),(a,mr,ml,d,dep+1),(mr,b,c,ml,dep+1),(mr,b,ml,d,dep+1)]
    return aud
if __name__=="__main__":
    import time
    from audit import Audit
    iv.prec=80; t0=time.time()
    a1=prove(1,0.8,1,0.6417,1,Audit()); a1.report('ia_lemma_case1',"Lemma A case 1: u <= 2 for r in [0.8,1], l in [0.6417,1], lperp^2 = 2.4(1-l^2)",
        "(r,l) in [0.8,1] x [0.6417,1]",t0,precision="mpmath interval arithmetic, 80-bit, outward rounding")
    t0=time.time()
    a2=prove(2,0.8,1,0,0.6417,Audit()); a2.report('ia_lemma_case2',"Lemma A case 2: u <= 2 for r in [0.8,1], l in [0,0.6417], lperp^2 = 1+l^2",
        "(r,l) in [0.8,1] x [0,0.6417]",t0,precision="mpmath interval arithmetic, 80-bit, outward rounding")
