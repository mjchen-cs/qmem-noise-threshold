"""Certificate for the CSS lemma (Conjecture S7.3) with dim A = 1.
(1) All seven bias types: the cleared numerator of D has non-negative Bernstein coefficients on [0,1]^7 (exact rationals).
(2) Closed form when all qubits lie in supp(A): D = sum_{g in G8} g[ YZW(1-X)(1-Y) / ((1-YW)(1-XYZW)) ] (symbolic identity).
Run: python css_d1_certificate.py   (needs sympy, numpy)"""
import itertools, numpy as np, sympy as sp
from fractions import Fraction
from math import comb
def law_polys(types, b):
    G=list(itertools.product((0,1),repeat=3)); ip=lambda z,v: sum(i*j for i,j in zip(z,v))%2
    chat={z:sp.Mul(*[b[k] for k,v in enumerate(types) if ip(z,v)]) for z in G}
    return {y:sum(chat[z]*(-1)**ip(z,y) for z in G) for y in G}          # 8 x probability
def blocks(P):
    out={}
    for s in (0,1):
        P0=P[(s,0,0)]+P[(s,0,1)]; P1=P[(s,1,0)]+P[(s,1,1)]
        out[s]=(sp.expand(P0),sp.expand(P1),sp.expand(P[(s,0,0)]-P[(s,0,1)]),sp.expand(P[(s,1,0)]-P[(s,1,1)]))
    return out
# (1) Bernstein certificate, seven types
types=[v for v in itertools.product((0,1),repeat=3) if any(v)]
b=sp.symbols('b0:7'); B=blocks(law_polys(types,b))
num=0
for s in (0,1):
    P0,P1,U0,U1=B[s]; o=B[1-s][0]*B[1-s][1]*(B[1-s][0]+B[1-s][1])
    num+=(P0-P1)*(U0**2*P1-U1**2*P0)*o
Pn=sp.Poly(sp.expand(num),*b); assert all(e%2==0 for m in Pn.monoms() for e in m)
deg=[max(m[i]//2 for m in Pn.monoms()) for i in range(7)]
T=np.zeros([d+1 for d in deg],dtype=object); T[...]=Fraction(0)
for m,c in zip(Pn.monoms(),Pn.coeffs()): T[tuple(e//2 for e in m)]=Fraction(int(c))
for ax,n in enumerate(deg):
    Mx=np.array([[Fraction(comb(i,j),comb(n,j)) if j<=i else Fraction(0) for j in range(n+1)] for i in range(n+1)],dtype=object)
    T=np.moveaxis(np.tensordot(Mx,np.moveaxis(T,ax,0),axes=(1,0)),0,ax)
mn=min(T.flat); print(f"(1) {len(Pn.terms())} terms, degrees {deg}, {T.size} Bernstein coefficients, min = {mn}")
assert mn>=0
# (2) closed form, four types in supp(A): (1,sigma,x) with squared biases X,Y,Z,W for (0,0),(1,0),(0,1),(1,1)
p,q,r,u=sp.symbols('p q r u',positive=True)
t4=[(1,0,0),(1,1,0),(1,0,1),(1,1,1)]; B4=blocks(law_polys(t4,(p,q,r,u)))
# the P's are 8 x probabilities and D is homogeneous of degree 1 in them, hence the factor 1/8
D=sum((P0-P1)*(U0**2*P1-U1**2*P0)/(P0*P1*(P0+P1)) for P0,P1,U0,U1 in B4.values())/8
X,Y,Z,W=p**2,q**2,r**2,u**2
term=lambda X,Y,Z,W: Y*Z*W*(1-X)*(1-Y)/((1-Y*W)*(1-X*Y*Z*W))
G8=[(X,Y,Z,W),(Z,Y,X,W),(X,W,Z,Y),(Z,W,X,Y),(Y,X,W,Z),(W,X,Y,Z),(Y,Z,W,X),(W,Z,Y,X)]
closed=sum(term(*g) for g in G8)
print("(2) closed form minus D:",sp.simplify(sp.together(closed-D)))
