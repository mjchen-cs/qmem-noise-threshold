# Symbolic cross-check (SymPy) of every hard-coded formula used by the verification modules against the
# formulas stated in the LaTeX write-up (proof_draft.tex).  Each check is an exact identity or a sign statement.
import sympy as sp, itertools, json, os, time, pickle
from audit import HERE
T0=time.time(); R={}
def chk(name,cond): R[name]=bool(cond); print(('OK   ' if cond else 'FAIL ')+name,flush=True)
z=lambda e: sp.simplify(sp.expand(e))==0

# ---------- A. m=3 bit-flip classes: brute-force enumeration vs the closed forms in verify_ineq*.classes
pI,pX,pY,pZ=sp.symbols('p_I p_X p_Y p_Z',nonnegative=True)
pr={'I':pI,'X':pX,'Y':pY,'Z':pZ}; xbit={'I':0,'X':1,'Y':1,'Z':0}; zbit={'I':0,'X':0,'Y':1,'Z':1}
acc={}
for E in itertools.product('IXYZ',repeat=3):
    x=tuple(xbit[c] for c in E); syn=(x[0]^x[1],x[1]^x[2]); rep=x if x[0]==0 else tuple(1-b for b in x)
    xL=0 if x==rep else 1; zL=sum(zbit[c] for c in E)%2
    L={(0,0):'I',(1,0):'X',(1,1):'Y',(0,1):'Z'}[(xL,zL)]
    acc.setdefault(syn,{k:0 for k in 'IXYZ'}); acc[syn][L]+=sp.Mul(*[pr[c] for c in E])
s=pI+pZ; f=pX+pY; al=pI-pZ; be=pX-pY
import verify_ineq1 as V1
(w0,N0),(w1,N1)=V1.classes(al,be,s)
sub={pI:1-pX-pY-pZ}
for syn,v in acc.items():
    w=v['I']+v['X']+v['Y']+v['Z']; N=(v['I']+v['X']-v['Y']-v['Z'], v['I']-v['X']+v['Y']-v['Z'], v['I']-v['X']-v['Y']+v['Z'])
    wc,Nc=(w0,N0) if syn==(0,0) else (w1,N1)
    ok=z((w-wc).subs(sub)) and all(z((a**2-b**2).subs(sub)) for a,b in zip(N,Nc))
    chk(f"class formulas (weight, |N| componentwise) for syndrome {syn}",ok)

# ---------- B. qubit block from the probe state (aligned axis z); parameters of 'Normalized block parameters'
r,l=sp.symbols('r l',real=True); lx,ly=sp.symbols('l_x l_y',real=True)
a,b=(1+r)/2,(1-r)/2
psi=sp.Matrix([sp.sqrt(a),0,0,sp.sqrt(b)]); rho=psi*psi.T
I2=sp.eye(2); X=sp.Matrix([[0,1],[1,0]]); Y=sp.Matrix([[0,-sp.I],[sp.I,0]]); Z=sp.Matrix([[1,0],[0,-1]])
lam=(lx,ly,l); pp=[(1+lx+ly+l)/4,(1+lx-ly-l)/4,(1-lx+ly-l)/4,(1-lx-ly+l)/4]
K2=lambda A,B: sp.kronecker_product(A,B)
rhoN=sp.zeros(4,4)
for p_,P in zip(pp,[I2,X,Y,Z]): rhoN+=p_*K2(I2,P)*rho*K2(I2,P).H
rhoN=sp.simplify(rhoN)
def ptrace_S(M):   # trace over system (first factor), result on memory
    return sp.Matrix(2,2,lambda i,j: M[i,j]+M[2+i,2+j])
rA=ptrace_S(rhoN)
omega=K2(I2/2,rA)
def DP(P):   # D_P = (1/d) P (x) Tr_S[(P^T (x) I) rho] with the convention of sector_ops
    T=sp.zeros(2,2)
    for i in range(2):
        for j in range(2):
            T+=P[j,i]*sp.Matrix(2,2,lambda x_,y_: rhoN[2*i+x_,2*j+y_])
    return K2(P,T)/2
Ds=[sp.simplify(DP(P)) for P in [I2,X,Y,Z]]
idx=[0,3]                                  # even block: |00>, |11>
blk=lambda M: sp.Matrix(2,2,lambda i,j: M[idx[i],idx[j]])
om=blk(omega); Db=[blk(D) for D in Ds]
chk("omega even block = diag((1+rl)/4,(1-rl)/4)", z(om[0,0]-(1+r*l)/4) and z(om[1,1]-(1-r*l)/4) and z(om[0,1]))
diagZ=[D for D in Db if not z(D[0,1])==False]
uz=[D for D in Db if z(D[0,1]) and not (z(D[0,0]-om[0,0]) and z(D[1,1]-om[1,1]))]
chk("diagonal letter u_{0,1} = (l +- r)/4", len(uz)==1 and z(uz[0][0,0]-(l+r)/4) and z(uz[0][1,1]-(l-r)/4))
c2=sum(sp.expand(D[0,1]**2) for D in Db)      # entries are real
q=lx**2+ly**2
chk("off-diagonal c'^2 = c^2/(q0 q1) = (1-r^2) q/(1-r^2 l^2)", z(sp.simplify(c2/(om[0,0]*om[1,1]))-(1-r**2)*q/(1-r**2*l**2)))
# odd block equivalent by U = X_S (x) I_L
idx_o=[1,2]; blko=lambda M: sp.Matrix(2,2,lambda i,j: M[idx_o[i],idx_o[j]])
chk("odd block: omega eigenvalues equal those of the even block", set(sp.simplify(e) for e in blko(omega).eigenvals())==set(sp.simplify(e) for e in om.eigenvals()))
# ---------- C. identities eq:id1, eq:id2, eq:K2
qq=sp.symbols('q',nonnegative=True)
eps=1-r**2; dl=1-l**2; D=1-r**2*l**2
p0,p1=(1+r*l)/2,(1-r*l)/2; t0=(r+l)/(1+r*l); t1=(l-r)/(1-r*l); z0,z1=1+t0**2,1+t1**2; h=1+t0*t1
cp2=eps*qq/D; K=h+2*cp2
chk("t0 = u0/q0, t1 = u1/q1", z(t0-((l+r)/4)/((1+r*l)/4)) and z(t1-((l-r)/4)/((1-r*l)/4)))
chk("h = eps(1+l^2)/D", z(h-eps*(1+l**2)/D))
chk("t0 - t1 = 2 r delta/D", z(t0-t1-2*r*dl/D))
chk("z0 z1 = h^2 + (t0-t1)^2", z(z0*z1-h**2-(t0-t1)**2))
chk("p0 z0 + p1 z1 = 2 - eps delta/D", z(p0*z0+p1*z1-(2-eps*dl/D)))
chk("sqrt(p0 p1) = sqrt(D)/2", z(p0*p1-D/4))
chk("K = h + 2c'^2 = eps(1+l^2+2q)/D", z(K-eps*(1+l**2+2*qq)/D))
chk("K^2 - z0 z1 = 4[eps^2 q (2-delta+q) - r^2 delta^2]/D^2", z(K**2-z0*z1-4*(eps**2*qq*(2-dl+qq)-r**2*dl**2)/D**2))
# ---------- D. theta lemma: p1/z0 <= (1-rl)/2 = D/(2(1+rl))
expr=sp.factor(sp.simplify((1-r*l)/2-p1/z0))
chk("theta lemma: (1-rl)/2 - p1/z0 = (1-rl)(r+l)^2/(2[(1+rl)^2+(r+l)^2]) >= 0", z(expr-(1-r*l)*(r+l)**2/(2*((1+r*l)**2+(r+l)**2))))
th=2*eps/(1+r*l)*qq/dl*(2-dl+qq); d=eps*dl/D
chk("theta d = D/(2(1+rl)) * 4 eps^2 q (2-delta+q)/D^2", z(th*d-D/(2*(1+r*l))*4*eps**2*qq*(2-dl+qq)/D**2))
# ---------- E. Petz block value and 1 - Petz_code = (eps/2) F
Pblk=(om[0,0]**2/om[0,0]+om[1,1]**2/om[1,1]+((l+r)/4)**2/om[0,0]+((l-r)/4)**2/om[1,1]+2*(cp2*om[0,0]*om[1,1])/sp.sqrt(om[0,0]*om[1,1]))/(om[0,0]+om[1,1])
chk("Petz block value P = 2 - eps delta/D + eps q/sqrt(D)", sp.simplify(sp.simplify(Pblk-(2-eps*dl/D+eps*qq/sp.sqrt(D))).subs({r:sp.Rational(3,7),l:sp.Rational(2,5),qq:sp.Rational(1,3)}))==0
    and z((Pblk-(2-eps*dl/D)).subs(qq,0)))
sD=sp.sqrt(D)
chk("Delta F / r^2 per class: delta/D - q/sqrt D - (delta - q) = r^2 l^2/(sqrt D (1+sqrt D)) (delta(1+1/sqrt D) - q)",
    z(sp.simplify((dl/D-qq/sD-(dl-qq))-r**2*l**2/(sD*(1+sD))*(dl*(1+1/sD)-qq))))
# ---------- F. Lemma A polynomials (ia_lemma.py): G3 equals the LaTeX G, and the denominators have the stated factors
import ia_lemma as IA
r_,l_=IA.r_,IA.l_
G_tex=(2-p0*z0-p1*K**2/z0)/(eps*dl)
G3=1/D-p1*(K**2-z0*z1)/(z0*eps*dl)
chk("G = (2 - p0 z0 - p1 K^2/z0)/(eps delta) equals the form used in ia_lemma", z(sp.together(G_tex-G3)))
for case,qv in ((1,sp.Rational(12,5)*dl),(2,1+l**2)):
    Gc=sp.factor(sp.together(G3.subs(qq,qv)))
    num,den=sp.fraction(Gc)
    ps=IA.polys(case)
    ratio=sp.simplify(ps['P'].subs({r_:r,l_:l})/num)
    chk(f"ia_lemma case {case}: P polynomial = numerator of G up to a nonzero constant", ratio.is_number and ratio!=0)
    facs=[f for f,_ in sp.factor_list(den)[1]]
    # every factor divides (r^2-1)(l^2-1)(r^2 l^2-1)[(lr-1)^2+(l-r)^2][(lr+1)^2+(l+r)^2]; each such factor has constant sign on [0,1)^2
    allowed=lambda f: any(z(f-g) or z(f+g) for g in (r-1,r+1,l-1,l+1,l*r-1,l*r+1,sp.expand((l*r-1)**2+(l-r)**2),sp.expand((l*r+1)**2+(l+r)**2)))
    chk(f"ia_lemma case {case}: denominator = product of factors of (r^2-1),(l^2-1),(r^2l^2-1),(lr-+1)^2+(l-+r)^2 (constant sign on [0,1)^2)", all(allowed(f) for f in facs))
# ---------- G. x-corner symbolic data and limits; z-corner limits
import subprocess, sys
S=pickle.load(open(os.path.join(HERE,'xcorner_sym.pkl'),'rb'))
sig,mu,tau=sp.symbols('sigma mu tau',nonnegative=True)
chk("x corner: w^2 delta/sigma^2 -> 3/8 (both classes)", all(z(S[k][2].subs(sig,0)-sp.Rational(3,8)) for k in '01'))
chk("x corner: w0^2 q0/sigma^2 -> 9 mu^2/2, w1^2 q1/sigma^2 -> mu^2/2", z(S['0'][3].subs(sig,0)-sp.Rational(9,2)*mu**2) and z(S['1'][3].subs(sig,0)-mu**2/2))
chk("x corner: ball/sigma^2 = 1 - 4 mu^2 + O(sigma)", z(S['ball'].subs(sig,0)-(1-4*mu**2)))
u_=sig*mu; a_=sig**2*tau; b_=sig**2*(1-tau); s_=sp.Rational(1,2)+u_; al_=s_-a_; be_=1-s_-b_
(xw0,xN0),(xw1,xN1)=V1.classes(al_,be_,s_)
chk("x corner pickle matches the class formulas (w, N_x)", z(S['0'][0]-xw0) and z(S['0'][1]-xN0[0]) and z(S['1'][0]-xw1) and z(S['1'][1]-xN1[0]))
chk("x corner pickle: delta w^2/sigma^2 and q w^2/sigma^2 (axis x)", all(z(S[k][2]*sig**2-(w**2-N[0]**2)) and z(S[k][3]*sig**2-(N[1]**2+N[2]**2)) for k,(w,N) in (('0',(xw0,xN0)),('1',(xw1,xN1)))))
phi,rho_,kap=sp.symbols('phi rho kap',nonnegative=True)
f2=phi**2; s2=1-f2; (zw0,zN0),(zw1,zN1)=V1.classes(phi*rho_,phi**2*kap,s2)
chk("z corner: (w0^2 - N0z^2)/phi^6 -> 4", z(sp.cancel((zw0**2-zN0[2]**2)/phi**6).subs(phi,0)-4))
chk("z corner: (N0x^2 + N0y^2)/phi^6 -> 2 rho^6", z(sp.cancel((zN0[0]**2+zN0[1]**2)/phi**6).subs(phi,0)-2*rho_**6))
chk("z corner: delta_1 = 4 s phi^2 (axis z)", z(1-(zN1[2]/zw1)**2-4*s2*phi**2))
chk("z corner: class-1 q1 = 2 phi^2 rho^2 kap^2 (rho^2+phi^2 kap^2) phi^2/s^2 as hard-coded", z((zN1[0]**2+zN1[1]**2)/zw1**2-2*phi**2*rho_**2*kap**2*(rho_**2+phi**2*kap**2)*phi**2/s2**2))
chk("weights: w0 + 3 w1 = 1", z(w0+3*w1-1))
ok=all(R.values())
out=dict(module="sympy_crosscheck",claim="hard-coded formulas of all modules agree with the LaTeX statements",precision="exact symbolic (SymPy %s)"%sp.__version__,
         checks=R,n_checks=len(R),runtime_s=round(time.time()-T0,1),status="PASSED" if ok else "FAILED")
os.makedirs(os.path.join(HERE,'audit'),exist_ok=True); json.dump(out,open(os.path.join(HERE,'audit','sympy_crosscheck.json'),'w'),indent=1)
print(f"[sympy_crosscheck] {out['status']} ({sum(R.values())}/{len(R)})")
