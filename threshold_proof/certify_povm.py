# Rigorous (Arb) certification of the 4-site collective-POVM counterexample.
# The instance is the single-qubit-memory block with the float parameters below (taken as exact numbers).
# POVM: rank-one M_x = |m_x><m_x| built from the twirled LP ensemble (float vectors, taken as exact).
# Exactness: Sigma = sum_x M_x differs from I by eta <= Gershgorin bound; the scaled family (1-eta) M_x plus the
# extra element E = I - (1-eta) Sigma >= 0 is an exact POVM whose value is >= (1-eta) * V(M) (chi^2 terms >= 0,
# value is positively homogeneous of degree 1).  The best product value is the closed form of the single-block
# optimum (sigma_x basis, C < 0), raised to the 4th power.
import sys, itertools, numpy as np
from flint import arb, arb_mat
from block_letters import letters, kfold
import os, json, time
HERE=os.path.dirname(os.path.abspath(__file__)); T0=time.time()
from scipy.linalg import sqrtm
r=0.5415136904655921; lam=(-0.1629,-0.5853,0.4283); n=4
w,L=letters(r,lam); w=np.real(w); L=[np.real(x) for x in L]
W,DD=kfold(w,L,n)
ens=np.load(os.path.join(HERE,'data','ens_n4.npy')); Z=np.diag([1,-1.]); I2=np.eye(2)
def kr(ms):
    o=np.array([[1.0]])
    for m in ms:o=np.kron(o,m)
    return o
def perm_op(pi):
    D=2**n; P=np.zeros((D,D))
    for i in range(D):
        b=[(i>>(n-1-j))&1 for j in range(n)]; nb=[b[pi[j]] for j in range(n)]; P[int(''.join(map(str,nb)),2),i]=1
    return P
Zs=[kr([Z if b else I2 for b in t]) for t in itertools.product([0,1],repeat=n)]
Ps=[perm_op(pi) for pi in itertools.permutations(range(n))]
S=np.real(sqrtm(W)); Si=np.linalg.inv(S); tw=np.trace(W)
vecs=[]
for row in ens:
    pk,v=row[0],row[1:]
    for Zm in Zs:
        for P in Ps: vecs.append(np.sqrt(tw*pk/len(Zs)/len(Ps))*(Si@(P@Zm@v)))
D=2**n
A=lambda M: arb_mat([[arb(float(M[i,j])) for j in range(M.shape[1])] for i in range(M.shape[0])])
Wa=A(W); DDa=[A(Dm) for Dm in DD]
# Sigma and Gershgorin bound on ||Sigma - I||
Sig=[[arb(0)]*D for _ in range(D)]
mv=[[arb(float(x)) for x in v] for v in vecs]
for v in mv:
    for i in range(D):
        vi=v[i]
        for j in range(D): Sig[i][j]+=vi*v[j]
eta=max(sum(abs(Sig[i][j]-(1 if i==j else 0)) for j in range(D)).upper() for i in range(D))
eta=arb(float(eta)*1.0000001+1e-300)
print("Gershgorin bound on ||Sigma - I||:",eta)
def quad(Ma,v):
    s=arb(0)
    for i in range(D):
        if v[i]==0: continue
        row=arb(0)
        for j in range(D): row+=Ma[i,j]*v[j]
        s+=v[i]*row
    return s
V=arb(0)
for v in mv:
    den=quad(Wa,v)
    V+=sum(quad(Dm,v)**2 for Dm in DDa)/den
Vcert=(1-eta)*V
# single-block optimum (closed form, C<0: value = tr(w) * h(g'))
q=np.diag(w); t=np.diag(L[1])/q; cp2=L[2][0,1]**2/(q[0]*q[1])
qa=[arb(float(x)) for x in q]; ta=[arb(float(L[1][b,b]))/qa[b] for b in (0,1)]; cpa2=arb(float(L[2][0,1]))**2/(qa[0]*qa[1])
tb=(ta[0]+ta[1])/2; tau=(ta[0]-ta[1])/2; Aa=1+tb*tb+cpa2; Ba=2*tb*tau; Ca=tau*tau-cpa2; gp=(qa[0]-qa[1])/(qa[0]+qa[1])
assert Ca.upper()<0
V1=(qa[0]+qa[1])*(Aa+Ba*gp+Ca*gp*gp)
print("single-block optimum V1 =",V1)
print("certified collective value >=",Vcert.lower(),"   product optimum V1^4 =",V1**4)
print("CERTIFIED GAP > 0:", (Vcert-V1**4).lower()>0, "  ratio lower bound:", (Vcert/V1**4).lower())
import flint
gap_ok=(Vcert-V1**4).lower()>0
audit=dict(module="certify_povm", claim="K_c(4) > K_c(1)^4 for the stated qubit-block instance (non-multiplicativity)",
  domain="single instance r=0.5415136904655921, lambda=(-0.1629,-0.5853,0.4283), n=4", precision_bits=flint.ctx.prec,
  povm_elements=len(vecs)+1, gershgorin_eta=float(eta.upper()), certified_collective_lower=float(Vcert.lower()),
  product_optimum_upper=float((V1**4).upper()), ratio_lower=float((Vcert/V1**4).lower()), min_margin=float((Vcert-V1**4).lower()),
  runtime_s=round(time.time()-T0,1), status="PASSED" if gap_ok else "FAILED")
os.makedirs(os.path.join(HERE,'audit'),exist_ok=True); json.dump(audit,open(os.path.join(HERE,'audit','certify_povm.json'),'w'),indent=1)
