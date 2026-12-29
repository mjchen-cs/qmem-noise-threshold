"""Loss memory, all stabilizer codes (Theorem S21.2): K(G) <= kappa^m for keep probability p >= 1/3, checked three ways:
1. K from the stabilizer counts equals K = 2^-k E|V_A| (logical classes supported on the kept qubits) and, for small m, K from density matrices;
2. the one-step inequality K(G) <= b [K(G_X)+K(G_Y)+K(G_Z)] + (a-2b) K(G_I), a = 2p, b = (1-p)/2;
3. the six local cases of its proof, symbolically."""
import numpy as np, itertools
rng=np.random.default_rng(3)
def red(rows):
    B=[]
    for v in rows:
        for b in B: v=min(v,v^b)
        if v: B.append(v)
    return B
def sp(u,v,M): m=(1<<M)-1; return (bin((u>>M)&v&m).count('1')+bin((v>>M)&u&m).count('1'))&1
def grp(M,r):
    bias=rng.dirichlet([1]*4)*.95+.0125; g=[]
    for _ in range(4000):
        if len(g)==r: break
        v=0
        for j in range(M):
            c=int(rng.choice(4,p=bias)); v|=(c&1)<<j|(c>>1)<<(j+M)
        if v and all(sp(v,h,M)==0 for h in g) and len(red(g+[v]))>len(g): g.append(v)
    return g
def sub(gens,mask_zero):   # basis of combinations vanishing on mask_zero
    piv={};out=[]
    for v in gens:
        w=v
        while w&mask_zero:
            b=(w&mask_zero); b=b&-b
            if b in piv: w^=piv[b]
            else: piv[b]=w; w=None; break
        if w: out.append(w)
    return out
def K(gens,M,p):
    a,b=2*p,(1-p)/2; f=(1<<M)-1; g={S:len(sub(gens,(f^S)|(f^S)<<M)) for S in range(1<<M)}
    return sum(a**bin(A).count('1')*b**(M-bin(A).count('1'))*2.0**(g[f^A]-g[A]) for A in range(1<<M))
def dele(v,j,M):
    x,z=v&((1<<M)-1),v>>M; d=lambda y:(y&((1<<j)-1))|((y>>(j+1))<<j); return d(x)|d(z)<<(M-1)
def child(gens,j,M,s):  # s: 0 I,1 X,2 Z,3 Y ; elements with letter in {I,s} at j, j deleted
    X,Z=1<<j,1<<(j+M)
    if s==0: B=sub(gens,X|Z)
    elif s==1: B=sub(gens,Z)
    elif s==2: B=sub(gens,X)
    else:
        t=[v^((v&X)<<M) for v in gens]; B0=sub(t,Z); B=[v^((v&X)<<M) for v in B0]
    return red([dele(v,j,M) for v in B])
PM=[np.eye(2),np.array([[0,1],[1,0]]),np.diag([1,-1]),np.array([[0,-1j],[1j,0]])]
def mat(v,M):
    out=np.eye(1)
    for j in range(M): out=np.kron(out,PM[(v>>j&1)|((v>>(j+M)&1)<<1)])
    return out
def K_dense(gens,M,p):
    """from the definition: E_A tr[(rho_RA rho_A^-1/2)^2], rho = maximally entangled state of R with the code space"""
    d=2**M; Pi=np.eye(d,dtype=complex)
    for v in gens: Pi=Pi@(np.eye(d)+mat(v,M))/2
    w,V=np.linalg.eigh(Pi); C=V[:,w>.5]; k=C.shape[1]; psi=(C.T/np.sqrt(k)).reshape([k]+[2]*M); tot=0       # psi[r, q0..]
    for n in range(M+1):
        for A in itertools.combinations(range(M),n):
            B=[j for j in range(M) if j not in A]; t=np.transpose(psi,[0]+[1+j for j in A]+[1+j for j in B]).reshape(k*2**n,-1)
            r=t@t.conj().T; ra=np.einsum('iaib->ab',r.reshape(k,2**n,k,2**n)); e,U=np.linalg.eigh(ra); s=(U*np.where(e>1e-12,np.maximum(e,1e-12)**-.5,0))@U.conj().T
            Y=np.kron(np.eye(k),s); X=r@Y; tot+=p**n*(1-p)**(M-n)*np.trace(X@X).real
    return tot
if __name__=='__main__':
    e1=e2=0
    for t in range(150):
        M=int(rng.integers(1,6)); G=grp(M,int(rng.integers(0,M+1))); r=len(G); k=M-r; p=rng.uniform(.05,1); f=(1<<M)-1; g={S:len(sub(G,(f^S)|(f^S)<<M)) for S in range(1<<M)}
        EV=sum(p**bin(A).count('1')*(1-p)**(M-bin(A).count('1'))*2.0**(2*bin(A).count('1')-(r-g[f^A])-g[A]) for A in range(1<<M))/2**k
        x=K(G,M,p); e1=max(e1,abs(x-EV)/x)
        if M<=4: e2=max(e2,abs(x-K_dense(G,M,p))/x)
    print('formulas agree: logical counting %.1e, density matrices %.1e'%(e1,e2))
    w1=w2=-9;n=0
    for t in range(2500):
        M=int(rng.integers(1,8)); G=grp(M,int(rng.integers(0,M+1))); p=1/3 if t%2 else rng.uniform(1/3,1); a,b=2*p,(1-p)/2; x=K(G,M,p); w1=max(w1,x-(a+b)**M)
        for j in range(M):
            w2=max(w2,x-b*sum(K(child(G,j,M,s),M-1,p) for s in (1,2,3))-(a-2*b)*K(child(G,j,M,0),M-1,p)); n+=1
    print('max K - kappa^m = %.1e; one-step inequality, largest violation %.1e in %d steps'%(w1,w2,n))
    import sympy as sp_; a,b,s=sp_.symbols('a b s',nonnegative=True)
    for (u,v,su,sv) in ((0,0,0,0),(1,0,1,0),(2,0,3,0),(0,1,0,1),(0,2,0,3),(1,1,1,1)):   # dims of U,V and number of nonidentity letters
        L=b*2**u+a*sp_.Rational(1,2**v); same=1 if su and sv else 0
        Rh=b*((3-su-sv+2*same)+2*(su-same)+sp_.Rational(1,2)*(sv-same))+(a-2*b)
        print('dim U=%d dim V=%d: RHS-LHS ='%(u,v),sp_.factor(sp_.expand((Rh-L).subs(a,2*b+s))),'  (a = 2b + s, s >= 0)')
def K_het(gens,M,ps):
    """different keep probabilities p_j for the qubits"""
    f=(1<<M)-1; tot=0
    for A in range(1<<M):
        w=1.
        for j in range(M): w*=2*ps[j] if A>>j&1 else (1-ps[j])/2
        tot+=w*2.0**(len(sub(gens,A|A<<M))-len(sub(gens,(f^A)|(f^A)<<M)))
    return tot
if __name__=='__main__':
    w=-9;h=-9
    for t in range(4000):
        M=int(rng.integers(1,8)); G=grp(M,int(rng.integers(0,M+1))); ps=rng.uniform(0,1,M) if t%2 else rng.choice([.1,1/3,.6,.95],M)
        kap=np.prod([max(1,(1+3*q)/2) for q in ps]); w=max(w,K_het(G,M,ps)/kap-1)
        j=int(rng.integers(M)); q=max(ps[j],1/3); p2=list(ps); p2[j]=q; r=p2[:j]+p2[j+1:]; a,b=2*q,(1-q)/2
        h=max(h,K_het(G,M,p2)-b*sum(K_het(child(G,j,M,s),M-1,r) for s in (1,2,3))-(a-2*b)*K_het(child(G,j,M,0),M-1,r))
    print('different loss rates: max K/prod max(1,kappa_j) - 1 = %.1e, one-step inequality %.1e (4000 codes)'%(w,h))
