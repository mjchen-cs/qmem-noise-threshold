# Loss 2/3: K = E_A |V_A| / 2^k, A keeps each qubit w.p. 1/3, V_A = logical classes with a representative supported on A.
# k=1: x,y,z anticommute, so for a uniform 3-colouring the events x in V_A, y in V_B, z in V_C exclude one another: P_x+P_y+P_z<=1, K<=1.
import numpy as np
rng=np.random.default_rng(5)
def rank(rows):
    rows=list(rows);r=0
    while rows:
        v=rows.pop()
        if v: r+=1;b=v&-v;rows=[x^v if x&b else x for x in rows]
    return r
def sp(a,b,M): m=2**M-1; return (bin((a>>M)&(b&m)).count('1')+bin((b>>M)&(a&m)).count('1'))&1
def code(M,r):
    bias=rng.dirichlet([1]*4)*.95+.0125;g=[]
    while len(g)<r:
        v=0
        for j in range(M):
            a=int(rng.choice(4,p=bias));v|=(a&1)<<j|(a>>1)<<(j+M)
        if all(sp(v,h,M)==0 for h in g) and rank(g+[v])==len(g)+1:g.append(v)
    return g
worst=0;eqmax=0
for t in range(1500):
    M=int(rng.integers(1,7));k=int(rng.integers(1,M+1));g=code(M,M-k);r=M-k;f=2**M-1
    ell={}
    for S in range(2**M):
        c=f^S;gS=r-rank([x&(c|c<<M) for x in g]);gc=r-rank([x&(S|S<<M) for x in g])
        s=bin(S).count('1');ell[S]=2*s-(r-gc)-gS          # dim N_S - dim G_S
    assert all(ell[S]+ell[f^S]==2*k for S in ell)            # cleaning lemma
    K=sum(2.0**ell[S]*2.0**(M-bin(S).count('1')) for S in ell)/3**M/2**k
    worst=max(worst,K)
    if k==1:                                                 # pointwise check of the 3-colouring bound
        for col in range(3**M):
            m=[0,0,0];c=col
            for j in range(M): m[c%3]|=1<<j;c//=3
            eqmax=max(eqmax,sum(2**ell[x] for x in m))
print('max K any k:',worst,' k=1: max over colourings of |V_A|+|V_B|+|V_C| =',eqmax,'(bound 6)')
