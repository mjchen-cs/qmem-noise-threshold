# Erasure (loss) memory: storage ends at eps=1/2 (Q=max(0,1-2eps)). Learning: random codes rate R decode iff erased fraction<(1-R)/2
import numpy as np, itertools
L=np.log2
def D(a,b): return (a*L(a/b) if a>0 else 0)+(1-a)*L((1-a)/(1-b))
for eps in (.5,.55,.6,.64,.66,.6666,.67,.7):
    b=max((1-D((1-R)/2,eps)/R,R) for R in np.linspace(.002,1,5000))
    print('loss %.4f Q=%.3f Bell base %.4f  kappa %.4f  best coded base %.4f at R=%.3f'%(eps,max(0,1-2*eps),2*(1-eps)**.75,2-1.5*eps,2**b[0],b[1]))
# converse test at eps=2/3: sum_S 2^{|S^c|} 2^{H(S)-H(S^c)} <= 3^M over random stabilizer codes (R purifies)
rng=np.random.default_rng(1)
def rank(rows):
    rows=list(rows);r=0
    while rows:
        v=rows.pop()
        if v: r+=1; b=v&-v; rows=[x^v if x&b else x for x in rows]
    return r
def sp(a,b,M): m=2**M-1; return (bin((a>>M)&(b&m)).count('1')+bin((b>>M)&(a&m)).count('1'))&1
def code(M,r,bias):
    g=[]
    while len(g)<r:
        v=0
        for j in range(M):
            a=rng.choice(4,p=bias); v|=(int(a)&1)<<j|(int(a)>>1)<<(j+M)
        if all(sp(v,h,M)==0 for h in g) and rank(g+[v])==len(g)+1: g.append(v)
    return g
def val(M,g):
    r=len(g);H={}
    for S in range(2**M):
        c=(2**M-1)^S; mask=c|c<<M
        dimS=r-rank([x&mask for x in g])     # stabilizers supported in S
        H[S]=bin(S).count('1')-dimS
    f=2**M-1
    return sum(2.0**(bin(f^S).count('1')+H[S]-H[f^S]) for S in range(2**M))/3**M
mx={}
for M in range(1,8):
    v=[]
    for _ in range(250 if M<7 else 80):
        k=int(rng.integers(0,M+1));b=rng.dirichlet([1]*4)*.95+.0125
        v.append(val(M,code(M,M-k,b)))
    print('M',M,'max K at loss 2/3 over random stabilizer codes: %.6f'%max(v))
