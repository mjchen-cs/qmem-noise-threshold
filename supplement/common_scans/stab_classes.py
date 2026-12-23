# Syndrome classes of an [[n,1]] stabilizer code under i.i.d. Pauli noise: for each syndrome, the logical Pauli
# distribution relative to a fixed representative (the choice only flips signs of lambda components).
import numpy as np, itertools
def pauli_to_bits(s):
    x=np.array([c in 'XY' for c in s],int); z=np.array([c in 'ZY' for c in s],int); return x,z
def sym(a,b): return (a[0]@b[1]+a[1]@b[0])%2
CODES={
 '513':(['XZZXI','IXZZX','XIXZZ','ZXIXZ'],'XXXXX','ZZZZZ'),
 '713':(['IIIXXXX','IXXIIXX','XIXIXIX','IIIZZZZ','IZZIIZZ','ZIZIZIZ'],'XXXXXXX','ZZZZZZZ'),
}
def build(code):
    gens,XL,ZL=CODES[code]; n=len(XL); G=[pauli_to_bits(g) for g in gens]; Xl=pauli_to_bits(XL); Zl=pauli_to_bits(ZL)
    table=[]   # per error: (syndrome tuple, x bits, z bits, counts of I,X,Y,Z)
    for e in itertools.product('IXYZ',repeat=n):
        b=pauli_to_bits(e); syn=tuple(sym(b,g) for g in G)
        table.append((syn,b,[e.count(c) for c in 'IXYZ']))
    reps={}
    for syn,b,_ in table:
        if syn not in reps: reps[syn]=b
    entries=[]
    for syn,b,cnt in table:
        r=reps[syn]; N=((b[0]+r[0])%2,(b[1]+r[1])%2)
        xL=sym(N,Zl); zL=sym(N,Xl); L={(0,0):0,(1,0):1,(1,1):2,(0,1):3}[(xL,zL)]
        entries.append((syn,L,cnt))
    return entries,n
def classes(p,entries):
    from collections import defaultdict
    acc=defaultdict(lambda: np.zeros(4))
    lp=np.log(np.maximum(p,1e-300))
    for syn,L,cnt in entries:
        acc[syn][L]+=np.exp(np.dot(cnt,lp)) if all(p[i]>0 or cnt[i]==0 for i in range(4)) else 0.0
    out=[]
    for syn,v in acc.items():
        w=v.sum()
        if w<=0: continue
        N=np.array([v[0]+v[1]-v[2]-v[3], v[0]-v[1]+v[2]-v[3], v[0]-v[1]-v[2]+v[3]])
        out.append((1,w,N))
    return out
if __name__=="__main__":
    for c in ('513','713'):
        ent,n=build(c); p=np.array([0.7,0.1,0.1,0.1]); cl=classes(p,ent)
        print(c,"n =",n,"syndromes:",len(cl),"total weight",sum(w for _,w,_ in cl))
