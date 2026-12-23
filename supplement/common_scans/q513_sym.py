import sympy as sp, itertools, pickle, numpy as np
from stab_classes import CODES, pauli_to_bits, sym
gens,XL,ZL=CODES['513']
pI,pX,pY,pZ=sp.symbols('p_I p_X p_Y p_Z',nonnegative=True)
pr={'I':pI,'X':pX,'Y':pY,'Z':pZ}
G=[pauli_to_bits(g) for g in gens]; Xl=pauli_to_bits(XL); Zl=pauli_to_bits(ZL)
acc={}; reps={}
for E in itertools.product('IXYZ',repeat=5):
    b=pauli_to_bits(''.join(E)); syn=tuple(sym(b,g) for g in G)
    if syn not in reps: reps[syn]=(b,''.join(E))
    r=reps[syn][0]; N=((b[0]+r[0])%2,(b[1]+r[1])%2)
    L={(0,0):'I',(1,0):'X',(1,1):'Y',(0,1):'Z'}[(sym(N,Zl),sym(N,Xl))]
    acc.setdefault(syn,{k:0 for k in 'IXYZ'}); acc[syn][L]+=sp.Mul(*[pr[c] for c in E])
cls={}
for syn,v in acc.items():
    w=sp.expand(sum(v.values()))
    N=[sp.expand(v['I']+v['X']-v['Y']-v['Z']),sp.expand(v['I']-v['X']+v['Y']-v['Z']),sp.expand(v['I']-v['X']-v['Y']+v['Z'])]
    cls[syn]=(w,N,reps[syn][1])
# group into orbits by identical (w, N^2 componentwise) polynomials
orb={}
for syn,(w,N,rep) in cls.items():
    key=(w,tuple(sp.expand(x**2) for x in N))
    orb.setdefault(key,[]).append(rep)
print("distinct classes:",len(orb),"sizes",[len(v) for v in orb.values()])
for k,v in orb.items(): print("  representatives",v[:5], " weight degree",sp.Poly(k[0],pI,pX,pY,pZ).total_degree())
# symmetry checks: X<->Z transposition (Hadamard) of the stabilizer group?

def grp(gs):
    Gs=[pauli_to_bits('IIIII')]
    for g in gs:
        b=pauli_to_bits(g); Gs=Gs+[((x[0]+b[0])%2,(x[1]+b[1])%2) for x in Gs]
    return {(tuple(x),tuple(z)) for x,z in Gs}
S=grp(gens)
for name,m in (("X<->Z",{'I':'I','X':'Z','Z':'X','Y':'Y'}),("X<->Y",{'I':'I','X':'Y','Y':'X','Z':'Z'})):
    img=[''.join(m[c] for c in g) for g in gens]
    print(name,"transversal maps stabilizer to itself:",all((tuple(pauli_to_bits(g)[0]),tuple(pauli_to_bits(g)[1])) in S for g in img))
# reversal of qubit order
print("qubit reversal symmetry:",all((tuple(pauli_to_bits(g[::-1])[0]),tuple(pauli_to_bits(g[::-1])[1])) in S for g in gens))
pickle.dump({k:(v[0],v[1]) for k,v in cls.items()},open('q513_classes.pkl','wb'))
