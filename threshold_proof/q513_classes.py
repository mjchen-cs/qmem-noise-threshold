# Syndrome classes of the [[5,1,3]] code (stabilizers XZZXI and cyclic shifts) under i.i.d. Pauli noise, exact in SymPy:
# for each syndrome the weight w and the logical Pauli vector N = w lambda (relative to a fixed representative).
import sympy as sp, itertools, pickle, os
from stab_classes import CODES, pauli_to_bits, sym
HERE=os.path.dirname(os.path.abspath(__file__))
gens,XL,ZL=CODES['513']
pI,pX,pY,pZ=sp.symbols('p_I p_X p_Y p_Z',nonnegative=True); pr={'I':pI,'X':pX,'Y':pY,'Z':pZ}
G=[pauli_to_bits(g) for g in gens]; Xl=pauli_to_bits(XL); Zl=pauli_to_bits(ZL); acc={}; reps={}
for E in itertools.product('IXYZ',repeat=5):
    b=pauli_to_bits(''.join(E)); syn=tuple(sym(b,g) for g in G)
    if syn not in reps: reps[syn]=b
    r=reps[syn]; Nb=((b[0]+r[0])%2,(b[1]+r[1])%2)
    L={(0,0):'I',(1,0):'X',(1,1):'Y',(0,1):'Z'}[(sym(Nb,Zl),sym(Nb,Xl))]
    acc.setdefault(syn,{k:0 for k in 'IXYZ'}); acc[syn][L]+=sp.Mul(*[pr[c] for c in E])
cls={syn:(sp.expand(sum(v.values())),[sp.expand(v['I']+v['X']-v['Y']-v['Z']),sp.expand(v['I']-v['X']+v['Y']-v['Z']),sp.expand(v['I']-v['X']-v['Y']+v['Z'])]) for syn,v in acc.items()}
pickle.dump(cls,open(os.path.join(HERE,'q513_classes.pkl'),'wb')); print("q513 classes:",len(cls))
