import numpy as np, itertools
from stab_classes import build, classes, CODES, pauli_to_bits, sym
ent,n=build('513'); gens,XL,ZL=CODES['513']
# --- 1a. transversal X->Y->Z->X on the stabilizer group and logicals
cyc={'I':'I','X':'Y','Y':'Z','Z':'X'}
def group(gs):
    G=[pauli_to_bits('IIIII')]; 
    for g in gs:
        b=pauli_to_bits(g); G=G+[((x[0]+b[0])%2,(x[1]+b[1])%2) for x in G]
    return {(tuple(x),tuple(z)) for x,z in G}
S=group(gens)
img=[''.join(cyc[c] for c in g) for g in gens]
print("1a. K^5 maps every stabilizer generator into the stabilizer group:",all((tuple(pauli_to_bits(g)[0]),tuple(pauli_to_bits(g)[1])) in S for g in img))
def logical_of(p):   # which logical class (up to stabilizers) a Pauli string with trivial syndrome represents
    b=pauli_to_bits(p); Xl=pauli_to_bits(XL); Zl=pauli_to_bits(ZL)
    return ('X' if sym(b,Zl) else '')+('Z' if sym(b,Xl) else '')
for L,p in (('X_L',XL),('Z_L',ZL)):
    q=''.join(cyc[c] for c in p); print(f"   K^5 {L} = {q} acts as logical",logical_of(q) or 'I', "(XZ = Y_L)")
# --- 1b. cyclic shift symmetry and class orbits; 2. weights at a corner; per-class logical vectors
rng=np.random.default_rng(0)
def lamvecs(p):
    out=[]
    for _,w,N in classes(p,ent): out.append((w,N/w))
    return out
p=np.array([0.7,0.12,0.1,0.08]); L=lamvecs(p)
ws=sorted(round(w,12) for w,_ in L); print("1b. distinct class weights at a generic channel:",sorted(set(ws)),"multiplicities",[ws.count(x) for x in sorted(set(ws))])
for corner,name in ((np.array([.5,0,0,.5]),'pI=pZ=1/2'),(np.array([.5,.5,0,0]),'pI=pX=1/2'),(np.array([.5,0,.5,0]),'pI=pY=1/2')):
    print("2.",name,": class weights",sorted(set(round(w,12) for w,_ in lamvecs(corner))), " |lambda_c| values",sorted(set(round(float(np.linalg.norm(l)),9) for _,l in lamvecs(corner))))
# --- 3. key question: does every class's logical channel stay in the Bloch ball when the physical one does?
def p_of(v): return np.array([1+v.sum(),1+v[0]-v[1]-v[2],1-v[0]+v[1]-v[2],1-v[0]-v[1]+v[2]])/4
mx=-1; arg=None; cnt=0
for t in range(200000):
    v=rng.normal(size=3); v/=np.linalg.norm(v); v*=rng.uniform()**(1/3) if t%2 else 1.0
    pp=p_of(v)
    if pp.min()<0: continue
    cnt+=1
    for w,l in lamvecs(pp):
        if w<1e-12: continue
        x=l@l
        if x>mx: mx=x; arg=(np.round(pp,4),round(w,6))
    if t==3000: print("   (progress) after 3000 draws max |lambda_c|^2 =",mx,flush=True)
    if t>=20000: break
print(f"3. over {cnt} physical channels in the ball: max over classes of |lambda_c|^2 = {mx:.12f} at p={arg[0]} (class weight {arg[1]})")
