# Symbolic data for the [[5,1,3]] Petz proof. 4 distinct syndrome classes (multiplicities 1,5,5,5), probe axis z.
import sympy as sp, pickle, os
HERE=os.path.dirname(os.path.abspath(__file__))
pI,pX,pY,pZ=sp.symbols('p_I p_X p_Y p_Z',nonnegative=True)
C=pickle.load(open(os.path.join(HERE,'q513_classes.pkl'),'rb'))
seen={}
for syn,(w,N) in C.items():
    key=(sp.expand(w),tuple(sp.expand(x**2) for x in N)); seen.setdefault(key,[syn,0]); seen[key][1]+=1
CL=[(mult,sp.expand(C[syn][0]),[sp.expand(x) for x in C[syn][1]]) for key,(syn,mult) in seen.items()]
print("classes:",[(m,sp.Poly(w,pI,pX,pY,pZ).total_degree()) for m,w,N in CL])
# lambda coordinates
lx,ly,lz=sp.symbols('lx ly lz',real=True)
plam={pI:(1+lx+ly+lz)/4,pX:(1+lx-ly-lz)/4,pY:(1-lx+ly-lz)/4,pZ:(1-lx-ly+lz)/4}
LAM=[(m,sp.expand(w.subs(plam)),[sp.expand(x.subs(plam)) for x in N]) for m,w,N in CL]
# corner coordinates: corner along axis i: the two small probabilities, sigma^2 = their sum, v = difference of the two large ones
sig,tau,mu=sp.symbols('sigma tau mu',real=True)
def corner(i):
    big={'x':(pI,pX),'y':(pI,pY),'z':(pI,pZ)}[i]; small=[p for p in (pX,pY,pZ,pI) if p not in big]
    a,b=small; A,B=big
    sub={a:sig**2*tau,b:sig**2*(1-tau),A:(1-sig**2+sig*mu)/2,B:(1-sig**2-sig*mu)/2}
    return [(m,sp.expand(w.subs(sub)),[sp.expand(x.subs(sub)) for x in N]) for m,w,N in CL],sub
out={'LAM':LAM}
for i in 'xyz':
    cls,sub=corner(i); data=[]
    for m,w,N in cls:
        dz=sp.expand(w**2-N[2]**2); qz=sp.expand(N[0]**2+N[1]**2); e=sp.expand(w**2-N[0]**2-N[1]**2-N[2]**2)
        def divs(expr,k):
            P=sp.Poly(expr,sig); return all(mon[0]>=k for mon in P.monoms()) or expr==0
        info=dict(w0=sp.simplify(w.subs(sig,0)), e_div2=divs(e,2), Nz_div1=divs(N[2],1), dz_div2=divs(dz,2), qz_div2=divs(qz,2))
        data.append((m,w,N,info))
        print(f"corner {i}: class mult {m}: w(0)={info['w0']}, w^2-|N|^2 div sigma^2: {info['e_div2']}, N_z div sigma: {info['Nz_div1']}, w^2-N_z^2 div sigma^2: {info['dz_div2']}, N_x^2+N_y^2 div sigma^2: {info['qz_div2']}")
    out[i]=data
    ball=sp.expand(sum(x**2 for x in [sp.expand(sub[pI]+sub[pX]-sub[pY]-sub[pZ]),sp.expand(sub[pI]-sub[pX]+sub[pY]-sub[pZ]),sp.expand(sub[pI]-sub[pX]-sub[pY]+sub[pZ])]))
    print(f"   ball: (1-|lambda|^2)/sigma^2 =",sp.factor(sp.cancel((1-ball)/sig**2)))
pickle.dump(out,open(os.path.join(HERE,'sym513.pkl'),'wb'))
