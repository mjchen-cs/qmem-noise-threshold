# Exact check of the symmetries used by the K_code proof: K_code(pI,pX,pY,pZ) = sum_c |N_c|^2 / w_c is invariant under
# the cyclic relabelling (pX,pY,pZ) -> (pY,pZ,pX) (transversal X->Y->Z) and under the Klein double transpositions
# (pI,pX,pY,pZ) -> (pX,pI,pZ,pY), (pY,pZ,pI,pX), (pZ,pY,pX,pI) (logical XXXXX, YYYYY, ZZZZZ).
import sympy as sp, pickle, json, time, os
HERE=os.path.dirname(os.path.abspath(__file__))
t0=time.time()
C=pickle.load(open(os.path.join(HERE,'q513_classes.pkl'),'rb'))
pI,pX,pY,pZ=sp.symbols('p_I p_X p_Y p_Z',nonnegative=True)
num=0; den=1; terms=[]
for syn,(w,N) in C.items(): terms.append((w,sum(x**2 for x in N)))
def Kc(vals):
    return sum(sp.Rational(1)*n.subs(vals)/w.subs(vals) for w,n in terms)
import random
random.seed(1); ok=True; maps={"cyclic":lambda a,b,c,d:(a,c,d,b),"klein_X":lambda a,b,c,d:(b,a,d,c),"klein_Y":lambda a,b,c,d:(c,d,a,b),"klein_Z":lambda a,b,c,d:(d,c,b,a)}
res={}
for name,f in maps.items():
    good=True
    for _ in range(25):
        x=[sp.Rational(random.randint(1,97),100) for _ in range(4)]; s=sum(x); x=[xi/s for xi in x]
        v1=Kc(dict(zip((pI,pX,pY,pZ),x))); v2=Kc(dict(zip((pI,pX,pY,pZ),f(*x))))
        good&=(v1==v2)
    res[name]=good; print(name,"exact invariance on 25 random rational channels:",good)
# the symmetric functions are rational; exact equality at 25 generic rational points of a nonzero rational function difference
# of bounded degree is supporting evidence; we also check the polynomial identity for the class multiset directly:
def multiset(vals_map):
    return sorted([sp.srepr(sp.expand(w.subs(vals_map,simultaneous=True)))+'|'+sp.srepr(sp.expand(n.subs(vals_map,simultaneous=True))) for w,n in terms])
base=sorted([sp.srepr(sp.expand(w))+'|'+sp.srepr(sp.expand(n)) for w,n in terms])
for name,f in maps.items():
    img=f(pI,pX,pY,pZ); mp=dict(zip((pI,pX,pY,pZ),img))
    same=multiset(mp)==base; res[name+"_classwise"]=same
    print(name,"maps the multiset of (w_c, |N_c|^2) onto itself (polynomial identity):",same)
json.dump(dict(module="q513_symmetry_check",checks=res,status="PASSED" if all(res.values()) else "FAILED",runtime_s=round(time.time()-t0,1)),open(os.path.join(HERE,'audit','q513_symmetry_check.json'),'w'),indent=1)
