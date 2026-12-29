import numpy as np, json
from scipy.optimize import minimize
H=np.array([[1,1,1,1],[1,1,-1,-1],[1,-1,1,-1],[1,-1,-1,1]])
P=lambda l: H@np.r_[1,l]/4
ext=lambda l:(lambda p: 0.5+4*np.sqrt(max(np.prod(np.maximum(p,0)),0))-(p**2).sum())(P(l))   # >=0: symmetric extension (Chen-Ji-Kribs-Lutkenhaus-Zeng 2014)
# 1) independent check by SDP: is the Choi state of the Pauli channel 2-extendible on the output side?
import importlib.util
have=importlib.util.find_spec('cvxpy') is not None; print('cvxpy',have)
if have:
    import cvxpy as cp
    s=[np.eye(2),np.array([[0,1],[1,0]]),np.array([[0,-1j],[1j,0]]),np.diag([1,-1])]; b=np.array([1,0,0,1])/2**.5
    def slack(l):
        p=P(l); rho=sum(p[a]*np.outer(np.kron(np.eye(2),s[a])@b,(np.kron(np.eye(2),s[a])@b).conj()) for a in range(4))
        X=cp.Variable((8,8),hermitian=True); t=cp.Variable()
        def pt(X,k):  # trace out B' (k=2) or B (k=1) of A B B'
            R=[[0]*4 for _ in range(4)]
            for a in range(2):
                for c in range(2):
                    for i in range(2):
                        for j in range(2):
                            R[2*a+i][2*c+j]=sum(X[(4*a+2*i+e) if k==2 else (4*a+2*e+i),(4*c+2*j+e) if k==2 else (4*c+2*e+j)] for e in range(2))
            return cp.bmat(R)
        pr=cp.Problem(cp.Maximize(t),[X-t*np.eye(8)>>0,pt(X,2)==rho,pt(X,1)==rho]); pr.solve(solver=cp.SCS,eps=1e-7,max_iters=20000); return t.value
    for e in (.60,.63,.65,.6666,.68,.70): print('depol eta',e,'formula margin %.4f'%ext([e]*3),'SDP slack %.5f'%slack([e]*3))
    rng=np.random.default_rng(0); bad=0;n=0
    while n<25:
        q=rng.dirichlet([.8]*4); l=(H@q)[1:]; m=ext(l)
        if abs(m)<.01: continue
        n+=1; v=slack(l); bad+= (v>-1e-5)!=(m>0)
    print('random Pauli channels: disagreements formula vs SDP',bad,'of',n)
# 2) window: zero capacity AND Bell sampling exponential
print('eta window Bell sampling: (%.4f, %.4f]; Bell base at 2/3: %.4f ; upper bound kappa at 2/3 %.4f'%(2**(-2/3),2/3,2*(2/3)**1.5,(1+4/3)/2))
best=[]
rng=np.random.default_rng(1)
for _ in range(60):
    q=rng.dirichlet([1]*4); x0=(H@q)[1:]
    r=minimize(lambda l:-np.sqrt(abs(np.prod(l))+1e-15),x0,constraints=[dict(type='ineq',fun=ext),dict(type='ineq',fun=lambda l:P(l))],method='SLSQP',options=dict(maxiter=500))
    if r.success and ext(r.x)>-1e-7 and P(r.x).min()>-1e-9: best.append((-r.fun,tuple(np.round(r.x,4))))
print('best standard-frame Bell factor mu over antidegradable Pauli channels',sorted(best)[-3:])
# best frame: mu=((|a|+|b|+|c|)/3)^1.5
