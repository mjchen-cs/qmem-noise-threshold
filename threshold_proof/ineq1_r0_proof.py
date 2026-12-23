# Inequality 1 at r = 0 (analytic; this script checks every algebraic step with SymPy).
# F(0) = 1 - S, S = sum_c w_c |lambda_c|^2 (class 0 once, classes 1-3 with weight sigma each), sigma = s f.
# Steps: (i) dS/dp >= 0 for 0 < sigma < 1/4 and p = alpha^2 beta^2 <= rho2^2/4, so S <= B(rho2,sigma) := S|_{p=rho2^2/4};
# (ii) dB/drho2 >= 0 and rho2 = alpha^2+beta^2 <= 2 sigma on the ball, so S <= B(2 sigma, sigma) = 1;
# (iii) sigma = 1/4: S does not depend on p and S = 8 rho2^3 <= 8 (1/2)^3 = 1; sigma = 0: alpha = beta = 0, class 0 only, S = 1.
import sympy as sp, time, json, os
from audit import HERE
t0=time.time()
p,R2,sg=sp.symbols('p rho2 sigma',nonnegative=True)
g2=1-4*sg
S0=(2*(R2**3-3*p*R2)+g2*(1-sg)**2)/(1-3*sg)
S1=3*(2*p*R2+sg**2*g2)/sg
S=sp.expand(S0+S1)
checks={}
dSdp=sp.factor(sp.diff(S,p)); checks['dS/dp = 6 rho2 (4 sigma - 1)/(sigma (3 sigma - 1))']=sp.simplify(dSdp-6*R2*(4*sg-1)/(sg*(3*sg-1)))==0
B=sp.factor(S.subs(p,R2**2/4))
dB=sp.factor(sp.diff(B,R2)); checks['dB/drho2 = 3 rho2^2 (8 sigma - 3)/(2 sigma (3 sigma - 1))']=sp.simplify(dB-3*R2**2*(8*sg-3)/(2*sg*(3*sg-1)))==0
checks['B(2 sigma, sigma) = 1']=sp.simplify(B.subs(R2,2*sg)-1)==0
# signs on 0 < sigma < 1/4: (4 sigma - 1) < 0, (3 sigma - 1) < 0, (8 sigma - 3) < 0
checks['sign factors negative on (0,1/4)']=all(sp.solveset(e<0,sg,sp.Interval.open(0,sp.Rational(1,4)))==sp.Interval.open(0,sp.Rational(1,4)) for e in (4*sg-1,3*sg-1,8*sg-3))
S14=sp.simplify(sp.limit(S,sg,sp.Rational(1,4))); checks['sigma = 1/4: S = 8 rho2^3']=sp.simplify(S14-8*R2**3)==0
ok=all(checks.values())
for k,v in checks.items(): print(('OK   ' if v else 'FAIL ')+k)
out=dict(module="ineq1_r0_proof",claim="F(0) = 1 - sum_c w_c |lambda_c|^2 >= 0 on the threshold ball (Proposition r=0)",
         domain="(alpha,beta,s) in the threshold ball", precision="exact symbolic (SymPy %s)"%sp.__version__,
         checks=checks,runtime_s=round(time.time()-t0,1),status="PASSED" if ok else "FAILED")
os.makedirs(os.path.join(HERE,'audit'),exist_ok=True); json.dump(out,open(os.path.join(HERE,'audit','ineq1_r0_proof.json'),'w'),indent=1,default=str)
print(f"[ineq1_r0_proof] {out['status']}")
