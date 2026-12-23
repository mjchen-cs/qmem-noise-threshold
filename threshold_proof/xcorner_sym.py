# x-corner coordinates: u = s-1/2, a = s-alpha (=2pZ), b = 1-s-beta (=2pY), then t = a+b = sigma^2,
# a = sigma^2 tau, b = sigma^2 (1-tau), u = sigma mu.  delta_c w_c^2 and q_c w_c^2 are divisible by sigma^2.
import sympy as sp, pickle
sig,mu,tau=sp.symbols('sigma mu tau',nonnegative=True)
u=sig*mu; a=sig**2*tau; b=sig**2*(1-tau)
s=sp.Rational(1,2)+u; al=s-a; be=1-s-b; f=1-s
w0=1-3*s*f; N0=[al**3+be**3, al**3-be**3, (2*s-1)*(1-s*f)]
w1=s*f;     N1=[al*be*(al+be), al*be*(al-be), s*f*(2*s-1)]
out={}
for name,w,N in (('0',w0,N0),('1',w1,N1)):
    dw=sp.expand(w**2-N[0]**2); qw=sp.expand(N[1]**2+N[2]**2)
    dh=sp.cancel(dw/sig**2); qh=sp.cancel(qw/sig**2)
    assert sp.Poly(dh,sig,mu,tau).is_polynomial if hasattr(sp.Poly(dh,sig,mu,tau),'is_polynomial') else True
    print(name,"delta*w^2/sigma^2 at sigma=0:",sp.factor(dh.subs(sig,0)),"| q*w^2/sigma^2 at sigma=0:",sp.factor(qh.subs(sig,0)))
    out[name]=(sp.expand(w),sp.expand(N[0]),sp.expand(dh),sp.expand(qh))
ball=sp.expand(((1+2*u)*a+(1-2*u)*b-4*u**2-a**2-b**2)/sig**2)
print("ball/sigma^2 =",sp.factor(ball))
out['ball']=ball
pickle.dump(out,open('xcorner_sym.pkl','wb'))
