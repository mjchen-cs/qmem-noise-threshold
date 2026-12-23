# Single-pass, depth-first, Arb (python-flint) verification of inequality 2 for the m=3 bit-flip repetition code:
#   relaxed_code(r, lambda, axis) <= 1   for all physical Pauli channels in the threshold ball, r in [0.8,1], axes x,y,z.
# Variables (alpha, beta, s): s = pI+pZ, alpha = pI-pZ, beta = pX-pY; by symmetry alpha, beta >= 0, s >= 1/2.
# Cascade per 3-D box: outside domain -> corner-lemma region -> class 0 in Omega' (Lemma A) -> r-free theta filter;
# then 4-D boxes (r split): all classes satisfy (C) -> theta filter on the r-subinterval -> code-level trial bound.
import sys, time, multiprocessing as mp
from audit import Audit
from flint import arb
LIM=arb(64)/100; KAP=arb(12)/5
PAD=1e-14
def dn(x): return float(x)-PAD*(1+abs(float(x)))     # safe lower float of an arb endpoint
def up(x): return float(x)+PAD*(1+abs(float(x)))     # safe upper float
def iv(lo,hi): return arb((lo+hi)/2,(hi-lo)/2+PAD*(1+abs(lo)+abs(hi)))
def classes(A,B,S):
    F=1-S; w0=1-3*S*F; N0=(A**3+B**3, A**3-B**3, (2*S-1)*(1-S*F))
    w1=S*F; N1=(A*B*(A+B), A*B*(A-B), S*F*(2*S-1))
    return (w0,N0),(w1,N1)
def lq(w,N,ax):
    l=N[ax]/w; q=sum((N[b]/w)**2 for b in range(3) if b!=ax); return l,q
def outside(A,B,S):
    return (S-A).upper()<0 or (1-S-B).upper()<0 or (2*S*(1-S)-A*A-B*B).upper()<0
def in_corner(ax,box):
    (a0,a1),(b0,b1),(s0,s1)=box
    if ax==0: return s1<=0.55 and a0+b0>=0.9          # x-corner lemma: u <= 0.05, a+b <= 0.1
    if ax==2: return s0>=0.75                          # z-corner lemma: f <= 0.25
    return False
def class0_in_omega(w0,N0,ax):
    G=KAP*(w0*w0-N0[ax]**2)-sum(N0[b]**2 for b in range(3) if b!=ax)
    H=LIM*LIM*w0*w0-N0[ax]**2
    v=max(G.lower(),H.lower()); return v if v>=0 else None
def dfun(ep,dl): return ep*dl/(ep+dl-ep*dl)
def theta_ok(cls,ax,ep_lo,ep_hi,r_lo):
    # e_c <= th_c d_c, th_c = 2 eps'/(1+r l)(q/delta)(2-delta+q); need th1<=... via Lemma A and the class-0 excess
    # compensated:  3 w1 max(0,1-th1) d1 >= w0 max(0,th0-1) d0  for every eps' in [ep_lo,ep_hi].
    (w0,N0),(w1,N1)=cls
    l0,q0=lq(w0,N0,ax); l1,q1=lq(w1,N1,ax)
    d0=1-l0*l0; d1=1-l1*l1
    if d0.lower()<=0 or d1.lower()<=0: return None
    def T(l,q,dl):   # th = eps' * T, with r >= r_lo and l of either sign: 1+r l >= 1+min(r_lo*l_lo, l_lo)
        den=dn(1+min(dn((r_lo*l).lower()),dn(l.lower())))
        if den<=1e-9: return None
        return arb(2)/arb(den)*(q/dl)*(2-dl+q)
    T0=T(l0,q0,d0); T1=T(l1,q1,d1)
    if T0 is None or T1 is None: return None
    T0u=up(T0.upper())
    if T0u*ep_hi<=1: return 1-T0u*ep_hi                      # class-0 excess bound <= its own deficit; classes 1-3 by Lemma A
    e_star=max(ep_lo,dn(1.0/T0u)) if T0u>0 else ep_hi
    # check at both ends of [e_star, ep_hi] (d0/d1 is monotone in eps'; th's are increasing in eps')
    epH=arb(ep_hi); th0=epH*T0; th1=epH*T1
    one_m_th1=1-th1; c1=max(0.0,dn(one_m_th1.lower()))
    rho=max(up((dfun(arb(e),d0)/dfun(arb(e),d1)).upper()) for e in (e_star,ep_hi))
    lhs=3*w1*arb(c1)-w0*arb(rho)*arb(max(0.0,up((th0-1).upper())))
    return lhs.lower() if lhs.lower()>0 else None
def block_upper(R,l,q):
    rl=R*l; p0=(1+rl)/2; p1=(1-rl)/2
    if p0.lower()<=0 or p1.lower()<=0: return None,None
    t0=(R+l)/(1+rl); t1=(l-R)/(1-rl); z0=1+t0*t0; z1=1+t1*t1
    K=(1-R*R)*(1+l*l+2*q)/(1-R*R*l*l)
    Cq=z0*z1-K*K
    x=z0; xs=K*(p1/p0).sqrt()
    X=arb.union(z0,xs) if False else None
    # always-feasible trial with interval max: x = max(z0, K sqrt(p1/p0)), y = max(z1, K^2/x)
    def amax(a,b): 
        lo=max(dn(a.lower()),dn(b.lower())); hi=max(up(a.upper()),up(b.upper())); return iv(lo,hi)
    xx=amax(z0,xs); yy=amax(z1,K*K/xx)
    return p0*xx+p1*yy, Cq
def check4(ax,cls,r0,r1,control=False):
    R=iv(r0,r1); ep_lo=max(0.0,dn(1-r1*r1)); ep_hi=up(1-r0*r0)
    (w0,N0),(w1,N1)=cls; allC=True; Cmin=float('inf'); tot=arb(0)
    for w,N,m in ((w0,N0,1),(w1,N1,3)):
        l,q=lq(w,N,ax)
        if (1-abs(l)).lower()<=0: return (None,None)
        val,Cq=block_upper(R,l,q)
        if val is None: return (None,None)
        allC&=Cq.lower()>=0; Cmin=min(Cmin,float(Cq.lower())); tot+=m*w*val
    target=1.9 if control else 2.0
    if not control:
        if allC: return ('condition_C_all_classes',Cmin)        # relaxed = 1 - sum w d / 2 <= 1 exactly
        th=theta_ok(cls,ax,ep_lo,ep_hi,r0)
        if th is not None: return ('theta_compensation',th)
    v=target-tot.upper()
    return ('relaxed_sum<=2',v) if v>=0 else (None,None)
SC=(1.0,0.5,0.5,0.2)
def run_box(args):
    ax,box,max3,max4,d0,control=args; stack=[(box,d0)]; aud=Audit()
    while stack:
        b,dep=stack.pop(); aud.nvisit+=1; A,B,S=[iv(*x) for x in b]
        if outside(A,B,S): aud.leaf('discard_outside_domain',dep); continue
        if in_corner(ax,b): aud.leaf('corner_lemma',dep); continue
        cls=classes(A,B,S)
        m=class0_in_omega(*cls[0],ax)
        if m is not None: aud.leaf('class0_in_Omega',dep,m); continue
        if not control:
            m=theta_ok(cls,ax,0.0,up(0.36),0.8)
            if m is not None: aud.leaf('theta_compensation_3D',dep,m); continue
        w=[(x[1]-x[0])/c for x,c in zip(b,SC[:3])]
        if dep-d0<max3 and max(w)>1/64:
            j=w.index(max(w)); a,c=b[j]; mid=(a+c)/2
            for h in ((a,mid),(mid,c)): nb=list(b); nb[j]=h; stack.append((nb,dep+1))
            continue
        st4=[(b,(0.8,1.0),0)]; dep3=dep
        while st4:
            bb,(r0,r1),d4=st4.pop(); aud.nvisit+=1; A,B,S=[iv(*x) for x in bb]; D=dep3+d4
            if outside(A,B,S): aud.leaf('discard_outside_domain',D); continue
            if in_corner(ax,bb): aud.leaf('corner_lemma',D); continue
            cls=classes(A,B,S)
            rule,m=check4(ax,cls,r0,r1,control)
            if rule is not None: aud.leaf(rule,D,m); continue
            if d4>=max4: aud.fail(D,(bb,(r0,r1))); continue
            w=[(x[1]-x[0])/c for x,c in zip(bb,SC[:3])]+[(r1-r0)/SC[3]]; j=w.index(max(w))
            if j<3:
                a,c=bb[j]; mid=(a+c)/2
                for h in ((a,mid),(mid,c)): nb=list(bb); nb[j]=h; st4.append((nb,(r0,r1),d4+1))
            else:
                mid=(r0+r1)/2; st4.append((bb,(r0,mid),d4+1)); st4.append((bb,(mid,r1),d4+1))
    return aud.state()
def split(box,k):
    boxes=[box]
    for _ in range(k):
        nb=[]
        for b in boxes:
            w=[(x[1]-x[0])/c for x,c in zip(b,SC[:3])]; j=w.index(max(w)); a,c=b[j]; m=(a+c)/2
            for h in ((a,m),(m,c)): q=list(b); q[j]=h; nb.append(q)
        boxes=nb
    return boxes
if __name__=="__main__":
    ax=int(sys.argv[1]); procs=int(sys.argv[2]) if len(sys.argv)>2 else 2; control='--control' in sys.argv
    tops=split([(0.0,1.0),(0.0,0.5),(0.5,1.0)],8); t0=time.time(); aud=Audit()
    with mp.Pool(procs) as P:
        for i,st in enumerate(P.imap_unordered(run_box,[(ax,b,30,12 if control else 40,8,control) for b in tops])):
            aud.merge(Audit.from_state(st))
            if i%32==31: print(f'  {i+1}/256 top boxes, visited {aud.nvisit}, uncertified {aud.nunc} [{time.time()-t0:.0f}s]',flush=True)
    name=f"ineq2_main_axis_{'xyz'[ax]}"+("_negative_control" if control else "")
    aud.report(name,("NEGATIVE CONTROL (false target: relaxed sum <= 1.9, shortcuts off): " if control else "")+
        "Inequality 2: relaxed_code <= 1 for r in [0.8,1], axis "+'xyz'[ax]+", outside the corner regions",
        "(alpha,beta,s,r) in [0,1] x [0,1/2] x [1/2,1] x [0.8,1] (symmetry-reduced); outside the threshold ball discarded; "
        "corner regions closed by ineq2_xcorner_lemma (axis x) and ineq2_zcorner_lemma (axis z)",t0,expect_fail=control)
