# Single-pass depth-first Arb verification of inequality 1 on the region outside the two corner lemmas:
#   F(r) = sum_c w_c (delta_c/D_c - q_c/sqrt(D_c)) >= 0 for r in [0,0.8]   (<=>  Petz_code <= 1),
# for the m=3 bit-flip code, axes x,y,z, (alpha,beta,s) with alpha,beta >= 0, s in [1/2,1], threshold ball.
# Cascade: outside domain -> corner region (lemmas) -> class 0 inside the ball (every class then contributes >= 0
# for all r, analytic) -> 4-D boxes with r split: lower bound of F >= 0.
import sys, time, multiprocessing as mp
from audit import Audit
from flint import arb
PAD=1e-14
def iv(lo,hi): return arb((lo+hi)/2,(hi-lo)/2+PAD*(1+abs(lo)+abs(hi)))
def classes(A,B,S):
    F=1-S; w0=1-3*S*F; N0=(A**3+B**3, A**3-B**3, (2*S-1)*(1-S*F))
    w1=S*F; N1=(A*B*(A+B), A*B*(A-B), S*F*(2*S-1))
    return (w0,N0),(w1,N1)
def outside(A,B,S): return (S-A).upper()<0 or (1-S-B).upper()<0 or (2*S*(1-S)-A*A-B*B).upper()<0
def in_corner(ax,box):
    (a0,a1),(b0,b1),(s0,s1)=box
    # both corner lemmas hold for every axis (matching axis: ineq1_corners.py; others: ineq1_corners_cross.py)
    h=0.1                                   # x-corner lemmas proved with h=0.1 for all three axes
    return (s1<=0.5+h and a0+b0>=1-2*h) or s0>=0.75
CONTROL=False      # negative control: false target F >= 0.05, no ball shortcut, shallow depth
def class0_in_ball(cls): w0,N0=cls[0]; v=(w0*w0-sum(n*n for n in N0)).lower(); return v if v>=0 else None
def Flow(ax,cls,R):
    tot=arb(0)
    for (w,N),m in zip(cls,(1,3)):
        l=N[ax]/w; q=sum((N[b]/w)**2 for b in range(3) if b!=ax); D=1-R*R*l*l
        if D.lower()<=0: return None
        tot+=m*w*((1-l*l)/D-q/D.sqrt())
    return tot
SC=(1.0,0.5,0.5,0.8)
def run_box(args):
    ax,box,max3,max4,d0,control=args; stack=[(box,d0)]; aud=Audit(); target=0.05 if control else 0.0
    while stack:
        b,dep=stack.pop(); aud.nvisit+=1; A,B,S=[iv(*x) for x in b]
        if outside(A,B,S): aud.leaf('discard_outside_domain',dep); continue
        if in_corner(ax,b): aud.leaf('corner_lemma',dep); continue
        cls=classes(A,B,S)
        m=None if control else class0_in_ball(cls)
        if m is not None: aud.leaf('class0_in_ball',dep,m); continue
        w=[(x[1]-x[0])/c for x,c in zip(b,SC[:3])]
        if dep-d0<max3 and max(w)>1/64:
            j=w.index(max(w)); a,c=b[j]; mid=(a+c)/2
            for h in ((a,mid),(mid,c)): nb=list(b); nb[j]=h; stack.append((nb,dep+1))
            continue
        st4=[(b,(0.0,0.8),0)]; dep3=dep
        while st4:
            bb,(r0,r1),d4=st4.pop(); aud.nvisit+=1; A,B,S=[iv(*x) for x in bb]; D=dep3+d4
            if outside(A,B,S): aud.leaf('discard_outside_domain',D); continue
            if in_corner(ax,bb): aud.leaf('corner_lemma',D); continue
            cls=classes(A,B,S)
            m=None if control else class0_in_ball(cls)
            if m is not None: aud.leaf('class0_in_ball',D,m); continue
            Fv=Flow(ax,cls,iv(r0,r1))
            if Fv is not None and Fv.lower()>=target: aud.leaf('F_lower>=0',D,Fv.lower()-target); continue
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
        for i,st in enumerate(P.imap_unordered(run_box,[(ax,b,30,14 if control else 44,8,control) for b in tops])):
            aud.merge(Audit.from_state(st))
            if i%32==31: print(f'  {i+1}/256 top boxes, visited {aud.nvisit}, uncertified {aud.nunc} [{time.time()-t0:.0f}s]',flush=True)
    name=f"ineq1_main_axis_{'xyz'[ax]}"+("_negative_control" if control else "")
    aud.report(name,("NEGATIVE CONTROL (false target F >= 0.05): " if control else "")+
        "Inequality 1: Petz_code <= 1, i.e. F(r) >= 0 for r in [0,0.8], axis "+'xyz'[ax]+", outside the corner regions",
        "(alpha,beta,s,r) in [0,1] x [0,1/2] x [1/2,1] x [0,0.8] (symmetry-reduced); outside the threshold ball discarded; "
        "corner regions (s <= 0.6 and alpha+beta >= 0.8; s >= 0.75) closed by ineq1_corner_lemmas",t0,expect_fail=control)
