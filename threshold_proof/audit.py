# Audit bookkeeping shared by all verification modules.
#  * Every box produced by bisection of the root box ends as exactly one leaf: certified (by a named rule),
#    discarded (outside the domain or outside the region of the lemma), or uncertified (depth limit reached).
#  * Coverage is checked exactly: a leaf at bisection depth k has relative volume 2^-k; the integer sum of
#    2^(DMAX-k) over all leaves must equal 2^DMAX.  PASSED requires full coverage and zero uncertified leaves.
#  * min_margin[rule] is the smallest certified lower bound of the deciding quantity among leaves closed by that rule.
import json, os, time, flint
DMAX=400
HERE=os.path.dirname(os.path.abspath(__file__))
class Audit:
    def __init__(self):
        self.counts={}; self.minm={}; self.cov=0; self.maxdep=0; self.unc=[]; self.nunc=0; self.nvisit=0
    def leaf(self,rule,depth,margin=None):
        self.counts[rule]=self.counts.get(rule,0)+1; self.cov+=1<<(DMAX-depth); self.maxdep=max(self.maxdep,depth)
        if margin is not None:
            m=float(margin); self.minm[rule]=min(self.minm.get(rule,float('inf')),m)
    def fail(self,depth,box):
        self.nunc+=1
        if len(self.unc)<10: self.unc.append(box)
        self.cov+=1<<(DMAX-depth); self.maxdep=max(self.maxdep,depth)
    def merge(self,o):
        for k,v in o.counts.items(): self.counts[k]=self.counts.get(k,0)+v
        for k,v in o.minm.items(): self.minm[k]=min(self.minm.get(k,float('inf')),v)
        self.cov+=o.cov; self.maxdep=max(self.maxdep,o.maxdep); self.unc=(self.unc+o.unc)[:10]; self.nunc+=o.nunc; self.nvisit+=o.nvisit
        return self
    def state(self): return (self.counts,self.minm,self.cov,self.maxdep,self.unc,self.nunc,self.nvisit)
    @staticmethod
    def from_state(s):
        a=Audit(); a.counts,a.minm,a.cov,a.maxdep,a.unc,a.nunc,a.nvisit=s; return a
    def report(self,name,claim,domain,t0,precision=None,expect_fail=False,extra=None):
        full=(self.cov==1<<DMAX); nunc=self.nunc
        discarded={k:v for k,v in self.counts.items() if k.startswith('discard')}
        cert={k:v for k,v in self.counts.items() if not k.startswith('discard')}
        if expect_fail: status="CONTROL OK (uncertified leaves found, as expected)" if nunc>0 else "CONTROL FAILED (false target was certified)"
        else: status="PASSED" if (full and nunc==0) else "FAILED"
        out=dict(module=name,claim=claim,domain=domain,
                 precision=precision or f"Arb ball arithmetic, {flint.ctx.prec}-bit midpoints, outward rounding",
                 boxes_visited=self.nvisit,leaves_certified=cert,leaves_discarded=discarded,leaves_uncertified=nunc,
                 max_depth=self.maxdep,coverage_exact=full,
                 min_margin={k:(v if v!=float('inf') else None) for k,v in self.minm.items()},
                 runtime_s=round(time.time()-t0,1),status=status)
        if extra: out.update(extra)
        if nunc and not expect_fail: out['first_uncertified']=str(self.unc[0])
        os.makedirs(os.path.join(HERE,'audit'),exist_ok=True)
        json.dump(out,open(os.path.join(HERE,'audit',name+'.json'),'w'),indent=1)
        print(f"[{name}] {status}: certified {sum(cert.values())}, discarded {sum(discarded.values())}, "
              f"uncertified {nunc}, coverage {'exact' if full else 'INCOMPLETE'}, min margins {out['min_margin']} [{out['runtime_s']}s]",flush=True)
        return status
def dfs(check,root,scale,maxdepth,aud):
    """Depth-first bisection along the widest (scaled) coordinate.
    check(box) -> ('discard_<why>',None) | (rule, margin) when certified | (None,None) to split."""
    stack=[(root,0)]
    while stack:
        box,dep=stack.pop(); aud.nvisit+=1; rule,m=check(box)
        if rule is not None:
            aud.leaf(rule,dep,m); continue
        if dep>=maxdepth: aud.fail(dep,box); continue
        w=[(b-a)/c for (a,b),c in zip(box,scale)]; j=w.index(max(w)); a,b=box[j]; mid=(a+b)/2
        for half in ((a,mid),(mid,b)):
            nb=list(box); nb[j]=half; stack.append((nb,dep+1))
    return aud
