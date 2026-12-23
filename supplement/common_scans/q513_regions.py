exec(open('q513_scan.py').read().split("t=time.time()")[0])
corners=np.array([[1,0,0],[0,1,0],[0,0,1],[-1,0,0],[0,-1,0],[0,0,-1]])
dist=np.min(np.linalg.norm(V[:,None,:]-corners[None],axis=2),axis=1)
for h in (0.15,0.25,0.35):
    near=dist<h; far=~near
    wc=np.inf; Ffar=np.inf
    for r in rs:
        for ax in range(3):
            for mult,f in fs:
                w,*N=f(*P[:,near]); N=np.array(N); l=N[ax]/w; q=(N**2).sum(0)/w**2-l**2; D=1-r*r*l*l
                wc=min(wc,((1-l*l)*(np.sqrt(D)+1)-q*np.sqrt(D)).min())
            Ffar=min(Ffar,F_of(P[:,far],r,ax).min())
    print(f"corner radius {h}: near {near.sum()} channels, min class-wise (delta(sqrtD+1)-q sqrtD) = {wc:.4f}; far {far.sum()} channels, min F = {Ffar:.4f}",flush=True)
