exec(open('q513_scan.py').read().split("t=time.time()")[0])
corners=np.array([[1,0,0],[0,1,0],[0,0,1],[-1,0,0],[0,-1,0],[0,0,-1]])
for h in (0.05,0.1,0.15,0.25):
    Mmax=0; dmin=np.inf
    for ci,c in enumerate(corners):
        near=np.linalg.norm(V-c,axis=1)<h; ax=ci%3
        if not near.any(): continue
        for mult,f in fs:
            w,*N=f(*P[:,near]); N=np.array(N); l=N[ax]/w; q=(N**2).sum(0)/w**2-l**2; d=1-l*l
            Mmax=max(Mmax,(q/np.maximum(d,1e-300)).max()); dmin=min(dmin,d.min())
    print(f"within {h} of a dephasing corner (matching axis): max q_c/delta_c = {Mmax:.3f}")
