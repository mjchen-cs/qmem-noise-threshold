import sys,json,numpy as np
sys.path.insert(0,'../../supplement/common_scans')
from scan_repcodes import code_B
rs=np.linspace(0.8,0.99995,1200); U,K=code_B(np.array([2/3,1/6,1/6,0.0]),3,0,rs)
json.dump(dict(rs=rs.tolist(),U=U.tolist(),K=K.tolist()),open('numbers/newton_fine.json','w'))
i=np.argmin(abs(rs-63/65)); print(U[i],K[i], [ (round(r,4),round(float(u),5)) for r,u in zip(rs[::60],U[::60])])
