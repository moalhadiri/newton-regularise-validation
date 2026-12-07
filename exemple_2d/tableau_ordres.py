# Tableau 1 (ordres observés) et rapports de la Proposition 1.
import numpy as np
from p1newton import *
import t5_newton as T5
zero_haut=lambda P: np.where(P[:,1]>=0.5,0.0,-1.2*(0.5-P[:,1]))
loin_de_0=lambda P: -0.6-0.4*P[:,1]+0.2*np.sin(3*P[:,0])
lisse=lambda P: -0.6+0.5*np.sin(2*P[:,0])*np.cos(1.5*P[:,1])+0.3*P[:,1]
cases=[("r=1",lambda: LoisLisses,"reguliere",lisse)]
for r in (0.6,0.3):
    def mk(r=r):
        L=LoisHolder(r); L.gamma_th=L.c*(1+r)+0.154*3.0**(1-r); return L
    cases+= [("r=%.1f"%r,mk,"nulle sur une zone",zero_haut),("r=%.1f"%r,mk,"loin de 0",loin_de_0)]
eps=0.5
for lab,mk,name,f in cases:
    res=[]
    for N in (8,16,24):
        L=mk()
        _,CJ=T5.run(L,N,eps,1e-5,f,0.8,maxit=60,verbose=False)   # C_J (depend de Lambda_1 mesure)
        tau=0.9*eps/(2*CJ)
        out,CJ2=T5.run(L,N,eps,tau,f,0.8,maxit=60,verbose=False)
        assert tau<=eps/(2*CJ2)
        ords=[x[4] for x in out if x[1]>1e-14 and np.isfinite(x[4])]
        okv=[ (x[2],x[3]) for x in out if x[1]>1e-12]
        res.append((ords[-1], max(a for a,b in okv), max(b for a,b in okv), tau))
    print("%-6s %-20s ordres N=8,16,24 : %s | max E^2/RHS interm. %.1e, Prop.1 %.1e | tau=%.1e..%.1e"%(lab,name," ".join("%.2f"%x[0] for x in res),max(x[1] for x in res),max(x[2] for x in res),min(x[3] for x in res),max(x[3] for x in res)))
