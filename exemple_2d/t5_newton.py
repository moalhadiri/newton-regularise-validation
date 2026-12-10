# Fonction commune : méthode de Newton avec solution discrète imposée, et rapports de la Proposition 1.
import numpy as np, scipy.linalg as sl
from p1newton import *
def run(L, N, eps, tau, Ustar_f, pert_amp, maxit=12, verbose=True, label=""):
    msh=mesh(N); P=msh["P"]; free=msh["free"]; h=msh["h"]; d=2; r=L.r
    ML,M,K=matrices_normes(msh); m=msh["m"]; A=msh["A"]
    cstar=sl.eigh(ML,M,eigvals_only=True).min(); cm=min(m.min(),A.min())/h**d
    Ustar=Ustar_f(P)
    pert=pert_amp*np.sin(np.pi*P[:,0])*np.sin(np.pi*P[:,1]/2)*(1+0.5*np.cos(5*P[:,0]))
    Uold=Ustar+pert; Uold[~free]=Ustar[~free]
    src=residu(msh,L,Ustar,Uold,tau,eps)          # F(Ustar)=0 par construction
    E2=lambda e: eps*e@ML@e+tau*L.Dm*e@K@e
    U=Uold.copy(); hist=[]; Lams=[grad_inf(msh,Ustar),grad_inf(msh,U)]
    etas=[U-Ustar]
    for i in range(maxit):
        F=residu(msh,L,U,Uold,tau,eps,src)[free]
        J=jacobien(msh,L,U,tau,eps)[np.ix_(free,free)]
        U=U.copy(); U[free]-=np.linalg.solve(J,F)
        etas.append(U-Ustar); Lams.append(grad_inf(msh,U))
        if np.sqrt(E2(etas[-1]))<1e-13: break
    Lam=max(Lams)
    CD=L.C1*(2*Lam+1); CS0=L.C1*(2*Lam**2+Lam); CS1=L.C1*(4*Lam+1); CJ=(CS0+(CD**2+CS1**2)/L.Dm)/cstar
    cq=L.gamma_k*(2*Lam+1)/(1+r); cs=L.gamma_k*(2*Lam**2+Lam)/(1+r); g=L.gamma_th; C1=L.C1; Dm=L.Dm
    A1=(8*g**2/((1+r)**2*eps)+16*tau*cq**2/(Dm*cstar)+24*tau**2*cs**2/(cstar**2*eps))*(cm*h**d)**(-r)*eps**(-(1+r))
    B1=(cm*h**d)**-1*(64*C1**2/(eps*Dm**2)+24*tau*CS1**2/(cstar*eps**2*Dm)+24*C1**2/(cstar*eps*Dm**2))
    Es=[np.sqrt(E2(e)) for e in etas]
    if verbose:
        print("%s N=%d eps=%.3g tau=%.3g (tau<=eps/(2C_J) ? %s, tau<=eps ? %s) Lambda1=%.2f"%(label,N,eps,tau,tau<=eps/(2*CJ),tau<=eps,Lam))
    out=[]
    for i in range(1,len(Es)):
        e=etas[i-1]; Sig,Nr,Pp,Q=normes_reste(msh,e,r)
        rhs1=8*g**2/((1+r)**2*eps)*Sig+16*tau/Dm*(cq**2*Nr+4*C1**2*Pp)+24*tau**2/(cstar*eps)*(cs**2*Nr+CS1**2*Pp+C1**2*Q)
        rhs2=A1*Es[i-1]**(2+2*r)+B1*Es[i-1]**4
        order=np.log(Es[i]/Es[i-1])/np.log(Es[i-1]/Es[i-2]) if i>=2 and Es[i]>0 and Es[i-1]<Es[i-2] else np.nan
        out.append((i,Es[i],Es[i]**2/rhs1 if rhs1>0 else np.nan,Es[i]**2/rhs2 if rhs2>0 else np.nan,order,Lams[i]))
        if verbose: print("   i=%d  E_i=%.3e  E_i^2/RHS(intermediaire)=%.2e  E_i^2/RHS(Prop.1)=%.2e  ordre=%.2f  ||grad||=%.2f"%out[-1])
    return out, CJ
if __name__=="__main__":
    L=LoisLisses
    Ustar_f=lambda P: -0.6+0.5*np.sin(2*P[:,0])*np.cos(1.5*P[:,1])+0.3*P[:,1]
    for N in (8,16):
        # on fixe tau a eps/(2C_J) avec C_J calcule sur une premiere passe
        _,CJ=run(L,N,0.5,1e-3,Ustar_f,0.8,verbose=False)
        run(L,N,0.5,0.5/(2*CJ)*0.9,Ustar_f,0.8,label="lisse r=1")
        # hors hypotheses de pas de temps (tau grand) : la convergence reste quadratique ici
        run(L,N,0.5,0.2,Ustar_f,0.8,label="lisse r=1, tau grand")
