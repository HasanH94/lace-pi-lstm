"""A priori design window of the barrier theorem (Corollary 3, Appendix B) for the two-link arm.

    python -m experiments.design_window inertia
    python -m experiments.design_window friction

For a grid of region sizes, gains and actuator bounds, prints the best ratio between the largest admissible barrier
level and the ultimate bound. A ratio below 1 for every setting means the window is empty, so safety has to be
certified at runtime (Theorem 5). The region is X = {|e| <= ebar, |rho| <= rhobar}, rho = M0^(1/2) r, and the r-box
follows from |r_i| <= rhobar * sqrt((M0^-1)_ii). All constants are certified with interval arithmetic (lace.barrier3).
"""
import sys
import numpy as np
from lace import plant as P, barrier3 as B3

fam = sys.argv[1]; thM=B3.theta_M_for(fam)
qq=np.linspace(-1.0,1.0,401)
minv_ii=np.array([np.diag(np.linalg.inv(P.M_of(x,np.r_[thM,0,0]))) for x in qq]).max(0)
for scale in (1.0,0.6):
  ref=P.Reference(P.DEFAULT_REF.a*scale,P.DEFAULT_REF.w,P.DEFAULT_REF.p)
  for alpha in (2.0,4.0,8.0):
    for eb,rh in ((0.05,0.1),(0.1,0.2),(0.2,0.4),(0.3,0.8)):
      rb=rh*np.sqrt(minv_ii)
      for ke in (0.5,1.0):
        c=B3.constants(fam,ref,alpha,(eb,eb),tuple(rb),0.05,thM,kappa_e=ke,nsplit=3,dt=0.02)
        out=[]
        for U in (21.5,30,40,60):
          best=None
          for mu in np.geomspace(1e-3,1e2,121):
            Sbar=0.5*min(eb**2,mu*rh**2); kE=ke/mu
            Kmin=(c['cC']+c['ce']**2/(2*alpha*mu))/c['nprime']
            for K in Kmin*np.geomspace(1.0001,1e3,250):
              beta=mu*(K*c['nprime']-c['cC'])-c['ce']**2/(2*alpha)
              zeta=min(alpha,beta/mu); delta=(mu*c['DM'])**2/(2*beta)
              Slow=delta/zeta; Sup=0.5*(max(U-c['Phi0max'],0)/(kE+K*np.sqrt(c['m0plus']/mu)))**2
              top=min(Sup,Sbar)
              if best is None or top/Slow>best: best=top/Slow
          out.append(f"U={U}:{best:.2g}")
        print(f"{fam} sc={scale} a={alpha} eb={eb} rho={rh} ke={ke} | DM={c['DM']:.2f} ce={c['ce']:.2f} n'={c['nprime']:.2f} cC={c['cC']:.2f} Phi0={c['Phi0max']:.1f} | best top/Slow: "+" ".join(out),flush=True)
