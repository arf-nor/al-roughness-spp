import os, sys
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, '..', 'src'))
RES = os.path.join(_HERE, '..', 'results')
FIG = os.path.join(_HERE, '..', 'figures')
os.makedirs(RES, exist_ok=True); os.makedirs(FIG, exist_ok=True)
import numpy as np, json
from rough_optics import *
from rayleigh1d import rayleigh_profile
from validation_helpers import spm1d, prof1d

def main():
    out={}
    # (a) sinusoid resonance scan
    lam=193.; eps=eps_al(lam); th=20.; k0=2*np.pi/lam; ks=k_spp(lam,eps).real
    Pres=2*np.pi/(k0*np.sin(np.radians(th))+ks)
    Ps=Pres*np.linspace(0.9,1.1,41); A={}
    for a in [0.5,1.0,2.0]:
        r=[]
        for P in Ps:
            x=np.arange(512)*P/512; h=a*np.cos(2*np.pi*x/P)
            R1=spm1d(h,P,lam,eps,th,'p'); o=rayleigh_profile(h,P,lam,eps,th,'p',N=20)
            r.append((R1[0],o['Rspec']))
        A[str(a)]=r
    out['sin']=dict(P=Ps.tolist(),Pres=Pres,data=A,R0=float(SPM(lam,eps,th,0,'p').R0))
    # (b) random parity
    rows=[]
    for lam in [121.6,157.6,193.,248.,355.,532.]:
      eps=eps_al(lam)
      for pol in 'sp':
        for sig in [0.5,1.0,2.0]:
          for seed in range(2):
            h=prof1d(1500.,2048,sig,40.,0.8,1.0,seed)
            R1=spm1d(h,1500.,lam,eps,10.,pol); o=rayleigh_profile(h,1500.,lam,eps,10.,pol,N=260)
            R0=SPM(lam,eps,10,0,pol).R0
            rows.append(dict(lam=lam,pol=pol,sig=sig,seed=seed,R0=R0,
                 spm=dict(dR=R0-R1[0],TIS=R1[1],dA=R1[2]-(1-R0)),
                 rig=dict(dR=R0-o['Rspec'],TIS=o['TIS'],dA=o['A']-(1-R0))))
      print(lam,flush=True)
    out['rand']=rows
    json.dump(out,open(os.path.join(RES, 'res_valid.json'),'w'))


if __name__ == '__main__':
    main()
