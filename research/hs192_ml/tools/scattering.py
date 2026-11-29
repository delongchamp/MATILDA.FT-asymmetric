"""Silica-only controls, using q in nm^-1 and diameter in nm."""
import csv
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import spherical_jn

from parents import ROOT, MU, SEEDS

Q=np.round(np.arange(.060,.301,.001),6)


def amp(q, d):
    x=np.outer(np.atleast_1d(q),d)/2
    f=np.ones_like(x)
    np.divide(3*spherical_jn(1,x),x,out=f,where=x!=0)
    return f*(d/MU)**3


def py(q, d, phi):
    z,w=leggauss(64); r=(z+1)/2
    a=(1+2*phi)**2/(1-phi)**4
    b=-6*phi*(1+phi/2)**2/(1-phi)**4
    kernel=w/2*r**2*(a+b*r+.5*phi*a*r**3)
    return 1/(1+24*phi*(np.sinc(np.outer(q*d,r)/np.pi)@kernel))


def parent_spectrum(path):
    with np.load(path) as data:
        d=data["diameter"]; xyz=data["xyz"]; L=float(data["L"])
    dk=2*np.pi/L; n=int(np.ceil((Q[-1]+.012)/dk))
    v=np.arange(-n,n+1); h=np.stack(np.meshgrid(np.arange(n+1),v,v,indexing="ij"),axis=-1).reshape(-1,3)
    k2=(h*h).sum(1); q=dk*np.sqrt(k2)
    keep=((h[:,0]>0)|((h[:,0]==0)&(h[:,1]>0))|((h[:,0]==0)&(h[:,1]==0)&(h[:,2]>0)))&(q>=Q[0]-.012)&(q<=Q[-1]+.012)
    h=h[keep]; k2=k2[keep]
    shell,idx,count=np.unique(k2,return_inverse=True,return_counts=True)
    rad=dk*np.sqrt(shell); f=amp(rad,d); center=np.empty(len(h)); weighted=np.empty_like(center)
    ex=[np.exp(-1j*dk*np.outer(v,xyz[:,i])) for i in range(3)]
    for first in range(0,len(h),64):
        sl=slice(first,first+64); hs=h[sl]+n
        wave=ex[0][hs[:,0]]*ex[1][hs[:,1]]*ex[2][hs[:,2]]
        center[sl]=abs(wave.sum(axis=1))**2/len(d)
        weighted[sl]=abs((wave*f[idx[sl]]).sum(axis=1))**2/len(d)
    weights=np.exp(-.5*((Q[:,None]-rad)/.003)**2)*count
    weights/=weights.sum(axis=1)[:,None]
    return np.column_stack([weights@(np.bincount(idx,weights=y)/count) for y in (center,weighted)]
                           +[weights@np.mean(f**2,axis=1)])


def debye(d, xyz, q):
    f=amp(q,d); p=np.sum(f**2,axis=1)
    i,j=np.triu_indices(len(d),1); distances=np.linalg.norm(xyz[i]-xyz[j],axis=1)
    value=p+2*np.sum(f[:,i]*f[:,j]*np.sinc(np.outer(q,distances)/np.pi),axis=1)
    return p/len(d),value/len(d)


def table(path,columns,values):
    np.savetxt(path,np.column_stack(values),delimiter=",",header=",".join(columns),comments="",fmt="%.10g")


if __name__=="__main__":
    dest=ROOT/"evidence"
    spectra=[parent_spectrum(ROOT/"parents"/f"parent_{s}.npz") for s in SEEDS]
    center,weighted,p0=np.mean(spectra,axis=0).T
    table(dest/"bulk_scattering.csv",["q_nm_inv","S_centers","I_silica_per_particle","P_self","S_effective","S_PY_mono"],
          [Q,center,weighted,p0,weighted/p0,py(Q,MU,.50)])
    for f in sorted((ROOT/"fixtures").glob("*/particles.csv")):
        a=np.loadtxt(f,delimiter=",",skiprows=1,ndmin=2); q=np.arange(0,1.051,.001)
        d=2*a[:,3]; p,i=debye(d,a[:,:3],q)
        assert np.isclose(i[0],np.sum((d/MU)**3)**2/len(d))
        table(f.parent/"silica_debye.csv",["q_nm_inv","P_self","I_cluster","S_effective"],[q,p,i,i/p])
