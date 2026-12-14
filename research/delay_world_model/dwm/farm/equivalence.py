"""Prespecified two one-sided equivalence tests on fixed-state categorical probabilities."""
from statistics import NormalDist
import numpy as np


def score_bounds(x,n,z):
    p=x/n
    z2=z*z
    center=(p+z2/(2*n))/(1+z2/n)
    radius=z*np.sqrt(p*(1-p)/n+z2/(4*n*n))/(1+z2/n)
    return np.maximum(0.,center-radius),np.minimum(1.,center+radius)


def newcombe(graph,tape,*,count,margin,alpha):
    """Newcombe method 10, with Wilson limits. Graph minus TapeStep in each category."""
    a,b=np.asarray(graph),np.asarray(tape)
    if (a.ndim!=1 or a.shape!=b.shape or count<=0 or not 0<alpha<.5 or not 0<margin<1
            or any(v.dtype.kind not in "iu" or np.any(v<0) or v.sum()!=count for v in (a,b))):
        raise ValueError("invalid test design or incomplete categories")
    z=NormalDist().inv_cdf(1-alpha)
    lo_a,hi_a=score_bounds(a,count,z)
    lo_b,hi_b=score_bounds(b,count,z)
    pa,pb=a/count,b/count
    diff=pa-pb
    lo=diff-np.hypot(pa-lo_a,hi_b-pb)
    hi=diff+np.hypot(hi_a-pa,pb-lo_b)
    return dict(graph=a.tolist(),tape=b.tolist(),gap=diff.tolist(),lo=lo.tolist(),hi=hi.tolist(),
                lower_test=(lo>-margin).tolist(),upper_test=(hi<margin).tolist(),
                equivalent=bool(np.all((lo>-margin)&(hi<margin))))
