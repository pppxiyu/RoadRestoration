"""Exact Newton solver for the same ridge-penalized conditional-choice objective."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import numpy as np
from scipy.linalg import cho_factor,cho_solve

def optimize(X,y,st,lam,weights=None,warm=None):
    ns=np.diff(np.r_[st,len(y)]);group=np.repeat(np.arange(len(st)),ns);weights=np.ones(len(st)) if weights is None else np.asarray(weights);roww=weights[group];w=np.zeros(X.shape[1]) if warm is None else warm.copy()
    def evaluate(w):
        u=X@w;mx=np.maximum.reduceat(u,st);exp=np.exp(u-mx[group]);den=np.add.reduceat(exp,st);p=exp/den[group]
        value=float(weights@(mx+np.log(den)-np.add.reduceat(y*u,st))+.5*lam*(w@w));g=X.T@((p-y)*roww)+lam*w
        return value,g,p
    value,g,p=evaluate(w)
    for iteration in range(40):
        if np.max(np.abs(g))<1e-5:return w,dict(iterations=iteration,gradient_max=float(np.max(np.abs(g))),penalized_objective=value,solver='exact_newton')
        B=np.add.reduceat(p[:,None]*X,st,axis=0)
        H=X.T@((p*roww)[:,None]*X)-B.T@(weights[:,None]*B);H.flat[::H.shape[0]+1]+=lam
        step=cho_solve(cho_factor(H,lower=True,check_finite=False),g,check_finite=False);descent=float(g@step);alpha=1.
        for search in range(35):
            nw=w-alpha*step;nv,ng,np_=evaluate(nw)
            if nv<=value-1e-4*alpha*descent+1e-10:break
            alpha*=.5
        else:raise RuntimeError('Newton line search failed')
        w,value,g,p=nw,nv,ng,np_
    raise RuntimeError(f'Newton failed to converge, gradient {np.abs(g).max()}')
