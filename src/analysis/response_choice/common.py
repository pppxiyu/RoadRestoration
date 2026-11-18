"""Choice-set centring, scores and spawn-safe workers."""
import os, signal, traceback, multiprocessing
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
if hasattr(signal,'pthread_sigmask'):signal.pthread_sigmask(signal.SIG_UNBLOCK,{signal.SIGCHLD})
import numpy as np
from concurrent.futures import ProcessPoolExecutor as _Pool
class ProcessPoolExecutor(_Pool):
 def __init__(self,**kwargs):super().__init__(mp_context=multiprocessing.get_context('spawn'),**kwargs)
 def __exit__(self,typ,err,tb):
  if err is not None:
   traceback.print_exception(typ,err,tb)
   if hasattr(self,'terminate_workers'):self.terminate_workers();return False
  return super().__exit__(typ,err,tb)

def starts(d):return np.r_[0,np.flatnonzero(d.state_id.values[1:]!=d.state_id.values[:-1])+1]

def center(x,st):return x-np.repeat(np.add.reduceat(x,st,axis=0)/np.diff(np.r_[st,len(x)])[:,None],np.diff(np.r_[st,len(x)]),axis=0)

def score(d,x,w):
 st=starts(d);ns=np.diff(np.r_[st,len(d)]);u=x@w;mx=np.maximum.reduceat(u,st);group=np.repeat(np.arange(len(st)),ns)
 lse=mx+np.log(np.add.reduceat(np.exp(u-mx[group]),st));chosen=np.add.reduceat(d.label.to_numpy()*u,st)
 equal=np.isclose(u,mx[group],atol=1e-10,rtol=0);unique=np.add.reduceat(equal.astype(int),st)==1
 match=np.add.reduceat((equal*d.label.to_numpy()),st)>0
 return dict(nll=float(np.mean(lse-chosen)),uniform_nll=float(np.log(ns).mean()),unique_choice_match=float(np.mean(unique & match)))
