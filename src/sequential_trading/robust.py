"""Static finite-scenario maximin stopping via policy generation and LP duality."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linprog
from .model import mix_models
from .solver import ExactSolver, evaluate

@dataclass
class RobustResult:
    policies: list
    probabilities: np.ndarray
    scenario_values: np.ndarray
    lower_bound: float
    upper_bound: float
    adversary: np.ndarray
    iterations: int
    @property
    def gap(self): return self.upper_bound-self.lower_bound

def solve_minimax(models, tol=1e-8, max_iter=100):
    """Nature chooses one scenario before trading; trader may randomize once.
    Master LP yields feasible guarantee L. Its dual weights produce a Bayes
    best response whose value is an upper bound U on the full minimax game.
    No scenario changes mid-episode. Returned gap certifies solution quality.
    """
    n=len(models)
    if n<1 or max_iter<1 or tol<0: raise ValueError("Invalid robust solver options")
    policies=[]; cols=[]; w=np.ones(n)/n
    def add(weights):
        s=ExactSolver(mix_models(models,weights)); s.value()
        policies.append(s.action); cols.append([evaluate(m,s.action) for m in models])
    # Seed with individual optima and uniform Bayesian policy.
    for w0 in [*np.eye(n),w]: add(w0)
    for it in range(1,max_iter+1):
        A=np.array(cols).T; k=A.shape[1]
        # max z s.t. A x >= z, x simplex
        lp=linprog(np.r_[np.zeros(k),-1.],A_ub=np.c_[-A,np.ones(n)],b_ub=np.zeros(n),A_eq=np.r_[np.ones(k),0.][None,:],b_eq=[1.],bounds=[(0,None)]*k+[(None,None)],method='highs')
        if not lp.success: raise RuntimeError(lp.message)
        x=np.maximum(lp.x[:k],0); x/=x.sum(); lower=float(np.min(A@x))
        w=np.maximum(-lp.ineqlin.marginals,0); w/=w.sum()
        s=ExactSolver(mix_models(models,w)); upper=float(s.value())
        if upper-lower<=tol or it==max_iter:
            return RobustResult(policies,x,A@x,lower,max(upper,lower),w,it)
        policies.append(s.action); cols.append([evaluate(m,s.action) for m in models])
    raise AssertionError('unreachable')
