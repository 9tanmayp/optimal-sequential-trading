"""Exact sufficient-statistic dynamic programming and a scalar-belief grid."""
from functools import lru_cache
import numpy as np
from .model import TRADE, ABSTAIN, child

class ExactSolver:
    """Memoized recursion on source-specific positive/negative counts.
    Exact up to floating point, not a discretized posterior approximation.
    """
    def __init__(self, model):
        self.model=model
        self._solve=lru_cache(None)(self._solve_state)
    def _solve_state(self,state):
        m=self.model; t=sum(state); b=m.posterior(state)
        # Off-support histories are possible when evaluating a policy under a
        # different scenario; use a declared conservative abstention fallback.
        if b is None: return 0., ABSTAIN
        p=float(b@m.success); trade=m.contract.trade_value(p,t)
        v,a=(float(trade),TRADE) if trade>0 else (0.,ABSTAIN)
        if t<m.contract.horizon:
            for j,s in enumerate(m.sources):
                q=float(b@m.positive[:,j]); cont=-s.cost
                if s.hazard<1:
                    if q>0: cont+=(1-s.hazard)*q*self._solve(child(state,j,True))[0]
                    if q<1: cont+=(1-s.hazard)*(1-q)*self._solve(child(state,j,False))[0]
                if cont>v+1e-12: v,a=float(cont),j
        return v,a
    def value(self,state=None): return self._solve(self.model.root if state is None else state)[0]
    def action(self,state): return self._solve(state)[1]
    @property
    def states(self): return self._solve.cache_info().currsize

def immediate(model):
    return lambda state: TRADE if model.contract.trade_value(model.belief(state),sum(state))>0 else ABSTAIN

def fixed_wait(model, steps=2, source=1):
    if not 0<=steps<=model.contract.horizon or not 0<=source<len(model.sources): raise ValueError("Invalid fixed policy")
    stop=immediate(model)
    return lambda state: source if sum(state)<steps else stop(state)

def confidence_rule(model, upper=.80, lower=.20, source=1):
    if not 0<=lower<upper<=1 or not 0<=source<len(model.sources): raise ValueError("Invalid confidence policy")
    def action(state):
        p=model.belief(state); t=sum(state)
        if t==model.contract.horizon or p>=upper: return immediate(model)(state)
        if p<=lower: return ABSTAIN
        return source
    return action

def evaluate(model, policy):
    """Exact expected net payoff of a fixed policy under a true model."""
    @lru_cache(None)
    def rec(state):
        b=model.posterior(state)
        if b is None: return 0.
        a=policy(state); t=sum(state)
        if a==TRADE: return float(model.contract.trade_value(float(b@model.success),t))
        if a==ABSTAIN: return 0.
        if t>=model.contract.horizon or not 0<=a<len(model.sources): raise ValueError("Policy chose unavailable action")
        s=model.sources[a]; q=float(b@model.positive[:,a])
        if s.hazard==1: return -s.cost
        return -s.cost+(1-s.hazard)*((q*rec(child(state,a,True)) if q>0 else 0)+((1-q)*rec(child(state,a,False)) if q<1 else 0))
    return rec(model.root)

def exact_metrics(model, policy):
    """Expected net payoff, information spend, elapsed time and event rates.

    missed_success_joint is P(Y=1 and no trade); divide by initial P(Y=1)
    to obtain the missed-success rate conditional on a profitable latent outcome.
    """
    @lru_cache(None)
    def rec(state):
        b=model.posterior(state)
        if b is None: return np.zeros(6)
        p=float(b@model.success); t=sum(state); a=policy(state)
        # payoff, spend, additional elapsed steps, trade, expiration, missed success
        if a==TRADE: return np.array([model.contract.trade_value(p,t),0,0,1,0,0])
        if a==ABSTAIN: return np.array([0,0,0,0,0,p])
        if t>=model.contract.horizon or not 0<=a<len(model.sources): raise ValueError('Invalid policy action')
        s=model.sources[a]; q=float(b@model.positive[:,a]); v=np.array([-s.cost,s.cost,1,0,s.hazard,s.hazard*p])
        if s.hazard<1:
            if q>0: v+=(1-s.hazard)*q*rec(child(state,a,True))
            if q<1: v+=(1-s.hazard)*(1-q)*rec(child(state,a,False))
        return v
    values=rec(model.root)
    names=['value','info_spend','decision_time','trade_rate','expiration_rate','missed_success_joint']
    out=dict(zip(names,map(float,values)))
    p=model.belief(model.root)
    out['missed_success_rate']=out['missed_success_joint']/p if p>0 else 0.
    return out

class GridSolver:
    """Fast approximate DP for independent symmetric signals, vectorized over p.
    Linear interpolation of continuation values; boundaries p=0,1 included.
    """
    def __init__(self, contract, sources, accuracy, points=2001):
        if points<3: raise ValueError("Use >=3 grid points")
        self.contract=contract; self.sources=tuple(sources); self.accuracy=np.asarray(accuracy,float)
        if self.accuracy.shape!=(len(sources),) or np.any((self.accuracy<.5)|(self.accuracy>1)): raise ValueError("Invalid accuracy")
        p=self.p=np.linspace(0,1,points)
        self.values=np.zeros((contract.horizon+1,points)); self.actions=np.full(self.values.shape,ABSTAIN,int)
        self.action_values=np.full((contract.horizon+1,2+len(sources),points),-np.inf)
        for t in range(contract.horizon,-1,-1):
            qvals=self.action_values[t]; qvals[0]=0.; qvals[1]=contract.trade_value(p,t)
            if t<contract.horizon:
                for j,(s,a) in enumerate(zip(sources,self.accuracy)):
                    q=p*a+(1-p)*(1-a)
                    plus=np.divide(p*a,q,out=np.zeros_like(p),where=q>0)
                    minus=np.divide(p*(1-a),1-q,out=np.zeros_like(p),where=q<1)
                    qvals[2+j]=-s.cost+(1-s.hazard)*(q*np.interp(plus,p,self.values[t+1])+(1-q)*np.interp(minus,p,self.values[t+1]))
            k=np.argmax(qvals,axis=0)
            self.values[t]=np.take_along_axis(qvals,k[None,:],axis=0)[0]
            self.actions[t]=np.array([ABSTAIN,TRADE,*range(len(sources))])[k]
    def value(self,p,t=0): return np.interp(p,self.p,self.values[t])
    def boundaries(self,t=0):
        """Report all action transitions; never assume one acquisition band per source."""
        a=self.actions[t]; idx=np.flatnonzero(a[1:]!=a[:-1])+1
        return [(float(self.p[i]),int(a[i-1]),int(a[i])) for i in idx]
