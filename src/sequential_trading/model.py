"""A static hidden outcome and optional persistent hidden information regime."""
from dataclasses import dataclass
import numpy as np

TRADE, ABSTAIN = -1, -2

@dataclass(frozen=True)
class Contract:
    horizon: int = 5
    gain: float = 100.0
    loss: float = 100.0
    fee: float = 1.0
    decay: float = .96
    def __post_init__(self):
        if not isinstance(self.horizon, int) or self.horizon < 0 or min(self.gain,self.loss,self.fee)<0 or not 0 <= self.decay <= 1:
            raise ValueError("Invalid contract")
    def win(self, t):
        return self.gain * self.decay**t - self.fee
    @property
    def lose(self):
        return -self.loss - self.fee
    def trade_value(self, p, t):
        return p*self.win(t)+(1-p)*self.lose

@dataclass(frozen=True)
class Source:
    name: str
    cost: float
    hazard: float
    def __post_init__(self):
        if self.cost < 0 or not 0 <= self.hazard <= 1:
            raise ValueError("Invalid source")

@dataclass(frozen=True)
class LatentModel:
    """prior[k], success[k], and positive[k,j]=P(signal_j=+|latent k).
    Conditional on k, observations are independent over time and sources.
    Hazards are independent of latent state and observations.
    """
    contract: Contract
    sources: tuple[Source, ...]
    prior: np.ndarray
    success: np.ndarray
    positive: np.ndarray
    def __post_init__(self):
        prior=np.array(self.prior,dtype=float,copy=True)
        success=np.array(self.success,dtype=float,copy=True)
        positive=np.array(self.positive,dtype=float,copy=True)
        if prior.ndim!=1 or success.shape!=prior.shape or positive.shape!=(len(prior),len(self.sources)):
            raise ValueError("Invalid latent model shapes")
        if not all(np.isfinite(a).all() for a in (prior,success,positive)) or np.any(prior<0) or not np.isclose(prior.sum(),1) or np.any((success!=0)&(success!=1)) or np.any((positive<0)|(positive>1)):
            raise ValueError("Invalid probability model")
        for name,arr in [('prior',prior/prior.sum()),('success',success),('positive',positive)]:
            arr.setflags(write=False); object.__setattr__(self,name,arr)
    @property
    def root(self): return (0,)*(2*len(self.sources))
    def posterior(self, state):
        counts=np.asarray(state).reshape(-1,2)
        weights=self.prior*np.prod(self.positive**counts[:,0]*(1-self.positive)**counts[:,1],axis=1)
        mass=weights.sum()
        return weights/mass if mass>0 else None
    def belief(self, state):
        b=self.posterior(state)
        return float(b@self.success) if b is not None else float(self.prior@self.success)
    def action_name(self,a):
        return 'trade' if a==TRADE else 'abstain' if a==ABSTAIN else self.sources[a].name

def child(state, j, positive):
    out=list(state); out[2*j+(0 if positive else 1)]+=1
    return tuple(out)

def binary_model(contract, sources, p, accuracy, correlation=0., common_accuracy=.75):
    """Each signal either copies a persistent shared bit (probability correlation)
    or uses independent private accuracy. The mixing weight is NOT Pearson rho.
    The common bit agrees with Y with probability common_accuracy.
    """
    a=np.asarray(accuracy,float)
    if a.shape!=(len(sources),) or np.any((a<.5)|(a>1)) or not 0<=p<=1 or not 0<=correlation<=1 or not .5<=common_accuracy<=1:
        raise ValueError("Invalid binary model parameters")
    priors=[]; ys=[]; probs=[]
    for y,py in [(0,1-p),(1,p)]:
        for c,pc in [(0, common_accuracy if y==0 else 1-common_accuracy),(1,common_accuracy if y==1 else 1-common_accuracy)]:
            priors.append(py*pc); ys.append(y)
            probs.append((1-correlation)*(a if y else 1-a)+correlation*c)
    return LatentModel(contract,tuple(sources),np.array(priors),np.array(ys),np.array(probs))

def mix_models(models, weights):
    """Static scenario is sampled once, not independently per observation."""
    weights=np.asarray(weights,float)
    if len(models)==0 or weights.shape!=(len(models),) or np.any(weights<0) or not np.isclose(weights.sum(),1): raise ValueError("Invalid scenario weights")
    m=models[0]
    if any(x.contract!=m.contract or x.sources!=m.sources for x in models): raise ValueError("Scenarios must share contract and actions")
    return LatentModel(m.contract,m.sources,np.concatenate([w*x.prior for w,x in zip(weights,models)]),np.concatenate([x.success for x in models]),np.concatenate([x.positive for x in models]))
