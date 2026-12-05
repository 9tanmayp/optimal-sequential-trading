"""Seeded Monte Carlo with common random numbers and exact-DP cross-checks."""
import numpy as np
from .model import TRADE, ABSTAIN, child

def simulate(model, policy, n=20000, seed=42, probabilities=None):
    """policy is callable or list of policies with episode-level mixture weights.
    Shared seed reproduces latent state, hazard and observation uniforms across strategies.
    """
    if n<2: raise ValueError('n must be >=2')
    rng=np.random.default_rng(seed); H=model.contract.horizon; J=len(model.sources)
    latent=rng.choice(len(model.prior),size=n,p=model.prior)
    outcomes=model.success[latent].astype(bool)
    signal_u=rng.random((n,H,J)); hazard_u=rng.random((n,H)); mix_u=rng.random(n)
    if probabilities is None: policies=[policy]; chosen=np.zeros(n,int)
    else:
        policies=policy; probs=np.asarray(probabilities,float)
        if len(probs)!=len(policies) or np.any(probs<0) or not np.isclose(probs.sum(),1): raise ValueError('invalid mixture')
        chosen=np.minimum(np.searchsorted(np.cumsum(probs),mix_u,side='right'),len(probs)-1)
    pnl=np.zeros(n); spend=np.zeros(n); time=np.zeros(n,int); traded=np.zeros(n,bool); expired=np.zeros(n,bool); purchases=np.zeros((n,J),int)
    # Group episodes with the same history and policy to avoid per-episode Python loops.
    groups={(i,model.root):np.flatnonzero(chosen==i) for i in np.unique(chosen)}
    for t in range(H+1):
        next_groups={}
        for (i,state),ids in groups.items():
            if len(ids)==0: continue
            a=policies[i](state); time[ids]=t
            if a==TRADE:
                traded[ids]=True; pnl[ids]+=np.where(outcomes[ids],model.contract.win(t),model.contract.lose)
            elif a==ABSTAIN: pass
            else:
                if t>=H or not 0<=a<J: raise ValueError('Invalid policy action')
                s=model.sources[a]; spend[ids]+=s.cost; pnl[ids]-=s.cost; purchases[ids,a]+=1
                die=hazard_u[ids,t]<s.hazard; expired[ids[die]]=True; time[ids[die]]=t+1
                alive=ids[~die]; pos=signal_u[alive,t,a]<model.positive[latent[alive],a]
                for sign,sel in [(True,alive[pos]),(False,alive[~pos])]:
                    if len(sel): next_groups.setdefault((i,child(state,a,sign)),[]).append(sel)
        groups={key:np.concatenate(v) for key,v in next_groups.items()}
    return dict(pnl=pnl,spend=spend,time=time,traded=traded,expired=expired,success=outcomes,purchases=purchases)

def summarize(data):
    pnl=data['pnl']; n=len(pnl); sd=pnl.std(ddof=1); se=sd/np.sqrt(n)
    return dict(n=n,mean=float(pnl.mean()),sd=float(sd),se=float(se),ci_low=float(pnl.mean()-1.96*se),ci_high=float(pnl.mean()+1.96*se),profit_probability=float((pnl>0).mean()),trade_rate=float(data['traded'].mean()),expiration_rate=float(data['expired'].mean()),missed_success_rate=float((data['success']&~data['traded']).sum()/max(1,data['success'].sum())),decision_time=float(data['time'].mean()),info_spend=float(data['spend'].mean()))
