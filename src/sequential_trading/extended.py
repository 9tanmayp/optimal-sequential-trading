"""Competitive benchmarks and extensions to the synthetic trading model."""
from dataclasses import replace
from functools import lru_cache
from itertools import product
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .experiments import configuration, save
from .model import Contract, Source, TRADE, ABSTAIN, binary_model, mix_models, child
from .solver import ExactSolver, evaluate, immediate
from .robust import solve_minimax


def schedule_policy(model, schedule):
    stop = immediate(model)
    return lambda state: schedule[sum(state)] if sum(state) < len(schedule) else stop(state)


def threshold_policy(model, spec):
    j, lo, hi = spec
    stop = immediate(model)
    def policy(state):
        p = model.belief(state)
        return stop(state) if sum(state) >= model.contract.horizon or p <= lo or p >= hi else j
    return policy


def myopic_policy(model):
    """Choose the best acquisition followed by immediate optimal stopping."""
    @lru_cache(None)
    def policy(state):
        t = sum(state)
        b = model.posterior(state)
        if b is None:
            return ABSTAIN
        stop = max(0., model.contract.trade_value(float(b @ model.success), t))
        best, action = stop, TRADE if stop > 0 else ABSTAIN
        if t < model.contract.horizon:
            payoff = np.where(model.success, model.contract.win(t+1), model.contract.lose)
            for j, s in enumerate(model.sources):
                ell = model.positive[:, j]
                gross = max(0., float((b*ell) @ payoff)) + max(0., float((b*(1-ell)) @ payoff))
                value = -s.cost + (1-s.hazard)*gross
                if value > best + 1e-12:
                    best, action = value, j
        return action
    return policy


def tune(model):
    """Exact simultaneous evaluation of every open-loop schedule and threshold candidate."""
    H, J = model.contract.horizon, len(model.sources)
    schedules = [s for h in range(H+1) for s in product(range(J), repeat=h)]
    thresholds = [(j,lo/20,hi/20) for j in range(J)
                  for lo in range(11) for hi in range(10,21) if lo<hi]
    ns, nt = len(schedules), len(thresholds)
    schedule_actions = np.full((H+1,ns),-1,dtype=int)
    for i,s in enumerate(schedules):
        schedule_actions[:len(s),i] = s
    th_j, lo, hi = np.array(thresholds).T
    @lru_cache(None)
    def rec(state):
        t = sum(state)
        b = model.posterior(state)
        if b is None:
            return np.zeros(ns+nt)
        p = float(b @ model.success)
        values = np.full(ns+nt,max(0.,model.contract.trade_value(p,t)))
        if t == H:
            return values
        actions = np.r_[schedule_actions[t],np.where((p>lo)&(p<hi),th_j,-1)].astype(int)
        for j,s in enumerate(model.sources):
            selected = actions==j
            if not selected.any():
                continue
            q = float(b @ model.positive[:,j])
            cont = np.full(selected.sum(),-s.cost,dtype=float)
            if s.hazard<1:
                if q>0:
                    cont += (1-s.hazard)*q*rec(child(state,j,True))[selected]
                if q<1:
                    cont += (1-s.hazard)*(1-q)*rec(child(state,j,False))[selected]
            values[selected] = cont
        return values
    v = rec(model.root)
    i,j = int(np.argmax(v[:ns])),int(np.argmax(v[ns:]))
    return schedules[i],thresholds[j],float(v[i]),float(v[ns+j])


def comparison(model):
    sch,th,fixed,threshold = tune(model)
    optimal = ExactSolver(model).value()
    now = evaluate(model,immediate(model))
    myopic = evaluate(model,myopic_policy(model))
    best = max(now,fixed,threshold,myopic)
    assert optimal>=best-1e-9
    assert abs(evaluate(model,schedule_policy(model,sch))-fixed)<1e-9
    assert abs(evaluate(model,threshold_policy(model,th))-threshold)<1e-9
    return dict(immediate=now,fixed=fixed,threshold=threshold,myopic=myopic,optimal=optimal,
                best_simple=best,dp_margin=max(0.,optimal-best),
                fixed_schedule=list(sch),threshold_spec=list(th))


def regime_sweep(c,sources):
    rows=[]
    for p,a,cost,hscale,H in product([.35,.50,.60,.75],[.75,.86,.95],[4.,9.,15.],[.5,1.,1.5],[2,3,5]):
        ss=tuple(replace(s,hazard=s.hazard*hscale,cost=cost if j==2 else s.cost)
                 for j,s in enumerate(sources))
        m=binary_model(replace(c,horizon=H),ss,p,[.56,.69,a])
        rows.append(dict(prior=p,premium_accuracy=a,premium_cost=cost,hazard_scale=hscale,horizon=H,**comparison(m)))
    return pd.DataFrame(rows)


def stress(c,sources,nominal,scenarios):
    models=list(scenarios.values())
    robust=solve_minimax(models)
    opt=ExactSolver(nominal)
    bayes=ExactSolver(mix_models(models,np.ones(len(models))/len(models)))
    sch,th,_,_=tune(nominal)
    policies=dict(immediate=immediate(nominal),fixed=schedule_policy(nominal,sch),
                  threshold=threshold_policy(nominal,th),myopic=myopic_policy(nominal),
                  nominal=opt.action,ensemble=bayes.action)
    rows=[]
    for p,a,r in product([.42,.55,.68],[(.53,.62,.74),(.56,.69,.86),(.59,.76,.93)],[.2,.5,.8]):
        true=binary_model(c,sources,p,a,correlation=r)
        row=dict(prior=p,accuracies=list(a),copy_weight=r,oracle=ExactSolver(true).value())
        row.update({name:evaluate(true,pol) for name,pol in policies.items()})
        row['robust']=sum(w*evaluate(true,pol) for w,pol in zip(robust.probabilities,robust.policies))
        rows.append(row)
    return pd.DataFrame(rows)


def column_trials(c,sources):
    """Fixed-seed scenario sets, retaining all trials rather than selected successes."""
    rng=np.random.default_rng(42)
    rows=[]
    for i in range(24):
        specs=[]; models=[]
        for j in range(3):
            p=float(rng.uniform(.25,.8)); a=sorted(rng.uniform(.5,.98,3)); r=float(rng.uniform(0,.8))
            specs.append(dict(prior=p,accuracy=a,copy_weight=r))
            models.append(binary_model(replace(c,horizon=3),sources,p,a,correlation=r))
        sol=solve_minimax(models)
        rows.append(dict(trial=i,iterations=sol.iterations,lower=sol.lower_bound,upper=sol.upper_bound,
                         gap=sol.gap,scenarios=json.dumps(specs)))
    return pd.DataFrame(rows)


def survival_policy(prior,acc,hazard,c,cost):
    """One-source DP with outcome-dependent survival, state (t, positive count)."""
    a0,a1=acc; h0,h1=hazard
    @lru_cache(None)
    def belief(t,k):
        w1=prior*(1-h1)**t*a1**k*(1-a1)**(t-k)
        w0=(1-prior)*(1-h0)**t*a0**k*(1-a0)**(t-k)
        return w1/(w0+w1) if w1+w0 else prior
    @lru_cache(None)
    def rec(t,k):
        p=belief(t,k); g=c.trade_value(p,t); v=max(0.,g); action=TRADE if g>0 else ABSTAIN
        if t<c.horizon:
            plus=p*(1-h1)*a1+(1-p)*(1-h0)*a0
            minus=p*(1-h1)*(1-a1)+(1-p)*(1-h0)*(1-a0)
            cont=-cost+plus*rec(t+1,k+1)[0]+minus*rec(t+1,k)[0]
            if cont>v+1e-12:
                return cont,0
        return v,action
    return lambda t,k:rec(t,k)[1],rec(0,0)[0]


def survival_experiment(seed=20261205):
    """Toy quote-survival and signed-imbalance event tapes, not real market data."""
    c=Contract(horizon=5); cost=3.; p=.55; acc=(.32,.68); hazard=(.22,.04)
    def tape(n,seed):
        rng=np.random.default_rng(seed); y=rng.random(n)<p
        s=rng.random((n,c.horizon))<np.where(y,acc[1],acc[0])[:,None]
        e=rng.random((n,c.horizon))<np.where(y,hazard[1],hazard[0])[:,None]
        return y,s,e
    y,s,e=tape(20000,seed)
    alive=np.ones(len(y),bool); counts=np.zeros((2,4))
    for t in range(c.horizon):
        for j in range(2):
            at=alive&(y==j); survive=at&~e[:,t]
            counts[j]+=[at.sum(),(at&e[:,t]).sum(),survive.sum(),(survive&s[:,t]).sum()]
        alive &= ~e[:,t]
    phat=(y.sum()+1)/(len(y)+2); ahat=(counts[:,3]+1)/(counts[:,2]+2)
    hh=(counts[:,1]+1)/(counts[:,0]+2); pooled=(counts[:,1].sum()+1)/(counts[:,0].sum()+2)
    test_y,signals,expires=tape(40000,seed+1)
    def run(policy):
        pnl=np.zeros(len(test_y)); alive=np.ones(len(test_y),bool); k=np.zeros(len(test_y),int)
        for t in range(c.horizon+1):
            for j in range(t+1):
                ids=np.flatnonzero(alive&(k==j))
                if not len(ids):
                    continue
                action=policy(t,j)
                if action==TRADE:
                    pnl[ids]+=np.where(test_y[ids],c.win(t),c.lose); alive[ids]=False
                elif action==ABSTAIN:
                    alive[ids]=False
                else:
                    pnl[ids]-=cost; alive[ids[expires[ids,t]]]=False
            if t<c.horizon:
                k[alive]+=signals[alive,t]
        return pnl
    aware,_=survival_policy(phat,ahat,hh,c,cost)
    naive,_=survival_policy(phat,ahat,(pooled,pooled),c,cost)
    oracle,_=survival_policy(p,acc,hazard,c,cost)
    payoffs={name:run(pol) for name,pol in [('survival_aware',aware),('pooled_hazard',naive),('oracle',oracle)]}
    diff=payoffs['survival_aware']-payoffs['pooled_hazard']; se=float(diff.std(ddof=1)/np.sqrt(len(diff)))
    return dict(train_n=len(y),test_n=len(test_y),prior_estimate=phat,signal_positive_estimates=ahat.tolist(),
                hazard_estimates=hh.tolist(),pooled_hazard=pooled,
                means={k:float(v.mean()) for k,v in payoffs.items()},paired_gain=float(diff.mean()),
                paired_ci=[float(diff.mean()-1.96*se),float(diff.mean()+1.96*se)])


def run(output):
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    c,s,m,scenarios=configuration(); nominal=comparison(m)
    sweep=regime_sweep(c,s);sweep.to_csv(out/'competitive_sweep.csv',index=False)
    held=stress(c,s,m,scenarios);held.to_csv(out/'heldout_stress.csv',index=False)
    trials=column_trials(c,s);trials.to_csv(out/'column_generation_trials.csv',index=False)
    margins=sweep.dp_margin
    cols=['immediate','fixed','threshold','myopic','nominal','ensemble','robust']
    summary=dict(nominal=nominal,
        sweep=dict(n=len(sweep),median=float(margins.median()),mean=float(margins.mean()),
                   max=float(margins.max()),within_01=int((margins<=.1).sum()),above_1=int((margins>1).sum()),
                   above_5=int((margins>5).sum()),largest_case=sweep.loc[margins.idxmax()].to_dict()),
        heldout=dict(n=len(held),means=held[cols].mean().to_dict(),worst=held[cols].min().to_dict(),
                     mean_regret={k:float((held.oracle-held[k]).mean()) for k in cols}),
        column_generation=dict(n=len(trials),iterative=int((trials.iterations>1).sum()),
                               max_iterations=int(trials.iterations.max()),max_gap=float(trials.gap.max())),
        survival=survival_experiment())
    (out/'extended_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    fig,ax=plt.subplots(figsize=(8,4));ax.hist(margins,bins=24)
    ax.set(xlabel='DP gain over best tuned simple policy (payoff units)',ylabel='Number of designs',title='When is sequential planning valuable?')
    save(fig,out/'competitive_margin.png')
    fig,ax=plt.subplots(figsize=(8,4));sweep.boxplot(column='dp_margin',by='horizon',ax=ax)
    ax.set(xlabel='Horizon',ylabel='DP margin',title='Planning advantage by horizon');fig.suptitle('')
    save(fig,out/'margin_horizon.png')
    print(json.dumps(summary,indent=2));return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',default='results')
    run(parser.parse_args().output)
