"""Reproducible experiments. Run python -m sequential_trading.experiments."""
import argparse
from pathlib import Path
from dataclasses import replace
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from .model import Contract, Source, binary_model, mix_models
from .solver import ExactSolver, GridSolver, immediate, fixed_wait, confidence_rule, evaluate, exact_metrics
from .robust import solve_minimax
from .simulation import simulate, summarize

NAMES=['Abstain','Trade','Wait','Cheap signal','Premium signal']
COLORS=['#b7c3d0','#215c91','#e5b34a','#58a78f','#7956a5']

def configuration():
    contract=Contract(horizon=5,gain=100,loss=100,fee=1,decay=.96)
    sources=(Source('wait',0,.08),Source('cheap',2.5,.10),Source('premium',9,.12))
    nominal=binary_model(contract,sources,.60,[.56,.69,.86])
    scenarios={
        'nominal':nominal,
        'weak_signals':binary_model(contract,sources,.60,[.52,.60,.72]),
        'correlated':binary_model(contract,sources,.60,[.56,.69,.86],correlation=.65),
        'lower_prior':binary_model(contract,sources,.47,[.56,.69,.86]),
        'higher_prior':binary_model(contract,sources,.70,[.56,.69,.86]),
    }
    return contract,sources,nominal,scenarios

def save(fig, path):
    fig.tight_layout(); fig.savefig(path,dpi=160,bbox_inches='tight'); plt.close(fig)

def run(output,n=40000,seed=20261205):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    c,s,m,scenarios=configuration(); models=list(scenarios.values())
    opt=ExactSolver(m); robust=solve_minimax(models); bayes=ExactSolver(mix_models(models,np.ones(len(models))/len(models)))
    policies={'immediate':immediate(m),'fixed_wait':fixed_wait(m,2,1),'confidence':confidence_rule(m,.8,.2,1),'optimal':opt.action,'robust':robust.policies,'bayesian_ensemble':bayes.action}
    rows=[]; pair_rows=[]; scenario_exact=[]
    for i,(name,true) in enumerate(scenarios.items()):
        samples={}
        for label,policy in policies.items():
            probs=robust.probabilities if label=='robust' else None
            data=simulate(true,policy,n=n,seed=seed+i,probabilities=probs)
            exact=float(sum(w*evaluate(true,p) for w,p in zip(probs,policy))) if probs is not None else evaluate(true,policy)
            row=dict(scenario=name,strategy=label,exact_value=exact,**summarize(data))
            for j,source in enumerate(s): row[f'uses_{source.name}']=float(data['purchases'][:,j].mean())
            row['mc_z']=(row['mean']-exact)/row['se'] if row['se']>0 else 0.
            rows.append(row); samples[label]=data['pnl']
        for label in policies:
            if label=='optimal': continue
            diff=samples['optimal']-samples[label]; se=diff.std(ddof=1)/np.sqrt(n)
            pair_rows.append(dict(scenario=name,comparison=f'optimal - {label}',mean=diff.mean(),se=se,ci_low=diff.mean()-1.96*se,ci_high=diff.mean()+1.96*se))
        scenario_exact.append(dict(scenario=name,oracle=ExactSolver(true).value()))
    table=pd.DataFrame(rows); table.to_csv(output/'strategy_metrics.csv',index=False,float_format='%.8f')
    pd.DataFrame(pair_rows).to_csv(output/'paired_differences.csv',index=False)
    pd.DataFrame(scenario_exact).to_csv(output/'oracle_values.csv',index=False)
    cert=dict(lower_bound=robust.lower_bound,upper_bound=robust.upper_bound,gap=robust.gap,iterations=robust.iterations,scenario_values=dict(zip(scenarios,robust.scenario_values.tolist())),least_favorable_weights=dict(zip(scenarios,robust.adversary.tolist())),policy_weights=robust.probabilities.tolist(),nominal_optimal_value=opt.value(),nominal_root_action=m.action_name(opt.action(m.root)),n=n,seed=seed)
    (output/'robust_certificate.json').write_text(json.dumps(cert,indent=2)+'\n')
    # Policy map and all transitions on a fine grid.
    grid=GridSolver(c,s,[.56,.69,.86],4001)
    fig,ax=plt.subplots(figsize=(9,3.8)); cmap=ListedColormap(COLORS); norm=BoundaryNorm(np.arange(-.5,5.5),5)
    im=ax.imshow(grid.actions+2,aspect='auto',origin='lower',extent=(0,1,-.5,c.horizon+.5),cmap=cmap,norm=norm,interpolation='nearest')
    bar=fig.colorbar(im,ax=ax,ticks=range(5),pad=.02); bar.ax.set_yticklabels(NAMES); ax.set(xlabel='Posterior probability of success',ylabel='Elapsed decision steps',title='Optimal action by belief and time'); ax.set_yticks(range(c.horizon+1)); save(fig,output/'policy_map.png')
    pd.DataFrame([dict(time=t,belief=p,from_action=m.action_name(a),to_action=m.action_name(b)) for t in range(c.horizon+1) for p,a,b in grid.boundaries(t)]).to_csv(output/'thresholds.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,4));
    for t in [0,2,5]: ax.plot(grid.p,grid.values[t],label=f't = {t}')
    ax.plot(grid.p,np.maximum(0,c.trade_value(grid.p,0)),'--',color='black',label='Immediate stop, t=0'); ax.set(xlabel='Belief p',ylabel='Expected net payoff',title='Value of flexibility'); ax.legend(); save(fig,output/'value_function.png')
    # Compare approximate grid with exact DP at off-grid priors.
    conv=[]
    for p in [.12345,.31117,.49321,.60123,.81234]:
        exact=ExactSolver(binary_model(c,s,p,[.56,.69,.86])).value()
        for k in [101,501,2001,8001]:
            val=float(GridSolver(c,s,[.56,.69,.86],k).value(p)); conv.append(dict(prior=p,grid_points=k,exact=exact,approximate=val,absolute_error=abs(val-exact)))
    pd.DataFrame(conv).to_csv(output/'grid_convergence.csv',index=False)
    # Hold cheap/free sources fixed, sweep premium cost & accuracy.
    sweep=[]; costs=np.linspace(0,20,41); acc=np.linspace(.5,.99,50); actions=np.zeros((len(acc),len(costs))); values=actions.copy()
    for i,a in enumerate(acc):
        for j,cost in enumerate(costs):
            g=GridSolver(c,(*s[:2],replace(s[2],cost=float(cost))),[.56,.69,a],1001)
            idx=600; action=int(g.actions[0,idx]); val=float(g.values[0,idx]); actions[i,j]=action+2; values[i,j]=val
            sweep.append(dict(premium_accuracy=a,premium_cost=cost,root_action=m.action_name(action),value=val))
    pd.DataFrame(sweep).to_csv(output/'premium_sweep.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,4.6)); im=ax.imshow(actions,origin='lower',aspect='auto',extent=(costs[0]-.25,costs[-1]+.25,acc[0]-.005,acc[-1]+.005),cmap=cmap,norm=norm,interpolation='nearest'); bar=fig.colorbar(im,ax=ax,ticks=range(5)); bar.ax.set_yticklabels(NAMES); ax.set(xlabel='Premium signal cost',ylabel='Premium signal accuracy',title='When is premium information worth buying? (p=0.60)'); save(fig,output/'premium_phase.png')
    # Control marginal accuracy: common and private bits both 75% accurate.
    # Conditional correlation of repeated observed bits is copying_weight squared.
    corr=[]; source=(Source('signal',2,.08),)
    for r in np.linspace(0,1,21):
        true=binary_model(c,source,.55,[.75],correlation=r,common_accuracy=.75)
        naive=ExactSolver(binary_model(c,source,.55,[.75])); correct=ExactSolver(true)
        corr.append(dict(copy_weight=r,conditional_correlation=r*r,correct=correct.value(),assume_iid=evaluate(true,naive.action),immediate=max(0,c.trade_value(.55,0))))
    corr=pd.DataFrame(corr); corr.to_csv(output/'correlation.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,4)); ax.plot(corr.conditional_correlation,corr.correct,label='Correlation-aware optimum'); ax.plot(corr.conditional_correlation,corr.assume_iid,'--',label='IID-assuming policy'); ax.plot(corr.conditional_correlation,corr.immediate,':',label='Immediate'); ax.set(xlabel='Conditional correlation between repeated signals',ylabel='Expected net payoff',title='Correlated evidence at fixed marginal accuracy'); ax.legend(); save(fig,output/'correlation.png')
    # Accuracy versus decision time: exact metrics, no simulation noise.
    timing=[]
    for a in np.linspace(.50,.99,50):
        true=binary_model(c,s,.60,[.56,.69,float(a)]); sol=ExactSolver(true)
        timing.append(dict(premium_accuracy=a,action=true.action_name(sol.action(true.root)),**exact_metrics(true,sol.action)))
    timing=pd.DataFrame(timing); timing.to_csv(output/'accuracy_timing.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,4)); ax.plot(timing.premium_accuracy,timing.decision_time,label='Mean elapsed steps',color='#215c91'); ax.set(xlabel='Premium signal accuracy',ylabel='Mean elapsed steps',title='Accuracy changes both source choice and decision time'); ax2=ax.twinx(); ax2.plot(timing.premium_accuracy,timing.value,color='#c67d25',label='Optimal value'); ax2.set_ylabel('Expected net payoff',color='#c67d25'); ax.legend(loc='upper left'); ax2.legend(loc='lower right'); save(fig,output/'accuracy_timing.png')
    # Misspecified prior and signal accuracy; no refitting to true scenario.
    errors=[]; priors=np.linspace(.35,.8,19); accuracy=np.linspace(.55,.95,17); regret=np.zeros((len(accuracy),len(priors)))
    for i,a in enumerate(accuracy):
        for j,p in enumerate(priors):
            true=binary_model(c,s,float(p),[.56,.69,float(a)])
            val=evaluate(true,opt.action); oracle=ExactSolver(true).value(); regret[i,j]=max(0,oracle-val)
            errors.append(dict(true_prior=p,true_premium_accuracy=a,nominal_policy=val,oracle=oracle,regret=oracle-val))
    pd.DataFrame(errors).to_csv(output/'misspecification.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,4.5)); im=ax.imshow(regret,origin='lower',aspect='auto',extent=(priors[0],priors[-1],accuracy[0],accuracy[-1]),cmap='magma'); fig.colorbar(im,ax=ax,label='Expected regret'); ax.set(xlabel='True initial probability',ylabel='True premium accuracy',title='Regret from a misspecified nominal model'); save(fig,output/'misspecification.png')
    # Expiration and delays: exact values from a single source, fixed wait can be worse than immediate.
    delays=[]
    for h in np.linspace(0,.6,25):
        for a in [.55,.70,.85,.95]:
            ss=(Source('signal',5,float(h)),); true=binary_model(c,ss,.60,[a]); solver=ExactSolver(true)
            delays.append(dict(hazard=h,accuracy=a,optimal=solver.value(),forced_one=evaluate(true,fixed_wait(true,1,0)),immediate=max(0,c.trade_value(.6,0)),action=true.action_name(solver.action(true.root))))
    delays=pd.DataFrame(delays); delays.to_csv(output/'delay_cost.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,4.2));
    for a,d in delays.groupby('accuracy'): ax.plot(d.hazard,d.optimal,label=f'Optimal, q={a:.2f}'); ax.plot(d.hazard,d.forced_one,'--',alpha=.55,color=ax.lines[-1].get_color())
    ax.axhline(max(0,c.trade_value(.6,0)),color='black',linestyle=':',label='Immediate'); ax.set(xlabel='Expiration probability per acquisition',ylabel='Expected net payoff',title='Expiration risk can make forced information costly'); ax.legend(fontsize=8,ncol=2); save(fig,output/'delay_cost.png')
    # Explicit, unambiguous exact benchmarks.
    fig,ax=plt.subplots(figsize=(9,4.4)); pivot=table.pivot(index='scenario',columns='strategy',values='exact_value').loc[list(scenarios),list(policies)]; pivot.plot.bar(ax=ax,width=.8); ax.set(ylabel='Expected net payoff',xlabel='',title='Policies under nominal and shifted data-generating models'); ax.tick_params(axis='x',rotation=15); ax.legend(fontsize=8,ncol=3); save(fig,output/'strategy_comparison.png')
    return table,cert

def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--output',default='results'); parser.add_argument('--episodes',type=int,default=40000); parser.add_argument('--seed',type=int,default=20261205); args=parser.parse_args()
    table,cert=run(args.output,args.episodes,args.seed)
    print(table[['scenario','strategy','exact_value','mean','ci_low','ci_high']].round(3).to_string(index=False)); print(json.dumps(cert,indent=2))
if __name__=='__main__': main()
