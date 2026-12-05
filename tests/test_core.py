import numpy as np
import pytest
from sequential_trading import *
from sequential_trading.model import TRADE,ABSTAIN,child
from sequential_trading.simulation import simulate,summarize

def test_user_example():
    c=Contract(1,100,100,0,1); s=(Source('signal',5,.19),); m=binary_model(c,s,.60,[.8]); sol=ExactSolver(m)
    assert c.trade_value(.6,0)==pytest.approx(20)
    assert sol.value()==pytest.approx(27.4)
    assert sol.action(m.root)==0
    assert m.belief((1,0))==pytest.approx(6/7)
    assert m.belief((0,1))==pytest.approx(3/11)

def test_zero_horizon_and_perfect_signal():
    c=Contract(0,100,80,2,1); s=(Source('signal',0,0),)
    assert ExactSolver(binary_model(c,s,.7,[1])).value()==pytest.approx(44)
    c=Contract(1,100,100,0,1)
    assert ExactSolver(binary_model(c,s,.6,[1])).value()==pytest.approx(60)

def test_free_information_and_uninformative_costly_signal():
    c=Contract(3,100,100,0,1); s=(Source('signal',0,0),)
    for p in np.linspace(0,1,11):
        v=[ExactSolver(binary_model(c,s,p,[a])).value() for a in [.5,.65,.8,1]]
        assert np.all(np.diff(v)>=-1e-10)
        assert v[0]==pytest.approx(max(0,c.trade_value(p,0)))
    m=binary_model(c,(Source('signal',3,.2),),.6,[.5]); assert ExactSolver(m).action(m.root)==TRADE

def test_hazard_and_cost_timing():
    c=Contract(1,100,100,0,1); m=binary_model(c,(Source('signal',5,1),),.6,[1]); assert evaluate(m,fixed_wait(m,1,0))==-5
    d=simulate(m,fixed_wait(m,1,0),100,1); assert np.all(d['pnl']==-5) and np.all(d['expired']) and np.all(d['time']==1)

def test_grid_matches_exact_and_is_convex():
    c=Contract(4); s=(Source('wait',0,.05),Source('premium',7,.1)); a=[.55,.82]; g=GridSolver(c,s,a,4001)
    for p in [.01,.23,.5,.61,.89,.999]:
        assert g.value(p)==pytest.approx(ExactSolver(binary_model(c,s,p,a)).value(),abs=.025)
    assert np.min(np.diff(g.values,2,axis=1))>-1e-9
    for t in range(c.horizon+1):
        assert np.all(g.values[t]>=np.maximum(0,c.trade_value(g.p,t))-1e-10)

def test_repeated_perfectly_correlated_signal_is_not_new_evidence():
    c=Contract(4); s=(Source('signal',2,0),); m=binary_model(c,s,.6,[.75],correlation=1,common_accuracy=.75)
    assert m.belief((1,0))==pytest.approx(m.belief((4,0)))
    assert m.posterior((1,1)) is None
    assert ExactSolver(m).action((1,1))==ABSTAIN

def test_posterior_martingale():
    m=binary_model(Contract(),(Source('a',1,.1),),.61,[.75],correlation=.4)
    b=m.posterior(m.root); q=b@m.positive[:,0]
    assert q*m.belief(child(m.root,0,True))+(1-q)*m.belief(child(m.root,0,False))==pytest.approx(.61)

def test_policy_evaluation_monte_carlo():
    c=Contract(4); s=(Source('cheap',3,.1),Source('premium',8,.2)); m=binary_model(c,s,.57,[.7,.85],correlation=.3); opt=ExactSolver(m)
    assert evaluate(m,opt.action)==pytest.approx(opt.value())
    d=simulate(m,opt.action,40000,123); stats=summarize(d)
    assert abs(stats['mean']-opt.value())<=4*stats['se']
    assert np.array_equal(d['pnl'],simulate(m,opt.action,40000,123)['pnl'])
    assert np.all(~(d['traded']&d['expired']))

def test_robust_certificate_and_dominance():
    c=Contract(3); s=(Source('a',2,.1),Source('b',8,.1)); models=[binary_model(c,s,p,a) for p,a in [(.65,[.6,.7]),(.48,[.73,.9]),(.57,[.62,.8])]]
    r=solve_minimax(models); assert r.gap<1e-7
    assert np.isclose(sum(r.probabilities),1)
    assert r.lower_bound==pytest.approx(min(r.scenario_values))
    assert r.upper_bound<=min(ExactSolver(m).value() for m in models)+1e-7
    for model in models:
        pol=ExactSolver(model); assert r.lower_bound>=min(evaluate(m,pol.action) for m in models)-1e-7

def test_robust_single_scenario():
    m=binary_model(Contract(2),(Source('a',2,.1),),.57,[.8]); r=solve_minimax([m]); assert r.lower_bound==pytest.approx(ExactSolver(m).value())

def test_input_validation():
    with pytest.raises(ValueError): Contract(horizon=-1)
    with pytest.raises(ValueError): Source('bad',1,1.1)
    with pytest.raises(ValueError): binary_model(Contract(),(Source('a',1,0),),1.2,[.7])


def test_exact_metrics_and_simulation_agree():
    from sequential_trading.solver import exact_metrics
    c=Contract(3); m=binary_model(c,(Source('signal',2,.15),),.58,[.77]); opt=ExactSolver(m)
    stats=exact_metrics(m,opt.action); sample=summarize(simulate(m,opt.action,100000,85))
    assert stats['value']==pytest.approx(opt.value())
    for k in ['info_spend','decision_time','trade_rate','expiration_rate','missed_success_rate']:
        assert stats[k]==pytest.approx(sample[k],abs=.025)

def test_closed_form_and_exhaustive_one_step_policies():
    from itertools import product
    from sequential_trading.one_step import one_step
    c=Contract(1,120,75,2,.92); s=(Source('signal',4,.13),)
    for p,a in product([0,.27,.54,.8,1],[.5,.71,1]):
        m=binary_model(c,s,p,[a]); r=one_step(c,s[0],p,a); values=[0,c.trade_value(p,0)]
        for plus,minus in product([TRADE,ABSTAIN],repeat=2):
            values.append(evaluate(m,lambda st: 0 if sum(st)==0 else plus if st[0] else minus))
        assert max(values)==pytest.approx(ExactSolver(m).value())
        assert max(r.immediate,r.signal_value)==pytest.approx(max(values))
        assert r.information_value_without_delay_or_cost>=-1e-10
