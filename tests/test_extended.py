import numpy as np
import pytest
from sequential_trading import Contract, Source, binary_model, ExactSolver
from sequential_trading.extended import comparison, survival_policy, survival_experiment
from sequential_trading.experiments import configuration


def test_competitive_baselines():
    _,_,m,_=configuration()
    r=comparison(m)
    assert r['optimal']==pytest.approx(29.323478171481497)
    assert r['fixed']>=29.16
    assert r['threshold']>=29.16
    assert r['best_simple']<=r['optimal']+1e-9


def test_independent_history_tree_enumeration():
    # Enumerate every deterministic action tree, including choices at both
    # positive and negative branches. No posterior or count-state DP is used.
    c=Contract(horizon=2)
    s=(Source('a',2,.08),Source('b',8,.12))
    m=binary_model(c,s,.57,[.69,.86],correlation=.4)
    def trees(t):
        result=[np.zeros(len(m.prior)),np.where(m.success,c.win(t),c.lose)]
        if t<c.horizon:
            sub=trees(t+1)
            for j,source in enumerate(s):
                ell=m.positive[:,j]
                for plus in sub:
                    for minus in sub:
                        result.append(-source.cost+(1-source.hazard)*(ell*plus+(1-ell)*minus))
        return result
    assert max(float(m.prior@v) for v in trees(0))==pytest.approx(ExactSolver(m).value())


def test_independent_hazard_reduces_to_original():
    c=Contract(horizon=3)
    s=Source('s',3,.15)
    _,value=survival_policy(.55,(.32,.68),(.15,.15),c,3.)
    assert value==pytest.approx(ExactSolver(binary_model(c,(s,),.55,[.68])).value())


def test_survival_train_test_reproducibility():
    r=survival_experiment()
    assert r==survival_experiment()
    assert r['train_n']==20000 and r['test_n']==40000
    assert r['hazard_estimates'][0]>r['hazard_estimates'][1]
