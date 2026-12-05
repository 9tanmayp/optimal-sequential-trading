"""Closed-form one-step value of a symmetric binary signal."""
from dataclasses import dataclass
from .model import Contract, Source

@dataclass(frozen=True)
class OneStep:
    immediate: float
    signal_value: float
    information_value_without_delay_or_cost: float
    probability_positive: float
    posterior_positive: float | None
    posterior_negative: float | None
    optimal_action: str

def one_step(contract: Contract, source: Source, p: float, accuracy: float) -> OneStep:
    """Spend cost first; if the opportunity survives, observe and stop.
    Uses joint probability contributions rather than dividing by P(signal),
    so zero-probability branches do not cause numerical issues.
    """
    if contract.horizon<1 or not 0<=p<=1 or not .5<=accuracy<=1:
        raise ValueError('Require H>=1, p in [0,1], accuracy in [.5,1]')
    a=accuracy; q=p*a+(1-p)*(1-a)
    immediate=max(0.,contract.trade_value(p,0))
    def gross(t):
        u=contract.win(t); d=contract.lose
        return max(0.,p*a*u+(1-p)*(1-a)*d)+max(0.,p*(1-a)*u+(1-p)*a*d)
    value=-source.cost+(1-source.hazard)*gross(1)
    return OneStep(immediate,value,gross(0)-immediate,q,p*a/q if q>0 else None,p*(1-a)/(1-q) if q<1 else None,'acquire' if value>immediate else ('trade' if immediate>0 else 'abstain'))
