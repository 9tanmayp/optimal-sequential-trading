# Mathematical formulation

## 1. Contract, timing and utility

A binary latent outcome ($Y=0$ or $Y=1$) is drawn at the beginning of each opportunity. At time $t=0,\ldots,H$ an alive trader can stop and trade, stop and abstain, or choose an information source (if $t<H$). A trade settles the decision for net payoff $u_t=Gd^t-f$ when $Y=1$, and $v=-L-f$ when $Y=0$. Abstention pays zero. A source $j$ costs $c_j\ge0$, advances time by one step, and destroys the opportunity with probability $h_j$. The information cost is sunk whether or not the opportunity survives. If alive, the trader observes a binary signal and can choose again. The trader cannot trade after expiration.

The objective is to maximize expected total net payoff, including all incurred acquisition and execution costs. This is risk-neutral expected utility, not Sharpe-ratio maximization. No information is obtained for free at time zero beyond the prior. “Wait” is a zero-monetary-cost source with a weak signal and nonzero hazard. Purchase is an action class with several sources. A non-informative waiting action can be represented by accuracy 0.5.

The immediate trade payoff is

```math
g_t(p)=p u_t+(1-p)v=p(Gd^t+L)-(L+f).
```

For positive $Gd^t+L$, trade is weakly preferable to abstention when $p\ge (L+f)/(Gd^t+L)$; the threshold may exceed one if fees outweigh the gain. At zero denominator use the direct payoff instead. The option to abstain is always available, so optimal value from the current decision is nonnegative. Realized net payoff can nevertheless be negative, including sunk acquisition costs.

## 2. One-step information acquisition

Suppose a symmetric binary signal $S$ has $\Pr(S=+\mid Y=1)=\Pr(S=-\mid Y=0)=a$. Let $p$ be the initial prior and $q=pa+(1-p)(1-a)$. Bayes' rule gives

```math
p^+=\frac{pa}{q},\qquad p^-=\frac{p(1-a)}{1-q}.
```

Without dividing by possibly zero observation probabilities, the expected payoff from acquiring and stopping after one step is

```math
A(p,a)=-c+(1-h)[\max(0,pa u_1+(1-p)(1-a)v)+\max(0,p(1-a)u_1+(1-p)a v)].
```

This expression compares to $\max(0,g_0(p))$. For the user-defined example with $p=.60,a=.80,G=L=100,f=0,d=1,c=5,h=.19$, $q=.56$, $p^+=6/7$ and $p^-=3/11$. The positive-signal branch contributes $0.48\cdot100-0.08\cdot100=40$ and the negative-signal branch contributes zero because abstention dominates trading. Consequently $A=-5+0.81\cdot40=27.40>20$.

### Why free information cannot hurt

Let $U(p)=\max(0,g_t(p))$. It is convex as the maximum of two affine functions. The posterior is a martingale: $\mathbb{E}[p'\mid p]=p$. Thus Jensen's inequality implies $\mathbb{E}[U(p')\mid p]\ge U(p)$. Equivalently, a decision-maker can ignore the information and execute the same action. In Blackwell's decision-theoretic ordering, a more informative experiment weakly improves optimal expected utility when actions, timing and costs are held fixed.

This does **not** imply that forced acquisition is beneficial when cost, decay or expiration differs. Under the assumed model, optional acquisition cannot reduce the optimum because stopping remains feasible. Under a misspecified model, the implemented policy may perform worse under the true distribution than a simpler policy. These distinctions are tested separately.

## 3. Bayesian recursion for independent signals

With a known accuracy vector $a_j$, the scalar belief $p$ and time $t$ are sufficient. Put $q_j=pa_j+(1-p)(1-a_j)$. The continuation value is

```math
C_{t,j}(p)=-c_j+(1-h_j)\big[q_jV_{t+1}(p_j^+)+(1-q_j)V_{t+1}(p_j^-)\big].
```

Terminal condition: $V_H(p)=\max(0,g_H(p))$.

Bellman equation:

```math
V_t(p)=\max(0,g_t(p),C_{t,1}(p),\ldots,C_{t,J}(p)).
```

Backward induction is valid because the state at time $t+1$ summarizes the future likelihood of all possible observations and the remaining actions; all costs already incurred are sunk. A maximizing action at every state defines an optimal policy. Ties are resolved by preferring abstention, then trade, then the earliest source in the declared order (up to floating-point tolerance in the exact solver).

The belief-grid algorithm tabulates $V_t$ on a uniform grid including 0 and 1 and uses linear interpolation for off-grid posterior values. The output is approximate. No grid policy is used to claim exact nominal performance. The grid is validated against the separate count-state solver at multiple off-grid priors and resolutions.

## 4. Stopping boundaries: a sufficient-condition result

For the scalar model fix the likelihoods and all contract/source parameters. A deterministic history-dependent policy has expected value affine in the initial belief $p$, since its conditional expected payoffs under $Y=0,1$ are fixed. The optimum over finitely many possible deterministic policies is a convex, piecewise-linear function (the finite-horizon POMDP argument). Randomization is unnecessary for a fixed Bayesian prior.

Since abstention is feasible, $V_t(p)\ge0$. At $p=0$, all trade payoffs are nonpositive and acquisition costs are nonnegative, so $V_t(0)=0$. Convexity and nonnegativity imply that the set of beliefs satisfying $V_t(p)=0$ is a closed interval containing 0 (possibly degenerate, possibly the whole domain).

Likewise, $V_t(p)-g_t(p)$ is nonnegative and convex. If $g_t(1)\ge0$, no acquisition can improve on immediate trading at $p=1$: the outcome is already known, the winning payoff cannot increase with time, expiration can only destroy a nonnegative payoff, and information costs are nonnegative. Therefore $V_t(1)=g_t(1)$ and the set of beliefs satisfying $V_t(p)=g_t(p)$ is a closed interval containing 1. If winning payoff is negative, trade may have no optimal region. Boundaries can coincide or involve ties.

Under the nondegenerate case of positive winning and negative losing payoffs, the strict continuation region between the outer stopping regions is an interval (or empty). This does **not** prove that the optimal source varies monotonically within that interval; multiple source switches or re-entrant source regions can occur. The numerical policy map exhibits such a case at $t=3$. The theorem also does not say that the boundaries vary monotonically with remaining time in arbitrary contract specifications.

If the hidden model includes reliability or persistent dependence, $p$ alone need not be sufficient: two histories with the same marginal outcome probability can have different distributions of future signal quality. The scalar two-threshold result is not automatically a global threshold result for that multidimensional problem.

## 5. Joint latent-state model and exact solver

To model persistent dependence, draw a common bit $C$ which matches $Y$ with probability $\kappa$. For each source observation, independently conditional on $(Y,C)$, copy $C$ with probability $r$ or draw a private binary signal with accuracy $a_j$ otherwise. Write

```math
\ell_j(y,c)=\Pr(S_j=+\mid y,c)=r c+(1-r)[ya_j+(1-y)(1-a_j)].
```

The copying probability $r$ is **not generally a correlation coefficient**. In the controlled experiment with equal private and common accuracy $a_j=\kappa=.75$, the marginal signal accuracy stays at .75, while the conditional correlation of two observations given $Y$ is $r^2$. This follows from the law of total covariance: conditional covariance is $r^2\mathrm{Var}(C\mid Y)$, and each binary signal has variance $.75(1-.75)$ given $Y$.

For uncertain reliability, include a static scenario index $M$ in the latent state $K=(Y,C,M)$. The scenario changes the prior and/or likelihood matrix and is drawn once per episode. Let $b_k$ be the posterior mass on state $k$. The generalized update is

```math
q_j=\sum_k b_k\ell_{kj},\quad b_k^+=b_k\ell_{kj}/q_j,\quad b_k^-=b_k(1-\ell_{kj})/(1-q_j).
```

The payoff uses $p=\sum_k b_kY_k$ and the Bellman recursion replaces scalar posteriors with these belief vectors. A model-aware policy learns about both the outcome and the reliability regime through the same observations.

Conditional on $K$, observations are independent. If the history contains $n_j^+$ and $n_j^-$ observations from each source, the unnormalized posterior is

```math
w_k=b_k^0\prod_{j=1}^J\ell_{kj}^{n_j^+}(1-\ell_{kj})^{n_j^-}.
```

The order of observations does not matter to the likelihood; neither does adaptive selection of actions, because conditional on the observed history and the policy's independent randomization, choosing a source contributes no extra latent-state likelihood. Survival is independent of the latent state by assumption. Time equals the sum of all counts, so the count vector is a sufficient statistic. Costs need not be stored in the state since the criterion is risk-neutral and past costs are sunk.

`ExactSolver` memoizes the optimal value and action for each reachable count vector, computing Bayes updates directly from the prior. The maximum number of distinct count vectors with total count at most $H$ is $\binom{H+2J}{2J}$. For $H=5,J=3$ there are at most 462 states. With $K$ latent hypotheses, computing a belief costs $O(KJ)$; the solver enumerates $J$ continuation actions per state. It is exact in the finite model up to floating-point arithmetic, unlike the grid approximation. It is not designed for very long horizons, where count-state growth and likelihood underflow can matter; log-space likelihoods or approximate POMDP methods would be natural extensions.

## 6. Robust minimax optimal stopping

The ambiguity set is a finite collection of static data-generating models $m=1,\ldots,M$ sharing action costs, hazards and contract terms. Nature selects one scenario before the episode. The trader does not observe it and may use a policy randomized at the start of the episode. For each deterministic history policy $\pi$, define $A_{m\pi}=\mathbb{E}_m[R(\pi)]$ using exact policy evaluation.

The robust objective is

```math
\max_{x\in\Delta(\Pi)}\min_m\sum_{\pi}x_\pi A_{m\pi}.
```

Over a current finite policy set $P$, solve the restricted master LP:

```math
\max_{x,z} z\quad\mathrm{s.t.}\quad A_Px\ge z\mathbf{1},\quad\mathbf{1}^\top x=1,\quad x\ge0.
```

Its value $L$ is a feasible lower bound for the full game. The dual yields scenario weights $w\in\Delta_M$. Against those weights, a Bayes-optimal policy solves

```math
U=\max_\pi\sum_m w_m A_{m\pi}.
```

This is exactly the joint latent model in Section 5 with scenario prior $w$. Because $\min_m v_m\le w^\top v$ for any payoff vector, $U$ is an upper bound for the full minimax game. If $U-L$ exceeds tolerance, append the best-response policy and its exact scenario payoff vector to the master LP and repeat. If the gap closes, the mixture is certified optimal to that tolerance. A finite policy space and exact arithmetic support this column-generation argument; implementation reports a numerical bound rather than claiming exact rational arithmetic.

This is a static-scenario robust problem, not an adversary that can switch likelihoods arbitrarily each period. The ambiguity set is a modeling choice, not a statistical confidence set calibrated to market data. A robust policy may give up nominal expected utility to improve worst-case utility. Equal-weight Bayesian model averaging is included separately to distinguish expected-performance optimization from maximin optimization.

## 7. Relation to classical sequential testing

Wald's sequential probability ratio test compares accumulated log-likelihood ratios with two boundaries for a pair of simple hypotheses. A fixed-source, fixed-confidence continuation rule is therefore a natural benchmark: posterior odds equal prior odds multiplied by the likelihood ratio. The present model differs because it has a finite horizon, multiple acquisition actions, monetary costs, expiration and an asymmetric trade-versus-abstain payoff. Classical SPRT optimality for expected sample size subject to error constraints does not automatically imply optimality for this objective. Arrow, Blackwell and Girshick's Bayesian and minimax sequential decision framework is closer to our payoff-based objective.

## 8. Informative opportunity survival

The extension uses a single information source and an outcome-dependent expiration probability. Let a_y be the positive-signal probability and h_y the expiration probability conditional on outcome y. Conditional on the outcome, survival and the signal are independent in each period, and periods are independent. If the opportunity survives t intervals and k of those signals are positive, the posterior is obtained by normalizing the two likelihood weights:

```math
w_1=p_0(1-h_1)^t a_1^k(1-a_1)^{t-k}
```

```math
w_0=(1-p_0)(1-h_0)^t a_0^k(1-a_0)^{t-k}
```

The current belief is $p=w_1/(w_0+w_1)$. The joint probability of survival and a positive signal is $q_+=p(1-h_1)a_1+(1-p)(1-h_0)a_0$; the analogous negative branch replaces each a by one minus a. The continuation value is acquisition cost subtracted from the probability-weighted values of the two surviving branches; the expired branch pays no additional payoff. This avoids treating the continued availability of a quote as uninformative. The implementation uses synthetic labeled training tapes to estimate the signal likelihoods and hazards and independent test tapes to evaluate realized payoffs. It is not a calibrated limit-order-book model.

## References and attribution

- Abraham Wald (1945), “Sequential Tests of Statistical Hypotheses,” *Annals of Mathematical Statistics*, 16(2), 117–186. [DOI](https://doi.org/10.1214/aoms/1177731118).
- Kenneth J. Arrow, David Blackwell and M. A. Girshick (1949), “Bayes and Minimax Solutions of Sequential Decision Problems,” *Econometrica*, 17(3/4), 213–244. [DOI](https://doi.org/10.2307/1905525).

- David Blackwell (1953), “Equivalent Comparisons of Experiments,” *Annals of Mathematical Statistics*, 24(2), 265–272. [DOI](https://doi.org/10.1214/aoms/1177729032). Information ordering and decision value.
- Richard D. Smallwood and Edward J. Sondik (1973), “The Optimal Control of Partially Observable Markov Processes over a Finite Horizon,” *Operations Research*, 21(5), 1071–1088. [DOI](https://doi.org/10.1287/opre.21.5.1071). Finite-horizon belief-state dynamic programming and piecewise-linear convex values.

The derivations specialize these standard concepts to the synthetic model in this repository. No claim is made to originate Bayes' rule, Bellman recursion, the POMDP convexity result or LP duality.
