# PyCIB Documentation and Mathematical Foundations

## 1. Practical introduction

This section is a thematic guide for researchers and practitioners who are not yet familiar with the options provided by the package. Definitions, mathematics, and parameters follow in later sections.

### 1.1 Workshop inputs

A CIB workshop typically produces:

- **Descriptors** (factors) and a small set of discrete, named **states** per descriptor.
- **Influence judgements** between descriptor states, converted to bounded scores (commonly \(-3\) to \(+3\); positive = promoting, negative = hindering).
- **Confidence codes** (optional, 1–5) per judgement, treated as uncertainty about that score.
- Optionally: a **baseline scenario**, **domain rules** (infeasible or enforced combinations), and a **period grid** for time-based work.

### 1.2 Choosing an approach

| Question | Approach | Section |
|---|---|---|
| A small set of workshop-consistent futures | Deterministic CIB | 3.1 |
| The complete consistent-scenario set (when feasible) | Exact or pruned enumeration | 5.1 |
| Relative importance of attractors as frequencies | Monte Carlo attractor analysis | 5.1 |
| Robustness to uncertain judgements | Confidence-coded sampling, structural shocks | 3.2–3.4 |
| A storyline across time | Dynamic multi-period simulation | 3.5–3.8 |
| A compact pathway map for communication | Branching pathway graphs | 3.9 |
| Known infeasible combinations must be enforced | Domain feasibility constraints | 5.2 |
| Descriptors with many states | Model reduction (state binning) | 5.3 |
| Structural interpretation | Network analysis | 3.10 |
| Which perturbations cause transitions | Transformation matrices | 3.12 |
| An explicit joint probability model over a reduced factor set | `cib.prob` | 4 |

### 1.3 Option summaries

- **Deterministic CIB**: workshop mean judgements are fixed; outputs are consistent scenarios and one attractor (fixed point or cycle) per initial scenario. Examples: `example_1_basic_cib.py`, `example_cycle_detection.py`.
- **Exact and pruned enumeration**: the complete consistent-scenario set with completeness diagnostics; optional domain rules. Examples: `example_enumeration_c10.py`, `example_solver_modes.py`.
- **Monte Carlo attractor analysis**: sampled initial scenarios are iterated to attractors; outputs are attractor counts and weights with completion diagnostics. Weights are normalised over completed runs (`counts / n_completed`); requested-run-normalised frequencies and timeout counts are in diagnostics. A completion threshold (`min_completion_fraction=0.995`) is enabled by default. Examples: `example_solver_modes.py`, `example_solver_modes_c10.py`.
- **Dynamic multi-period pathways**: realised pathways per run from an initial scenario across a period grid, with optional uncertainty, shocks, threshold rules, and cyclic descriptors; aggregated to per-period state frequencies and quantiles. Examples: `example_dynamic_cib_c10.py`, `example_dynamic_cib_c15_rare_events.py`, `dynamic_cib.ipynb`.
- **Disequilibrium extensions** (`DynamicCIB.simulate_path_extended`): see 1.4.
- **Branching pathway summaries**: a per-period graph of scenarios (typically attractors) with weighted transitions and ranked top pathways. Example: `dynamic_cib.ipynb`.
- **Domain feasibility constraints**: forbidden pairs, implications, and allowed-state restrictions applied as admissibility rules, separate from CIB consistency. Examples: `example_enumeration_c10.py`, `example_solver_modes_c10.py`.
- **Model reduction**: many original states binned into fewer categories before solver execution; outputs are reported in reduced categories. Example: `example_state_binning.py`.
- **Network analysis**: an impact network over descriptors (structural) and a scenario similarity network over an ensemble at a fixed period (empirical). Examples: `example_1_basic_cib.py`, `dynamic_cib.ipynb`.
- **Transformation matrices**: which perturbation classes move the system between reference scenarios. Example: `example_transformation_matrix.py`.
- **Joint-distribution probabilistic CIA** (`cib.prob`): an explicit \(P(x)\) fitted from marginal probabilities and multipliers over a reduced factor set. Examples: `example_probabilistic_cia_*.py`.

### 1.4 Disequilibrium extensions and output semantics

`DynamicCIB.simulate_path_extended(...)` returns an `ExtendedTransformationPathway` (realised scenarios, optional equilibrium scenarios, per-period disequilibrium metrics, active regimes and matrices, transition events, optional memory states and structural-consistency diagnostics). Three modes are provided:

- `extension_mode="transient"`: inconsistent realised states are valid analytical objects, reported with margins, brink descriptors, distance to the consistent set, attractor proximity, and time to first entry into the consistent set.
- `extension_mode="regime"`: each period carries a named active regime and an explicit active-matrix provenance record.
- `extension_mode="path_dependent"`: transitions may depend on memory state, adaptive matrix updates, and structural-consistency checks.

Three outputs are to be kept distinct in reporting:

- **Realised**: the scenario returned by the configured dynamic run.
- **Equilibrium**: the CIB-consistent relaxation under the *active period matrix* (never against a timeless baseline CIM).
- **Structural consistency**: whether regime, memory state, and lock-in flags remain coherent with the realised path history (for example, a persisting versus newly binding lock, or cycle-phase continuity).

`ActiveMatrixState.provenance_labels` records the source of each period matrix: `regime:<name>`, `threshold_regime_transition:<rule>`, `threshold_regime_reaffirmation:<rule>`, and `threshold_modifier:<rule>`. A `ThresholdRule` acts either as a temporary in-regime modifier (`modifier=...`, reported as a `threshold_activation` event) or as a regime switch (`target_regime=...`, reported as `regime_transition` with `source="threshold_rule"`). Modifier callables receive a clone of the active matrix (copy-on-write); event metadata records `modifier_returned_distinct_object`.

Examples: `example_disequilibrium_transient.py`, `example_disequilibrium_regime.py`, `example_disequilibrium_path_dependent.py`.

**Citation.** Use of the disequilibrium extensions requires citation of Ross (2027), *From transient shocks to unexpected outcomes: Disruptive drivers in scenario pathways*, Technological Forecasting and Social Change, 234, 124893, https://doi.org/10.1016/j.techfore.2026.124893, in addition to PyCIB.

### 1.5 Interpretation pitfalls

- **Two meanings of probability.** Simulation-first CIB yields empirical frequencies (reported as *ensemble shares*); `cib.prob` yields an explicit fitted distribution (reported as *probabilities*). They are not interchangeable and `cib.prob` outputs are not "probabilities of CIB attractors" unless parameterised as such.
- **Sampling and pruning.** Branching summaries drop low-weight branches for readability; Monte Carlo ensembles do not. Differences are expected under finite sampling.
- **Domain rules are not judgements.** Feasibility constraints are exclusions, not influence strengths.
- **Reduction changes vocabulary.** Binned outputs are reduced categories, not the original states.

## 2. Core definitions

Abbreviations: Cross-Impact Balance (CIB), Cross-Impact Analysis (CIA), Cross-Impact Matrix (CIM).

### 2.1 Impact scores and balances

For a scenario \(z = [z_1,\dots,z_N]\), the impact score of target descriptor \(j\) in state \(l\) is

\[
\theta_{j,l}(z) = \sum_{i \ne j} C_{i\to j}(z_i, l),
\]

where \(C_{i\to j}(k,l)\) is the impact of source descriptor \(i\) in state \(k\) on target \(j\) in state \(l\). The impact balance of \(j\) is the vector \((\theta_{j,1},\dots,\theta_{j,s_j})\).

### 2.2 Consistency principle

A scenario is consistent if, for every descriptor \(j\), the chosen state attains the maximum (ties allowed):

\[
\theta_{j,z_j}(z) \ge \theta_{j,l}(z)\quad \forall l.
\]

### 2.3 Consistency margin and near misses

With best alternative \(l^* = \arg\max_{l\ne z_j}\theta_{j,l}(z)\), the per-descriptor margin-to-switching is \(m_j(z) = \theta_{j,z_j}(z) - \theta_{j,l^*}(z)\) and the scenario margin is \(m(z) = \min_j m_j(z)\). Positive values mean strict preference, 0 a tie, negative inconsistency. A *near miss* is \(m(z) \le \varepsilon\) for a small threshold (for example 0.25); the near-miss rate is the fraction of a scenario set satisfying it.

### 2.4 Succession and cycles

Succession operators iterate a scenario towards an attractor. `SuccessionOperator.find_attractor()` keeps a visited set; when a successor repeats, the cycle from its first occurrence is returned with `AttractorResult.is_cycle=True`. The cycle list holds the distinct periodic states only (the closing repeat is excluded, so random selection from a cycle is unbiased).

- Deterministic succession: the first cycle element is the representative attractor.
- Stochastic succession: `tie_break` in `DynamicCIB.simulate_path()` selects `"deterministic_first"` or `"random"` (seeded).
- Branching: the first cycle element is the node. When regime or memory state affects transitions, node identity includes scenario, regime residence, memory state, and retained history signature (`history_horizon` limits the retained prefix); `BranchingResult.approximation_contract` records the sampled-approximation contract and `memory_states_by_period`, `regime_states_by_period`, and `history_signatures_by_period` must be read alongside `scenarios_by_period`.

Cycles indicate alternating regimes or instability and are typically more perturbation-sensitive than fixed points.

### 2.5 Global sensitivity

`compute_global_sensitivity_dynamic` reports association-based metrics between selected drivers (initial states, cyclic realised states, rule activations) and outcomes (final states, transition counts). No causal interpretation is implied; results are conditional on the configured CIM, uncertainty model, shocks, and rules.

## 3. Simulation-first probabilistic CIB

Probabilities here are empirical frequencies from repeated simulation under configured uncertainty and shocks. This is distinct from `cib.prob` (Section 4).

### 3.1 Deterministic core

The CIM \(C\) holds workshop mean judgements. Consistency and succession on \(C\) give the workshop's central-estimate scenarios.

### 3.2 Judgement uncertainty (confidence-coded)

Each cell is noise around the workshop mean, clipped to the score range:

\[
C_{i\to j}(k,l) \sim \mathrm{Normal}(\mu_{i,j,k,l}, \sigma^2_{i,j,k,l})\ \text{clipped to }[-3,+3],
\]

with \(\sigma\) from confidence code \(c\in\{1,\dots,5\}\). Default mapping (`cib.example_data.CONFIDENCE_TO_SIGMA`): \(c=5\): 0.2, \(c=4\): 0.5, \(c=3\): 0.8, \(c=2\): 1.2, \(c=1\): 1.5. \(\sigma\) may be scaled up with horizon (`judgment_sigma_scale_by_period`). Probabilistic consistency of a fixed scenario is estimated as

\[
P(\mathrm{consistent}\mid z) \approx \frac{1}{M}\sum_{m=1}^M \mathbf{1}\{z\ \text{consistent in sampled }C^{(m)}\}.
\]

### 3.3 Structural shocks

Perturbations of the CIM, distinct from judgement uncertainty, used for stress testing:

\[
C \leftarrow \mathrm{clip}(C + \varepsilon,\,-3,+3),\qquad \varepsilon \sim \mathcal{N}(0, \Sigma).
\]

Default \(\Sigma\) is diagonal; correlated shocks take an explicit correlation matrix (Gaussian only). For independent shocks, Student-\(t\) and Normal-plus-jump innovations are supported. In robustness testing one perturbed CIM is drawn per shock draw; in `DynamicCIB.simulate_path()` shocks are re-sampled per period when `structural_sigma` is set; in `simulate_ensemble()` they are applied once per run when `judgment_sigma_growth` is zero and per period otherwise.

**Optional magnitude scaling** (`scaling_mode="multiplicative_magnitude"`, disabled by default):

\[
\varepsilon_i^{\mathrm{eff}}=\varepsilon_i\left(1+\alpha\frac{|C_i|}{3}\right),\qquad \alpha\ge 0.
\]

Clipping still applies afterwards. `scale_by_descriptor` and `scale_by_state` add multiplicative heterogeneity (source descriptor/state for structural shocks; `(descriptor, candidate_state)` for dynamic shocks); defaults are 1.0.

**Extended robustness metrics** for a tested scenario under structural shocks: attractor retention rate, switch rate, and mean Hamming distance between shocked and unshocked canonical attractors, with Wilson intervals on rates.

**Calibration helpers**: `calibrate_structural_sigma_from_confidence(...)` (confidence codes mapped via `ConfidenceMapper`, aggregated by `mean`, `median`, or `p75`) and `suggest_dynamic_tau_bounds(...)` (tau range as proportions of structural sigma). They suggest starting values and never override user settings.

**CIB Linear Response Theory (CIB-LRT)**: a complementary, linearised view of shock propagation (impulse response curves, Type I cross-impact multipliers, and Monte Carlo uncertainty bands at a chosen attractor) is demonstrated by `examples/example_lrt_policy_shock.py`. Use of the CIB-LRT method requires citation of Ross, A. G., Gershenzon, J., & Kleefeld, A. (2026), *Beyond Consistent Scenarios: Deriving Indirect Influence, Transition Resistance, and Adjustment Dynamics*, in addition to PyCIB.

### 3.4 Dynamic shocks (AR(1))

Applied at the impact-balance level during within-period succession:

\[
\theta'_{j,l}(t) = \theta_{j,l}(t) + \eta_{j,l}(t),\qquad
\eta_{j,l}(t) = \rho\,\eta_{j,l}(t-1) + u_{j,l}(t).
\]

Innovations \(u\) are mean-zero with long-run scale \(\tau\): Gaussian \(\mathcal{N}(0,(1-\rho^2)\tau^2)\), Student-\(t\) scaled to the same variance, or with a jump term added with probability \(p\). Persistence \(\rho\) gives momentum across periods; fat tails and jumps give rare-event behaviour. Dynamic shock forcing in `DynamicCIB` is supported with the built-in `GlobalSuccession` operator.

The transient-shock, rare-event, and realised-versus-equilibrium methodology (Sections 3.4–3.5 and 1.4) is developed in Ross (2027), *From transient shocks to unexpected outcomes: Disruptive drivers in scenario pathways*, Technological Forecasting and Social Change, 234, 124893, https://doi.org/10.1016/j.techfore.2026.124893; cite it when these features are used.

### 3.5 Realised versus equilibrium trajectories

- **Realised**: the per-period scenario from shock-aware succession, selected under \(\theta'=\theta+\eta\); not required to be consistent with the unshocked matrix.
- **Equilibrium** (optional): an unshocked relaxation from the realised scenario under the same active period matrix, hence CIB-consistent for that period.

Reporting both preserves the classical consistency definition while keeping stochastic forcing as the transition mechanism. The realised–equilibrium gap (Hamming distance, margin difference) diagnoses shock pressure.

### 3.6 Threshold rules and cyclic descriptors

- **Threshold rules** modify the active CIM conditionally on the current scenario (tipping points, policy regimes). When several rules match, all matching modifiers are applied sequentially in configured order by default; a first-match-only policy is available.
- **Cyclic descriptors** evolve by an explicit transition matrix between periods (exogenous drift or inertia) and are locked during within-period succession.

Timing: in both `DynamicCIB.simulate_path()` and `BranchingPathwayBuilder.build()`, threshold rules for period \(t+1\) are evaluated on the post-cyclic scenario at the start of \(t+1\).

### 3.7 Monte Carlo runs and ensembles

One run draws the stochastic elements once and advances a single pathway \(z_{t_0}, z_{t_1}, \dots\); branching emerges across runs. Ensemble-share bands and fan charts summarise the ensemble. For an ordered descriptor with numeric mapping \(\mathrm{map}(s)\) and per-period state probabilities \(P_t(s)\),

\[
\mathbb{E}[X_t] = \sum_s P_t(s)\,\mathrm{map}(s),
\]

and quantiles are taken on the induced discrete distribution. A median can stay constant while bands widen when one state retains at least 50% probability.

**Run counts.** For rapid overview, 200–250 runs with reported error bars; for stable reporting bands, 2,000 or more (more for larger systems, more states, or many periods). Cost scales linearly with runs and periods.

### 3.8 Expert aggregation (weighted)

For a cell with expert means \(\mu_i\), standard deviations \(\sigma_i\), and weights \(w_i\) renormalised over the experts who provided the cell:

\[
\mu = \sum_i w_i \mu_i,\qquad
\sigma^2 = \sum_i w_i^2\sigma_i^2 + \sum_i w_i(\mu_i-\mu)^2.
\]

### 3.9 Branching pathway graphs

A per-period graph whose nodes are scenarios (typically attractors) and whose edges carry transition weights. The hybrid builder uses **enumeration** when the scenario space is at most `max_states_to_enumerate` (deterministic base matrix; exact uniform transitions over enumerated consistent scenarios per parent) and **sampling** otherwise (random restarts with `judgment_sigma_scale_by_period` and `structural_sigma`; transition weights from counts). In enumeration mode uncertainty parameters are ignored by design; lower `max_states_to_enumerate` to force sampling. Dynamic shocks are sampled independently per transition layer, so `dynamic_rho` does not induce cross-period momentum in the graph.

**Monte Carlo ensemble versus branching graph.** Both use the same stochastic model and converge with enough samples, but differ in representation and sampling design. The ensemble is the direct estimator of per-period marginals, quantiles, and expectations. The graph gives distinct pathway archetypes, top-\(k\) paths, and a compact map; in sampling mode it approximates transition frequencies and pruning intentionally drops rare branches.

- `n_transition_samples` (default 200): draws per parent node; 50–120 for exploration, 200–500 for stable rare-transition estimates. Layer cost is nodes × samples.
- `max_nodes_per_period`: keeps the top-\(K\) nodes by incoming probability mass and renormalises; a parent whose outgoing edges are all pruned becomes a dead end (which can reduce or eliminate `top_paths`). Use 20–40 for exploration, 50–100 or `None` for completeness.

```python
from cib import BranchingPathwayBuilder, DynamicVisualizer

builder = BranchingPathwayBuilder(
    base_matrix=matrix, periods=periods, initial=DATASET_B5_INITIAL_SCENARIO,
    cyclic_descriptors=dataset_b5_cyclic_descriptors(),
    threshold_rules=[dataset_b5_threshold_rule_fast_permitting()],
    max_states_to_enumerate=2000, n_transition_samples=120, max_nodes_per_period=40,
    base_seed=123, structural_sigma=0.15, judgment_sigma_scale_by_period=sigma_by_period,
    dynamic_tau=0.26, dynamic_rho=0.6, dynamic_innovation_dist="student_t",
    dynamic_innovation_df=5.0, dynamic_jump_prob=0.02, dynamic_jump_scale=0.70,
)
branching = builder.build(top_k=10)
DynamicVisualizer.plot_pathway_tree(
    periods=branching.periods, scenarios_by_period=branching.scenarios_by_period,
    edges=branching.edges, top_paths=branching.top_paths,
    key_descriptors=["Policy_Stringency", "Permitting_Speed", "Electrification_Demand"],
    min_edge_weight=0.03,
)
```

### 3.10 Network analysis

Implemented in `cib/network_analysis.py` (Louvain communities via `networkx.community.louvain_communities()`, NetworkX 3.0 or newer). Two distinct graphs:

1. **Impact network** (structural summary of the CIM): nodes are descriptors; a directed edge \(i \rightarrow j\) exists when impacts are non-zero under the chosen aggregation (for example mean absolute or mean signed), giving a signed weight \(w_{i\to j}\) and magnitude \(|w_{i\to j}|\) for centrality and pathway enumeration. Pathway enumeration accepts `max_paths` and `time_limit_s`; `return_metadata=True` adds `is_complete`, truncation reason, and counts.
2. **Scenario similarity network** (empirical summary of an ensemble at period \(t\)): nodes are scenarios weighted by Monte Carlo counts \(n(z,t)\); edges represent similarity, not transitions, typically Hamming distance \(d(z,z') = \sum_j \mathbf{1}\{z_j \ne z'_j\}\) with weight \(1/(1+d)\). Isolated nodes arise when no near neighbour is in the plotted subset or edges are pruned.

### 3.11 Scenario diagnostics and attribution

`scenario_diagnostics` reports consistency, margins, total impact score, brink descriptors (near switching), and impact balances. `attribute_scenario` decomposes margin-to-switching by source contributions; `flip_candidates_for_descriptor` suggests bounded flip candidates (heuristic). `event_rate_diagnostics` and `near_miss_rate` give rare-event reliability summaries with Wilson intervals.

### 3.12 Transformation matrices

`TransformationMatrixBuilder` tests, for each scenario pair \((i,j)\), whether structural shocks, dynamic shocks, or judgement uncertainty move the attractor reached from \(i\) to \(j\) (or within Hamming distance 1). Dynamic shocks use one AR(1) field at the `(descriptor, candidate_state)` level over a single pseudo-period (a static one-step experiment). If succession yields a cycle, all cycle states are tested. `analyze_path_to_path_transformations(...)` extends this to period-resolved analysis under each period's active matrix, regime, and memory context; memory-only divergences (state unchanged, memory changed, including `MemoryState.period`) are skipped and reported as unsupported.

## 4. Joint-distribution probabilistic CIA (`cib.prob`)

An explicit joint distribution \(P(x)\) over discrete factors is fitted from user-specified marginals and cross-impact multipliers interpreted as conditional probability ratios. It is a separate probabilistic CIA model: it is not derived from CIB impact balances or succession, does not use the shock, threshold, or cycle machinery, and makes no claim of causal temporal dynamics.

**Prefer `cib.prob`** for a reduced factor set where an explicit joint distribution, multiplier-implied dependency interpretation, or identification bounds are required. **Prefer simulation-first CIB** when uncertainty is expressed through the CIM, shocks, cyclic descriptors, and thresholds, or for large systems.

### 4.1 Inputs and notation

Factors \(X_1,\dots,X_n\) take values in finite outcome sets; a scenario is \(x=(x_1,\dots,x_n)\). Required: a `cib.prob.FactorSpec` and marginals \(\hat P_i(a) \equiv \hat P(X_i=a)\) with \(\sum_a \hat P_i(a)=1\). Optional: multipliers

\[
m_{(i=a)\leftarrow(j=b)}=\frac{P(X_i=a\mid X_j=b)}{P(X_i=a)},
\]

relevance specifications (`cib.prob.RelevanceSpec`) to down-weight constraints, and dynamic priors for predict–update mode.

### 4.2 Targets and feasibility

Under fixed marginals each multiplier gives a pairwise target

\[
t_{i,a,j,b} := m_{(i=a)\leftarrow(j=b)}\,\hat P_i(a)\,\hat P_j(b),
\]

which must satisfy the Fréchet bounds

\[
\max(0, \hat P_i(a)+\hat P_j(b)-1) \le t \le \min(\hat P_i(a),\hat P_j(b)).
\]

Violations indicate incoherent inputs. **Strict** mode raises beyond a tolerance; **repair** mode projects targets into the feasible interval and reports the adjustments. For a complete multiplier set at fixed \((i, j=b)\), conditional normalisation implies \(\sum_a m_{(i=a)\leftarrow(j=b)}\,\hat P_i(a)=1\); violations are surfaced in diagnostics, with optional enforcement.

### 4.3 Fitting

**Dense reference solver** (small spaces): \(p\) is chosen under hard constraints \(p \ge 0\), \(\sum_x p(x)=1\), and exact marginal matching, by

\[
\min_{p} \sum_k w_k\,(A_k p - t_k)^2 + \lambda\,\mathrm{KL}(p \,\Vert\, q),
\]

where \(A_k p\) are the implied pairwise marginals and \(q\) is a baseline (independence or a dynamic prior). A solver fallback is applied on numerical failure.

**Approximate solver** (large spaces): a sampled-support representation (`cib.prob.ApproxJointDistribution`) from a stochastic fit, suitable for marginal and conditional estimation and diagnostics but not for exact probabilities of arbitrary assignments. `random_seed=None` gives fresh initialisation; an integer seed gives reproducible fits (for both iterative and direct, KL and non-KL setups).

**Dynamic modes**: *refit* fits each period independently; *predict–update* uses the previous period's distribution as the KL baseline \(q = p_{t-1}\), a regularisation rather than a transition model.

### 4.4 Diagnostics and risk bounds

`cib.prob.FitReport` (solver metadata, objective decomposition, residuals) and `cib.prob.DiagnosticsReport` (marginal and pairwise agreement, feasibility warnings). In the dense regime, event probabilities under an incomplete constraint set are bounded by linear programmes over the feasible set \(\mathcal{C}\):

\[
\underline{P}(E) = \min_{p \in \mathcal{C}} \sum_{x\in E} p(x), \qquad
\overline{P}(E) = \max_{p \in \mathcal{C}} \sum_{x\in E} p(x).
\]

These are identification bounds, not sampling intervals. `cib.prob.model.JointDistribution` validates dense vectors (finite, non-negative, summing to 1 within tolerance); `ProbabilisticCIAModel` stores defensive copies of `marginals` and `multipliers`.

### 4.5 Examples

`example_probabilistic_cia_static.py` (dense fit, implied conditionals), `_dynamic_refit.py`, `_dynamic_predict_update.py`, `_strict_vs_repair.py`, `_sparse_kl.py` (sparse multipliers, KL, risk bounds), `_scaling_iterative.py` (approximate back-end).

## 5. Scaling workflows

### 5.1 Solver entrypoints

- `ScenarioAnalyzer.find_all_consistent_exact(...)`: depth-first partial-assignment search with a sound pruning bound; returns the complete set when it completes. Configured by `ExactSolverConfig`.
- `ScenarioAnalyzer.find_attractors_monte_carlo(...)`: sampled initial scenarios iterated to attractors; `weights` are completed-run normalised, with requested-run frequencies in diagnostics. `MonteCarloAttractorConfig` provides `min_completion_fraction`, `fail_on_timeout`, `float_atol`/`float_rtol` (near-tie tolerances in successor selection, reported in diagnostics), and `completion_status_target_fraction`. Status values: `ok`, `no_attractors`, `partial_timeout` (below target but attractors found), `incomplete`.
- `ScenarioAnalyzer.find_all_consistent(...)` modes: `"exhaustive"` (default; infeasible requests raise `ValueError`), `"shortlist"` (random-restart shortlist), `"auto"` (legacy warning-backed switch). `return_metadata=True` exposes `is_complete`, modes, switch reason, and caps.

**Sparse scoring backend**: `MonteCarloAttractorConfig(fast_backend="sparse")` selects `cib.sparse_scoring` for sparse impact structures. `FastCIBScorer.from_matrix(...)` supports `max_workspace_bytes`; solver paths pass workspace policies (`max_delta_array_bytes`, `max_fast_scorer_workspace_bytes`), fallbacks are warning-backed with standardised diagnostics, and `ConsistencyChecker.check_consistency(..., use_fast=True)` uses a default cap with `None` opt-out. No sparse exact-enumeration rewrite is provided.

### 5.2 Feasibility constraints

`cib.constraints` provides `ForbiddenPair`, `Implies`, and `AllowedStates`, applied as admissibility conditions external to CIB consistency:

- exact enumeration: `ExactSolverConfig(constraints=[...])`, pruned during search;
- `find_all_consistent(..., constraints=...)`: violating candidates excluded;
- `DynamicCIB.simulate_path` / `simulate_ensemble`: `constraints=[...]` or a precompiled `constraint_index`, with `constraint_mode` `"none"` (default), `"strict"` (infeasible initial states, cyclic transitions, or attractors raise), or `"repair"` (bounded repair via `constrained_top_k` and `constrained_backtracking_depth`; period-locked cyclic descriptors stay fixed; `GlobalSuccession` only). Also `cyclic_infeasible_retries` and `first_period_output_mode`.

### 5.3 Model reduction

`cib.reduction` provides `reduce_matrix`, `bin_states`, and `map_scenario_to_reduced` for binning high-cardinality descriptors before solver execution. Example: `example_state_binning.py`.

### 5.4 Benchmarks, datasets, and tests

Benchmark fixtures are in `cib.benchmark_data` and exercised by `tests/test_benchmarks_smoke.py`; the full suite runs with `python3 -m pytest -q`. Performance targets are not asserted in CI.

Datasets in `cib.example_data` share the period grid `DEFAULT_PERIODS`: `DATASET_B5` (5 × 5, canonical), `DATASET_C10` (10 × 3, workshop scale; used by `example_solver_modes_c10.py`, `example_enumeration_c10.py` with an exact-solver parity check, `example_attractor_basin_validation_c10.py` with exact versus Monte Carlo basin weights, and `example_dynamic_cib_c10.py`), and `DATASET_C15` (rare events and regime switching in `example_dynamic_cib_c15_rare_events.py`; enlarge the run via `CIB_C15_RUNS`).

## 6. Output files and interpretation

Examples write to `results/`. Generated on import: `dataset_b5_cim.txt` (the CIM as `Source[State] → Target[State] = Impact(Confidence)`) and `scenario_scoring_output.txt` (consistency, margin, total score, brink descriptors, impact balances for the initial scenario). Examples write their plots as `results/<example>_plot_*.png` and, for CIB-LRT, `results/output_policy_shock.pdf` and `.txt`.

Reading the outputs:

- Impact values run from \(-3\) (strongly hindering) to \(+3\) (strongly promoting); confidence 5 → σ 0.2 down to 1 → σ 1.5.
- Consistency margin: negative = inconsistent, 0 = tie, positive = strict. Brink descriptors can be flipped by small changes.
- Probability (ensemble-share) bands widen with uncertainty; quantile bands show the 5th–95th percentile of mapped numeric outcomes; spaghetti plots show individual paths; branching trees use edge thickness for transition weight.
- Scenario network plots: nodes are distinct final-period scenarios (label `S11` is a subset index, a second line is the Monte Carlo count), node size is frequency, and edges are Hamming similarity rather than time evolution. There is no mean scenario for categorical state vectors.

## 7. API semantics notes

- **JSON format**: `save_to_json` / `load_from_json` use `format_version=2` with explicit `src_desc`, `src_state`, `tgt_desc`, `tgt_state`, `impact` records, so labels containing `|` are preserved. Legacy delimiter-joined files load with a migration warning.
- **Optional dependencies**: `import cib` works without visualisation or network packages; `MatrixVisualizer`, `DynamicVisualizer`, `NetworkAnalyzer`, and related symbols load lazily and raise an actionable `ImportError` naming the missing extra.
- **Boundary isolation**: `CIBMatrix` and `Scenario` copy descriptor-state mappings at construction; later mutation of caller lists has no effect. `Scenario` requires exact descriptor keys in dict form and integer (not boolean) index vectors.
- **Standardisation**: `CIBMatrix.standardize()` normalises each off-diagonal judgement group over all target states, treating missing impacts as 0.0, so sparse and explicit-zero storage give identical results.
- **Tolerances**: `ConsistencyChecker.check_consistency`, `check_consistency_detailed`, and `find_inconsistent_descriptors` accept `float_atol` and `float_rtol`; match them with the solver settings for reproducible near-tie decisions.
