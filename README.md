# PyCIB Cross-Impact Balance (CIB) Analysis Package

PyCIB is a Python implementation of Cross-Impact Balance (CIB) analysis with uncertainty quantification and robustness testing.

## Overview

Scenarios are constructed and evaluated from expert-elicited cross-impacts. The package provides:

- **Deterministic CIB**: consistency checking, succession to attractors, and exact or pruned scenario enumeration.
- **Uncertainty and robustness**: confidence-coded sampling of the cross-impact matrix (CIM), Monte Carlo estimation, structural shocks (including correlated and heavy-tailed variants), and dynamic AR(1) shocks with rare-event components.
- **Dynamic multi-period CIB**: pathways simulated under threshold rules and cyclic descriptors, reported as realised and equilibrium trajectories, Monte Carlo ensembles, or branching pathway graphs.
- **Extensions**: weighted expert aggregation, network analysis, transformation matrices, scenario diagnostics and attribution, and a separate joint-distribution probabilistic CIA model (`cib.prob`) fitted from marginals and multipliers rather than from impact balances.

Typical settings are energy transition planning, urban development, technology assessment, and policy analysis.

## Installation

```bash
# From the repository root (the directory containing setup.py):
python -m pip install -e .
```

## Quick Start

### Basic deterministic CIB

```python
from cib import CIBMatrix, ScenarioAnalyzer

descriptors = {
    'Tourism': ['Decrease', 'Increase'],
    'Urban_Structure': ['Densification', 'Sprawl'],
    'GDP_Growth': ['Weak', 'Strong'],
}

matrix = CIBMatrix(descriptors)
matrix.set_impact('Tourism', 'Increase', 'GDP_Growth', 'Strong', 2)
# ... set all impacts

analyser = ScenarioAnalyzer(matrix)
consistent_scenarios = analyser.find_all_consistent()
print(f"Found {len(consistent_scenarios)} consistent scenarios")
```

### Feasibility constraints (domain rules)

```python
from cib.constraints import AllowedStates, ForbiddenPair, Implies
from cib.solvers.config import ExactSolverConfig

res = analyser.find_all_consistent_exact(
    config=ExactSolverConfig(
        constraints=[
            Implies("Electrification_Demand", "High", "Renewables_Deployment", "Moderate"),
            ForbiddenPair("Policy_Stringency", "High", "Public_Acceptance", "Low"),
            AllowedStates("Technology_Costs", allowed={"Moderate", "Low"}),
        ]
    )
)
```

The same constraints can be passed to `DynamicCIB.simulate_path(..., constraints=..., constraint_mode="strict" | "repair")`.

### Dynamic CIB with uncertainty and shocks

```python
from cib import DynamicCIB, DynamicVisualizer, UncertainCIBMatrix, state_probability_timelines
from cib.example_data import (
    DATASET_B5_CONFIDENCE, DATASET_B5_DESCRIPTORS, DATASET_B5_IMPACTS,
    DATASET_B5_INITIAL_SCENARIO, dataset_b5_cyclic_descriptors,
    dataset_b5_threshold_rule_fast_permitting, seeds_for_run,
)
from cib.shocks import ShockModel

periods = [2025, 2030, 2035, 2040, 2045]
matrix = UncertainCIBMatrix(DATASET_B5_DESCRIPTORS)
matrix.set_impacts(DATASET_B5_IMPACTS, confidence=DATASET_B5_CONFIDENCE)

dyn = DynamicCIB(matrix, periods=periods)
for cd in dataset_b5_cyclic_descriptors():
    dyn.add_cyclic_descriptor(cd)
dyn.add_threshold_rule(dataset_b5_threshold_rule_fast_permitting())

paths = []
for m in range(500):
    seeds = seeds_for_run(123, m)
    sm = ShockModel(matrix)
    sm.add_dynamic_shocks(periods=periods, tau=0.26, rho=0.6,
                          innovation_dist="student_t", innovation_df=5.0,
                          jump_prob=0.02, jump_scale=0.70)
    paths.append(dyn.simulate_path(
        initial=DATASET_B5_INITIAL_SCENARIO,
        seed=seeds["dynamic_shock_seed"],
        dynamic_shocks_by_period=sm.sample_dynamic_shocks(seeds["dynamic_shock_seed"]),
        structural_sigma=0.15,
        structural_seed_base=seeds["structural_shock_seed"],
        equilibrium_mode="relax_unshocked",
    ))

timelines = state_probability_timelines(paths, scenario_mode="realized")
```

`examples/dynamic_cib.ipynb` extends this to probability bands, fan charts, spaghetti plots, and branching pathway trees.

### Other options

- Sparse scoring backend for large Monte Carlo attractor searches: `MonteCarloAttractorConfig(fast_backend="sparse")`.
- Structural shock scaling by baseline impact magnitude: `ShockModel.add_structural_shocks(scaling_mode="multiplicative_magnitude", scaling_alpha=...)`, plus `scale_by_descriptor` / `scale_by_state` multipliers.
- Calibration helpers: `calibrate_structural_sigma_from_confidence` and `suggest_dynamic_tau_bounds`.
- Diagnostics: `scenario_diagnostics` (margins, brink descriptors), `attribute_scenario` and `flip_candidates_for_descriptor` (local attribution), `event_rate_diagnostics` and `near_miss_rate` (rare events), `compute_global_sensitivity_dynamic` (ensemble sensitivity).

## Documentation and examples

- `docs/Documentation.md`: equations, modelling choices, solver modes, and result interpretation.
- `docs/api_reference.md`: high-level API surface.

Example datasets live in `cib.example_data` (`DATASET_B5`: 5 descriptors × 5 states; `DATASET_C10`: 10 × 3; `DATASET_C15`). Scripts in `examples/`:

- `dynamic_cib.ipynb`: canonical 5-state dynamic example (probability bands, fan, spaghetti, branching tree)
- `example_1_basic_cib.py`, `example_cycle_detection.py`: deterministic CIB and cycle handling
- `example_enumeration_c10.py`, `example_solver_modes.py`, `example_solver_modes_c10.py`: exact enumeration and Monte Carlo attractor solvers
- `example_attractor_basin_validation_c10.py`: exact basin weights versus Monte Carlo estimates
- `example_dynamic_cib_c10.py`, `example_dynamic_cib_c15_rare_events.py`: dynamic CIB at workshop scale, rare events and regime switching
- `example_disequilibrium_*.py`: transient, regime-aware, and path-dependent dynamics. **Use of the disequilibrium extensions, transient shocks, or rare-event dynamics requires citing Ross (2027) in addition to PyCIB (see Cite as).**
- `example_shock_robustness_completeness.py`: calibration helpers, shock scaling, extended robustness metrics
- `example_lrt_policy_shock.py`: CIB Linear Response Theory (CIB-LRT) unit-impulse shock analysis on `DATASET_C10` (impulse responses, Type I multiplier, Monte Carlo bands). **Use of CIB-LRT requires citing the CIB-LRT paper in addition to PyCIB (see Cite as).**
- `example_state_binning.py`, `example_transformation_matrix.py`: model reduction and transformation matrices
- `example_probabilistic_cia_*.py`: joint-distribution probabilistic CIA (`cib.prob`)

Outputs are written to `results/`. `examples/run_all_examples.py` runs the full set.

## Testing

```bash
# From the repository root (the directory containing setup.py):
python -m pip install -e ".[dev]"
python -m pytest tests/
```

## Coding

LLM's were utilised code assistant during the preparation of this work.

## Licence

Details are provided in the LICENSE file.

### Cite as:

Ross, A. G. (2025). PyCIB Cross-Impact Balance (CIB) Analysis Package. [10.5281/zenodo.18367511](https://doi.org/10.5281/zenodo.18367511)

If the disequilibrium extensions (`DynamicCIB.simulate_path_extended`: transient, regime-aware, or path-dependent modes), realised-versus-equilibrium reporting, or transient and rare-event dynamic shocks are used, the following must also be cited:

Ross, A. G. (2027). From transient shocks to unexpected outcomes: Disruptive drivers in scenario pathways. Technological Forecasting and Social Change, 234, 124893. https://doi.org/10.1016/j.techfore.2026.124893

If the CIB Linear Response Theory (CIB-LRT) method is used (for example via `examples/example_lrt_policy_shock.py`), the following must also be cited:

Ross, A. G., Gershenzon, J., & Kleefeld, A. (2026). Beyond Consistent Scenarios: Deriving Indirect Influence, Transition Resistance, and Adjustment Dynamics.

## References

Aoki, M., & Yoshikawa, H. (2011). Reconstructing macroeconomics: a perspective from statistical physics and combinatorial stochastic processes. Cambridge University Press.

Baqaee, D. R., & Farhi, E. (2019). The macroeconomic impact of microeconomic shocks: Beyond Hulten's theorem. Econometrica, 87(4), 1155-1203.

Jermann, U., & Quadrini, V. (2012). Macroeconomic effects of financial shocks. American Economic Review, 102(1), 238-271.

Kearney, N. M. (2022). Prophesy: A new tool for dynamic CIB.

Koop, G., & Korobilis, D. (2010). Bayesian multivariate time series methods for empirical macroeconomics. Foundations and Trends in Econometrics, 3(4), 267-358.

Weimer-Jehle, W. (2006). Cross-impact balances: A system-theoretical approach to cross-impact analysis. Technological Forecasting and Social Change, 73(4), 334-361.

Weimer-Jehle, W. (2023). Cross-Impact Balances (CIB) for Scenario Analysis. Cham, Switzerland: Springer.

Roponen, J., & Salo, A. (2024). A probabilistic cross‐impact methodology for explorative scenario analysis. Futures & Foresight Science, 6(1), e165.

Salo, A., Tosoni, E., Roponen, J., & Bunn, D. W. (2022). Using cross‐impact analysis for probabilistic risk assessment. Futures & foresight science, 4(2), e2103.

Vögele, S., Poganietz, W. R., & Mayer, P. (2019). How to deal with non-linear pathways towards energy futures: Concept and application of the cross-impact balance analysis. TATuP–Journal for Technology Assessment in Theory and Practice, 28(3), 20-26.
