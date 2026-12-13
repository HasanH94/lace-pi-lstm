# LACE-PI-LSTM

Simulation code for the paper *Learning-Aware Event-Triggered PI–LSTM Control Under Hidden Regime Switching*
(H. Hammoud, A. Tayyar, Z. Xu).

LACE-PI-LSTM controls an Euler–Lagrange system whose parameters switch among hidden modes. It keeps one PI–LSTM
expert per mode and updates the control input only when a sampled supervisor requires it. Past data are assigned
to a mode only after bounded-error tests rule out every other mode (recursive falsification). Each certified update
of an expert's physical output layer reduces its parameter error, and this reduction is credited to the triggering
reserve. A barrier that holds in every mode keeps the state in the safe set, and runtime certificates check the
guarantees at every sampling instant. The benchmark is a two-link manipulator with hidden inertia or friction switches.

## Installation

Python 3.12, CPU only. Dependencies are managed with [uv](https://docs.astral.sh/uv/):

```
uv sync
```

This creates `.venv/` with the pinned versions from `uv.lock` (uv downloads Python 3.12 if needed).

All commands below are run from the repository root.

## Reproducing the paper

```
uv run python -m tests.test_core                    # unit checks of the certified bounds (about 1 min)
uv run python -m experiments.run                    # all 270 runs of the main study -> results/
uv run python -m experiments.run --stress           # stress test, 20 runs -> results_stress/
uv run python -m analysis.check_invariants          # independent checks of every run (see below)
RESULTS=results_stress uv run python -m analysis.check_invariants
uv run python -m analysis.make_paper                # tables and figures -> figures/
uv run python -m analysis.paper_numbers             # every number quoted in the text
```

A single run takes 5–90 min on one core. Runs execute in parallel on all cores; the full study took about 3.5 h on
32 cores. Selected cases and test sequences can be run with `uv run python -m experiments.run proposed_cons 0,1`.
The pickled results of the full study take about 3 GB.

The design-window computation (the a priori window is empty for this arm, so safety is certified at runtime):

```
uv run python -m experiments.design_window inertia
uv run python -m experiments.design_window friction
```

Comparator settings were selected on a development sequence that is not used for any reported result:

```
uv run python -m experiments.dev_select_static      # static-trigger threshold of the "no supervisor" ablation
uv run python -m experiments.dev_select_hart        # PI-LSTM gains of Hart et al.
```

## Repository layout

| Path | Content |
|---|---|
| `lace/plant.py` | two-link arm, hidden continuous-time Markov modes (inertia and friction families), references |
| `lace/models.py`, `lace/iv.py` | plant models with floating-point and outward-rounded interval evaluations |
| `lace/certify.py` | infeasibility (Farkas) certificates in exact rational arithmetic, projections, certified bounds |
| `lace/archive.py` | recursive falsification archive and certified readout update |
| `lace/lstm.py` | continuous-time PI–LSTM block |
| `lace/supervisor.py` | the proposed controller and the simulation loop that also runs the comparators |
| `lace/competitors.py` | comparators: PI–LSTM (Hart et al.), composite learning (Pan et al.), dynamic event-triggered composite learning (Wang et al.) |
| `lace/configs.py` | every parameter of a run; the defaults are the values in the paper |
| `lace/region.py`, `lace/barrier3.py` | certified constants of the nominal-inertia barrier (design window) |
| `experiments/cases.py` | all simulated cases, test-sequence seeds and comparator gains |
| `experiments/run.py` | runs the cases (main study and stress test) |
| `analysis/` | invariant checks, tables, figures and text numbers |
| `tests/test_core.py` | certified bounds checked against sampled ground truth |

## Independent checks

`analysis.check_invariants` uses simulation truth that the controller never sees. For every run of the proposed
method it checks that

- every sample certified for a mode was generated in that mode (the true hidden mode at the sample time),
- the logged certified barrier bound is never below the barrier recomputed from the logged state,
- the state stays in the safe set and the reserve stays nonnegative at every grid point before t_f (the guarantees
  hold on [t0, t_f)),
- the runtime certificate is never lost (t_f = None), except in the eta sweep (`curve_*` cases), which is designed
  to find where the certificate is lost; the paper reports those losses.

## Numerical scope

The interval certificates use outward-rounded interval arithmetic, and the infeasibility certificates of the
archive use exact rational arithmetic. The point guards and reset margins, the recurrent learning charge and the
integration of the plant and reserve (fourth-order Runge–Kutta) use floating point. The study is therefore a
numerical validation of the certified design, not a fully verified execution.

## Comparators

The comparators are re-implementations from the published descriptions. Deviations from the sources (gains chosen
on the development sequence, unspecified constants) are listed in the appendix "Implementation of the Comparators"
of the paper. The settings used are in `experiments/cases.py`.

## License

MIT, see `LICENSE`.
