# Black Star

Black Star is a CPU-friendly PyTorch research project for a future Polyloquy
scientific provider. **0.5.0 · Mathematical Transfer** tests how far small
models carry a learned relationship beyond their training examples.
The local tools work without a Polyloquy installation or an external service.

## Can Black Star choose where to apply a rule?

On 32 fresh tree groups, a local reader recognized the full derivative
plan and verified the answer 99.375% of the time without training on the
held-out combination. Moving a relevant leaf farther away broke that
reader. Passing a learned dependency up the tree restored verification on
90 new deep pairs, although only 84.44% had both canonical plans. The
parser, formulas and arithmetic were supplied.

![A learned differentiation plan and independent check](results/autonomy/figures/plan.svg)

The [same research phase](AUTONOMOUS_INTELLIGENCE_REPORT.md) tested what
force histories identify, why latent prediction can lower state error
while worsening phase, and how learned metrics and proof policies compare
with classical controls. The optional predictive loss stays off.

In a [follow-up on repeated operators](AUTONOMOUS_OCCURRENCE_REPORT.md),
a position code helped distinguish some sites. Reading local states
raised paired verification from zero to 52.84% at equal parameter count.
Complete plans still matched on only 0.25% of pairs.

[First 72 comparisons](results/autonomy/overview/primary.md) ·
[Eight further comparisons](results/autonomy/sites/overview/primary.csv) ·
[Implementation](AUTONOMOUS_INTELLIGENCE_ARCHITECTURE.md) ·
[Evidence](results/autonomy/README.md) ·
[Linux and PowerShell commands](AUTONOMOUS_INTELLIGENCE_REPRODUCTION.md)

From the repository root with the research extra installed, review the
public results or run the short CPU training and recovery suite in a new
directory.

```sh
python -m examples.review_autonomy
python -m examples.review_autonomy_sites
python -m examples.replay_autonomy runs/autonomy-smoke --exercise-restart
```

## Does predicting future hidden states help?

**The optional JEPA head stays off by default.** In nine paired tests it
did not beat all controls on fresh groups. Fixed harmonic phase drift
increased from 3.92 to 4.28 radians. On four withheld tree structures
the original and joint readers both scored 0%. Ten joint examples in
training took both to 100%. The experiment separates reading, supplied
arithmetic, verification and the cost of extra training.

A [follow-up on the frozen models](JEPA_REPORT.md#what-the-encoders-retain)
recovered the initial position and momentum from every saved H1 code
in the 300-update confirmation comparison. A large drop in the linear
probe's accuracy coexisted with an invertible representation.

[Research report](JEPA_REPORT.md) · [All paired effects](results/jepa/CONFIRMATION.md) ·
[Implementation](JEPA_ARCHITECTURE.md) · [Evidence](results/jepa/README.md) ·
[CPU setup, replay and visualizations](JEPA_REPRODUCTION.md)

Check the public results, then run a short interruption and recovery
test on separate smoke data. Use the research extra and a fresh output
directory. Full sweeps stay outside routine CI.

```sh
python -m examples.review_jepa
python -m examples.replay_jepa runs/jepa-smoke --exercise-restart
```

## Geometric and compositional research

**What helped models transfer?** A tree reader recovered every operand on
48 unfamiliar compositions across five seeds but missed every inner
shift. In a fresh study, supplying the power's location raised joint
accuracy from 0% to 90% on the new combination. On larger Duffing
orbits a two-parameter fit with the correct polynomial basis achieved
0.0274 normalized state error. A bounded network reached 4.777.
The learned search policy tied two simple deterministic orders.

[All 34 comparisons](COMPOSITION_REPORT.md) ·
[Development and review guide](DEVELOPMENT_REPORT.md) ·
[Assumptions and derivations](COMPOSITION_ARCHITECTURE.md) ·
[Preregistration](COMPOSITION_PROTOCOL.md) ·
[Data and results](results/composition/README.md) ·
[CPU setup and replay](COMPOSITION_REPRODUCTION.md)

With the research dependencies installed, check the measurements and
run small, sequential fits on separate smoke inputs from the checkout.

```sh
python -m examples.review_composition
python -m examples.replay_composition runs/composition-smoke --exercise-restart
```

To explore the paired differences in a local browser, build the
[offline viewer](COMPOSITION_REPRODUCTION.md#inspect-the-paired-differences-and-example-paths)
with `python -m examples.explore_composition runs/comparisons.html`.

These are experimental modules on a research branch. The package
version, tokenizer, local NEXUS contracts and Polyloquy remain unchanged.

## OpenCode compositional-intelligence research

[Read the PR 11 audit](opencode-research/PR11_AUDIT.md) and the
[corrected power-transfer grades](results/v05/BENCHMARK_PROGRESS.md).
The engine searches for a derivation of a supplied target. It verifies
intermediate expressions and replays the final proof.

In the 158-task frozen study, best-first search solved 29/33 physics tasks
with primitives and 33/33 with macros. The learned selector tied best-first
on algebra and solved 28/33 physics tasks. All 19 STOP training labels were
positive. Three algebra test inputs repeat training inputs exactly, and the
broader template check flags seven of 40. Treat this as regression evidence.
The independent math regrade supports the two symbolic controls at 684/684
each on the released test set. These scores measure symbolic differentiation.

The original records below are historical. The audit documents the Linux
reruns and the unresolved Windows shutdown issue. Install the research extra
to run the experiment and use fresh output directories.

OpenCode sources and records

| What | Where |
| --- | --- |
| Preregistration & spec | `opencode-research/MATHEMATICAL_REASONING_SPEC.md` |
| Benchmark & frozen dataset | `opencode-research/COMPOSITIONAL_BENCHMARK_SPEC.md` |
| Baseline audit & gaps | `opencode-research/OPENCODE_REASONING_AUDIT.md` |
| Research state & H1–H5 | `opencode-research/OPENCODE_RESEARCH_STATE.md` |
| Knowledge acquisition | `opencode-research/KNOWLEDGE_ACQUISITION_RESULTS.md` |
| Experimental results & CIs | `opencode-research/OPENCODE_EXPERIMENTAL_RESULTS.md` |
| Neon integration handoff | `opencode-research/NEON_INTEGRATION_HANDOFF.md` |
| Resource qualification | `opencode-research/RESOURCE_QUALIFICATION.md` |
| Config + frozen tasks | `opencode-research/configs/opencode_confirm.json`, `opencode-research/results/frozen_tasks_confirm.json` |
| Compact results | `opencode-research/results/confirm/`, `opencode-research/results/pilot/` |
| Supervised worker (2 threads) | `.\opencode-research\scripts\run_opencode_research.ps1` |
| Targeted tests | `tests/test_opencode_mir.py`, `tests/test_opencode_skills.py` |

The work lives on branch `research/opencode-compositional-intelligence` (baseline
`main` commit `f0c64ca`, never merged). `main` and `research/metis` are untouched;
checkpoints and logs stay under the ignored `runs/` directory.

```powershell
.\opencode-research\scripts\run_opencode_research.ps1 -Stage confirm
.\opencode-research\scripts\run_opencode_research.ps1 -Stage pilot
python -m pytest -q -k "opencode or math_coverage or multiterm_audit"
```

## Earlier experiments

**Geometric reasoning.** Across five paired confirmation seeds, normalized
rollout error on larger spring configurations was 0.624 for MessageGraph,
0.052 for a directed equivariant model and 0.041 for a potential gradient.
Adding a phase loss increased harmonic circular error in both matched
comparisons. A learned model can conserve energy yet predict the wrong
orbit. [Full results](GEOMETRIC_DYNAMICS_REPORT.md) ·
[Architecture](GEOMETRY_ARCHITECTURE.md) ·
[Preregistration](GEOMETRIC_REASONING_PROTOCOL.md) ·
[CPU and PowerShell guide](GEOMETRY_REPRODUCIBILITY.md) ·
[Data](results/geometry/README.md)

From the checkout, run `python -S -m examples.review_geometry` to
recalculate split counts, training budgets and the six primary differences
with the Python standard library.

**Academy II follow-up.** On two fresh holdouts, strict training trailed
shuffling by 6.02 and 7.60 percentage points for Small at a constant
learning rate. Digit masking solved the central extraction test, where
all 48 inputs collapsed to one familiar layout. On new masked patterns
accuracy was 1.24% and 1.31%. With true operands, exact evaluation of
the learned weights preserved every rounded integer, including the errors.
[Results](ACADEMY_FOLLOWUP_REPORT.md) · [Preregistration](ACADEMY_FOLLOWUP_PROTOCOL.md) ·
[Reproduction](ACADEMY_FOLLOWUP_REPRODUCTION.md) · [Tables](results/academy_ii_followup/README.md)

Check the schedules and arithmetic bounds from the checkout with
`python -S -m examples.review_academy_followup`. The
[raw prediction recount](ACADEMY_FOLLOWUP_REPRODUCTION.md#verify-with-python-alone)
also runs without installing PyTorch.

**Original Academy II study.** [The matched-batch experiment](ACADEMY_II_REPORT.md)
compares three task families, four training orders and 63 CPU fits.
Strict ordering trailed shuffling on held-out parameter combinations in
each Small pair. Separate arithmetic practice recovered multiplication,
but transferring the learned reader to unseen degrees remained difficult.
[Protocol](ACADEMY_II.md) · [PowerShell commands](ACADEMY_II_REPRODUCTION.md)

**What transferred?** Across five seeds on the same 36 unseen-degree
problems, a rotary decoder read all four input fields correctly in 174 of
180 trials and generated zero correct derivatives. Feeding its fields
to a separately supervised arithmetic network gave 166 correct answers.
That pipeline failed all 180 trials when only the variable-name shift
was tested. [Experiments and limitations](GENERALIZATION.md)

**What could the verifier establish?** [SENTINEL v3](VERIFICATION.md)
checks structured steps, roots, domains, physical balances and numerical
evidence. In the full transfer study, its hybrid accepted 1,040 answers
and abstained 2,380 times. A separate answer grader agreed with every
acceptance in this sample. The hybrid includes an exact arithmetic fallback.

| Start here | Contents |
| --- | --- |
| [Development report](DEVELOPMENT_REPORT.md) · [State](PROJECT_STATE.json) | Branches, evidence, gaps and next experiments |
| [Reproduce on CPU](REPRODUCIBILITY.md) · [Experiment index](EXPERIMENTS.md) | Installation, checkpoint integrity, commands and measured costs |
| [Dataset cards](DATASET_CARDS.md) · [Model cards](MODEL_CARDS.md) | Splits, leakage, provided operations and training budgets |
| [Physics guidance](DYNAMICS_GUIDANCE.md) · [Benchmarks](BENCHMARKS.md) | Phase and energy, six mechanical systems, numerical references, calibration and synthetic pilots |
| [Architecture](ARCHITECTURE.md) · [Research](RESEARCH.md) · [References](REFERENCES.md) | Methods, historical evidence and sources |
| [Dynamics audit](AUDIT_V03.md) · [Verification](VERIFICATION.md) | Rechecked measurements, verification rules and counterexamples |

## Start with a CPU check

Install from the repository root using **Run locally** below. These commands work in
PowerShell and Bash with the virtual environment active.

```powershell
python -m blackstar train configs/quick.json runs/quick
python -m blackstar inspect runs/quick/small-mixed-7/last.pt
python -m blackstar evaluate runs/quick/small-mixed-7/last.pt
python -m blackstar request configs/verify_v3.json
python -m blackstar schema mathematical_problem
python -m blackstar request configs/verify.json
python -m blackstar benchmark damped --steps 20
```

In the stepwise example, dividing by x loses the solution x=0. The local
report is `INCOMPLETE_SOLUTION`. To train and use the verified derivative
route, follow the [two-checkpoint demo](REPRODUCIBILITY.md#small-checks-and-local-inference).

The 12-step run is for pipeline testing. It can produce undecodable answers.
Use a fresh folder, or append `--resume` with the same configuration and runtime.
Use `python -m blackstar --help` for all commands. The example below retains the
v0.2 data and training procedure. Its checkpoint format belongs to `examples.ask`.

[Architecture](ARCHITECTURE.md) · [Measured results](EXPERIMENTS.md) · [Roadmap](ROADMAP.md)

## Historical Nano pilot (0.2)

After installing the package below, train the staged curriculum and try a derivative.

```powershell
python -m examples.nano --schedule curriculum --output runs/curriculum
python -m examples.ask runs/curriculum/nano.pt "diff 3*x**4+5" --reference "12*x**3"
```

With the historical 0.2 checkpoint archive, use its original Nano weights
and skip training. The 0.5 study archive contains a different format. The staged pilot got 208 of 225 held-out
questions right in familiar formats and 10 of 243 in unfamiliar formats.
All 78 distinct familiar-format target strings were present in training.
Use it for experiments with short prompts. Verify its answers independently.

## Run locally

Use Python 3.10 or later. From the repository root in Windows PowerShell, create
an isolated environment and install the CPU build.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev,research]"
python -m pytest -q
python -m examples.pinn
python -m examples.compare --steps 400 --seed 7 --output runs/seed7
```

On Linux, replace the activation line with `source .venv/bin/activate`.
The two oscillator examples use one CPU thread and generate their own data. Use
`--steps 5` for a quick pipeline check. The comparison writes model weights,
configuration and metrics to the selected directory. Reusing a directory
overwrites its outputs. TensorFlow is unnecessary for these experiments.

## Original model components

| Component | What it computes | Scope |
| --- | --- | --- |
| [TokenTransformer](blackstar/transformer.py) | Next-token logits with tied input/output embeddings | Unpadded token IDs, learned positions, causal attention |
| [StateTransformer](blackstar/transformer.py) | State increments and autoregressive trajectories | Fixed time step and sliding context |
| [OscillatorPINN](blackstar/fields.py) | A scalar trajectory and its second-order equation residual | Hard initial conditions, dimensionless unit oscillator |
| [HamiltonianNet](blackstar/mechanics.py) | Canonical flow from a learned scalar energy | Autonomous dynamics, state ordered as all q followed by all p |
| [MechanicalLagrangian](blackstar/mechanics.py) | Velocity and acceleration from learned potential and masses | Positive constant diagonal mass, no damping |
| [PairwiseForce](blackstar/mechanics.py) | Central forces from squared pair distances | Identical particles, quadratic cost in particle count |
| [DeepONet](blackstar/fields.py) | Scalar field values from input function samples and query coordinates | Shared query grid across each batch |
| [EquationLibrary](blackstar/fields.py) | Coefficients of explicit terms in a scalar equation of motion | Eight prescribed basis functions, no proof search |

Use `torch.no_grad()` for evaluation of derivative-based models. They temporarily
enable differentiation of the inputs internally. Avoid `torch.inference_mode()` for
those calls. Continuous conservation of learned H does not guarantee that H is
the true energy or that a discrete integrator preserves it.

## Original oscillator experiment

For the unit oscillator, q' = p and p' = -q. We sample the exact solution
(q,p) = A (cos(t+φ), -sin(t+φ)) with a time step of 0.1.
[The comparison script](examples/compare.py) pairs two copies of the same
transformer with identical initial weights, batches and optimizer settings.
The baseline minimizes next-state MSE. The guided copy adds the mean squared
implicit midpoint defect and 0.1 times the MSE of the energy change.

For z = (q,p), f(z) = (p,-q) and E = (q²+p²)/2, the defect is
`z_next - z - dt * f((z + z_next)/2)`. It is an approximation with a local
error of order dt³ on the exact solution. The guidance acts on continuous
predictions. There is no gradient through sampled text.

Training uses amplitudes in [0.5, 1), 32 trajectories per update and 16 input
states. Evaluation starts from one exact state at each of 32 evenly spaced phases,
then feeds predictions back for 64 steps. State RMSE averages over both
coordinates, phases and steps before taking the square root. Energy error is
the mean absolute fractional deviation from the initial energy.

### Pilot results

Mean ± sample standard deviation across [five paired runs](results/oscillator.json)
with seeds 7 through 11, 400 updates each, Python 3.12 and PyTorch 2.16.0+cpu.

| Amplitude | Model | State RMSE | Relative energy error |
| --- | --- | ---: | ---: |
| 0.75 (in range) | Baseline | 0.0323 ± 0.0260 | 6.85% ± 7.41% |
| 0.75 | Guided | 0.0350 ± 0.0178 | 7.68% ± 3.86% |
| 1.25 (outside range) | Baseline | 0.2271 ± 0.1837 | 27.80% ± 29.44% |
| 1.25 | Guided | 0.1583 ± 0.1392 | 17.06% ± 18.23% |

The guided model had lower out-of-range RMSE for four of five seeds. The
spread is large, and both objectives encode nearly the same transition for
this linear system. One amplitude shift cannot establish a general benefit.
[Follow-up experiments](EXPERIMENTS.md) add a linear control, separate the two
penalties and test a nonlinear oscillator.

To repeat all five runs in PowerShell:

```powershell
7..11 | ForEach-Object { python -m examples.compare --seed $_ --output "runs/seed$_" }
```

### A second route to the same solution

[The PINN example](examples/pinn.py) fits x'' + x = 0 on [0, π] at 64 points
using L-BFGS. Writing x(t) = 1 + t² N(t) fixes x(0) = 1 and x'(0) = 0
for any smooth network N. Only the residual enters training. The example
compares x to cos(t) on a separate 256-point grid after fitting.

## Load a local checkpoint

```python
import torch
from blackstar import StateTransformer

saved = torch.load("runs/seed7/guided.pt", map_location="cpu", weights_only=True)
model = StateTransformer(**saved["config"])
model.load_state_dict(saved["state_dict"])
model.eval()
with torch.no_grad():
    trajectory = model.rollout(torch.tensor([[[1.0, 0.0]]]), steps=64)
print(trajectory.shape)  # [1, 64, 2]
```

These original oscillator checkpoints contain inference weights. To reproduce training, rerun the seeded
script. Floating-point results can vary across platforms and PyTorch versions.
