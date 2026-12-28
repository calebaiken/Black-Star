# Black Star

Black Star is a PyTorch research project for a future Polyloquy scientific agent.
**Version 0.4.0 · Verification** checks mathematical steps, domain restrictions
and physical claims locally on CPU. Try the [lost-root example](configs/verify_v3.json)
or read the [verification study](VERIFICATION.md). It includes claims the checker
could not decide and gaps found outside the benchmark.

The [Dynamics audit](AUDIT_V03.md) and [research report](RESEARCH.md) cover
the experiments, including the failure of both Nano models to transfer to
unseen powers. See also the
[architecture notes](ARCHITECTURE.md), [physics protocols](BENCHMARKS.md),
[development state](PROJECT_STATE.json) and [references](REFERENCES.md).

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

The 12-step run is for pipeline testing. It can produce undecodable answers.
Use a fresh folder, or append `--resume` with the same configuration and runtime.
Use `python -m blackstar --help` for all commands. The example below retains the
v0.2 data and training procedure. Its checkpoint format belongs to `examples.ask`.

[Architecture](ARCHITECTURE.md) · [Measured results](EXPERIMENTS.md) · [Roadmap](ROADMAP.md)

## Try Black Star Nano

After installing the package below, train the staged curriculum and try a derivative.

```powershell
python -m examples.nano --schedule curriculum --output runs/curriculum
python -m examples.ask runs/curriculum/nano.pt "diff 3*x**4+5" --reference "12*x**3"
```

With the separate checkpoint archive, extract the included runs folder into the
repository root and skip training. The staged pilot got 208 of 225 held-out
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
python -m pip install numpy -e ".[dev]"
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

## First experiment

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

Checkpoints contain inference weights. To reproduce training, rerun the seeded
script. Floating-point results can vary across platforms and PyTorch versions.
