# Black Star architecture

Version 0.2 has two executable paths. The mathematics path learns short answers.
The dynamics path predicts continuous states. Their losses are independent.

## Mathematics

1. [Academy](blackstar/academy.py) enumerates problems and checks the constructed labels with inverse arithmetic, rational substitution or symbolic differentiation. Each row carries a family, prompt, answer, derivation hint and split.
2. [The tokenizer](blackstar/tokenizer.py) preserves exact UTF-8, including whitespace, source code and LaTeX. Its 290 IDs cover four control tokens, 256 bytes and 30 fixed scientific fragments. Each digit has its own token. Byte fallback permits unfamiliar text without implying the model understands it.
3. [Nano](blackstar/nano.py) uses the existing causal token decoder with tied input and output weights. It consumes BOS, prompt, SEP, answer and EOS. Next-token targets cover the answer and EOS only. Right padding cannot affect an earlier prediction under causal attention. The derivation hint is excluded.
4. At evaluation the decoder gets only the prefix through SEP. It generates greedily up to 12 tokens including EOS. Exact text match and symbolic equivalence are recorded separately. Failure to decode or terminate counts against the score.
5. [SENTINEL](blackstar/sentinel.py) interprets a bounded expression grammar using explicit Python AST node checks and constructs exact SymPy expressions. It compares the proposed answer with the reference after generation. No verifier signal enters training.

### Physical quantities

`Dimension` carries seven integer exponents in kg, m, s, A, K, mol, cd order.
`Quantity` carries a rational magnitude in coherent SI units.
`Expression` couples an expression tree with its dimension and conservative complexity bounds.
The supported grammar includes declared symbols, bounded integer literals, unary minus, sums,
products, division by nonzero constants and positive literal powers up to 12.
Use `**` for powers. Calls, floating-point literals, variable denominators and general LaTeX
require other tools. Unsupported input is inconclusive.

```python
from blackstar.sentinel import ENERGY, MASS, VELOCITY, equivalent, same_dimensions

symbols = {"E": ENERGY, "m": MASS, "c": VELOCITY}
assert not same_dimensions("E", "m*c**3", symbols)
assert same_dimensions("E", "2*m*c**2", symbols)
assert not equivalent("2*m*c**2", "m*c**2", symbols)
```

These checks do not establish the validity of a physical law. Nano evaluation treats x as dimensionless.

## Continuous models

[Operators](blackstar/operators.py) extend the original [mechanics](blackstar/mechanics.py),
[fields](blackstar/fields.py) and [causal decoders](blackstar/transformer.py).

| Module | Input and output | Assumptions |
| --- | --- | --- |
| NeuralODE | [B,D] to [B,steps,D] | Autonomous learned derivatives, fixed-step RK4, excludes initial state |
| FourierOperator1d | [B,N,C] to [B,N,K] | Uniform periodic grid, shared low modes, real-valued fields |
| GaussianRegressor | [B,D] to a diagonal normal distribution | Predicts conditional noise, does not quantify uncertainty in weights |
| EnergyModel | [B,D] to [B] | Quadratic tail plus bounded correction, trained by pair ranking with supplied negatives |

The neural ODE has a measured rollout benchmark. The other three have numerical and gradient tests.
Their performance on scientific datasets remains unmeasured.

## Subsystem map

These are scientific responsibilities. Several share a model or a deterministic routine.

| Name | Available in 0.2 | Open work |
| --- | --- | --- |
| AXIOM | Typed expressions and a differentiable equation library | Derivation search and proof checking |
| LOGOS | Tokenizer and Nano short-answer decoder | Scientific text training |
| NOMOS | Oscillator PINN, DeepONet and Fourier operator | Multi-equation field validation |
| NOETHER | Equivariant central forces | Additional groups and learned symmetries |
| COSMOS | Neural ODE and autoregressive state prediction | Latent dynamics |
| ORACLE | Optional physics objectives on continuous predictions | Structured reasoning over proposed laws |
| EMPIRICA | Conditional Gaussian regression | Calibration on measurements |
| SENTINEL | Polynomial equivalence, dimensions and oscillator diagnostics | Assumption tracking and independent numerical checks |
| NEXUS | No learned router yet | Shared representations and a future Polyloquy adapter |
