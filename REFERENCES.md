# Scientific references

These papers describe established techniques underlying the experiments.
The small architectures, task partitions, weighting rules and experiments are
project-specific implementations. None of these citations establishes the
performance of Black Star.

- Vaswani et al. (2017), [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
- Su et al., [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864).
- Zhang and Sennrich (2019), [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467).
- Shazeer (2020), [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202).
- Loshchilov and Hutter, [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101).
- Bengio et al. (2009), [Curriculum Learning](https://doi.org/10.1145/1553374.1553380).
- Raissi, Perdikaris and Karniadakis (2019), [Physics-informed neural networks](https://doi.org/10.1016/j.jcp.2018.10.045).
- Kingma and Welling, [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114).
- Blundell et al., [Weight Uncertainty in Neural Networks](https://arxiv.org/abs/1505.05424).
- Chen et al., [Neural Ordinary Differential Equations](https://arxiv.org/abs/1806.07366).
- Gilmer et al., [Neural Message Passing for Quantum Chemistry](https://arxiv.org/abs/1704.01212).
- Li et al., [Fourier Neural Operator for Parametric Partial Differential Equations](https://arxiv.org/abs/2010.08895).
- Greydanus, Dzamba and Yosinski, [Hamiltonian Neural Networks](https://arxiv.org/abs/1906.01563).
- Brunton, Proctor and Kutz (2016), [Discovering governing equations from data by sparse identification of nonlinear dynamical systems](https://doi.org/10.1073/pnas.1517384113).
- PyTorch, [scaled dot product attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
  and [reproducibility notes](https://docs.pytorch.org/docs/stable/notes/randomness.html).

## Verification and reference tooling

- SciPy, [solve_ivp and the DOP853 solver](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html),
  the adaptive reference used in the Dynamics audit.
- SymPy, [assumptions](https://docs.sympy.org/latest/guides/assumptions.html)
  and [polynomials](https://docs.sympy.org/latest/modules/polys/reference.html).
- Python, [abstract syntax trees](https://docs.python.org/3/library/ast.html)
  and [resource limits](https://docs.python.org/3/library/resource.html).
- JSON Schema [Draft 2020-12](https://json-schema.org/draft/2020-12)
  and [python-jsonschema validation](https://python-jsonschema.readthedocs.io/en/stable/validate/).
- BIPM, [SI Brochure](https://www.bipm.org/en/publications/si-brochure),
  base units and exact defining constants.

## Mathematical Transfer and follow-up methods

* Trask, Hill, Reed, Rae, Dyer and Blunsom (2018),
  [Neural Arithmetic Logic Units](https://arxiv.org/abs/1808.00508).
  Compare the [author-linked PyTorch implementation](https://github.com/iamtrask/NALU-pytorch/blob/92b0f2e9c3fc968be61db8d596d1d8f80095f32d/models/nalu.py).
  Our NALU uses a shared accumulator and the log of absolute magnitudes.
* Madsen and Johansen (ICLR 2020),
  [Neural Arithmetic Units](https://arxiv.org/abs/2001.05016).
  The authors' [paper source](https://github.com/AndreasMadsen/stable-nalu/blob/b3296ace137ffa4854edeef3759f1578b7650210/paper/sections/methods.tex)
  gives the gated NALU equations, the additive and multiplicative units,
  parameter constraints and sparsity penalty. The fixed output roles,
  target scaling and study-specific schedule are Black Star choices.
* Cranmer et al. (2020),
  [Lagrangian Neural Networks](https://arxiv.org/abs/2003.04630).
  See the authors' [equations and examples](https://github.com/MilesCranmer/lagrangian_nns)
  and the companion [Hamiltonian implementation](https://github.com/greydanus/hamiltonian-nn).
  Here the mechanical Lagrangian has a restricted kinetic term. This is
  a narrower model than an arbitrary differentiable Lagrangian.
* Yu et al. (2020), [Gradient Surgery for Multi-Task Learning](https://arxiv.org/abs/2001.06782).
  The [original projection](https://github.com/tianheyu927/PCGrad/tree/c5fbd7c856526373828074f06875230f7f3ee79e)
  motivated a one-sided adaptation that preserves the data gradient.
* Lu, Jin, Pang, Zhang and Karniadakis (2021),
  [Learning nonlinear operators via DeepONet based on the universal approximation theorem of operators](https://doi.org/10.1038/s42256-021-00302-5).
  See the [authors' study](https://github.com/lululxvi/deeponet).
* Lei, G'Sell, Rinaldo, Tibshirani and Wasserman (2018),
  [Distribution-Free Predictive Inference for Regression](https://www.stat.cmu.edu/~ryantibs/papers/conformal.pdf)
  and [authors' reproducibility materials](https://github.com/ryantibs/conformal/tree/master/lei2018).
  For the finite-sample rank convention see Angelopoulos and Bates,
  [A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification](https://arxiv.org/abs/2107.07511).
  The maximum standardized residual across a field is the choice here.
* SciPy documentation for [adaptive quadrature](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.quad.html),
  [bounded scalar minimization](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize_scalar.html)
  and [bracketed roots](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.brentq.html).
  The [pilot protocol](PILOT_PROTOCOL.md) fixes the synthetic detector settings.
  The [derivations and limits](BENCHMARKS.md) give the independent checks.

The arithmetic study used the published methods source and author code.
The arXiv PDF host was unavailable in the study environment. Article links
identify the works. The study did not rerun the authors' original experiments.

## Geometry and structure-preserving learning

* Satorras, Hoogeboom and Welling (2021),
  [E(n) Equivariant Graph Neural Networks](https://arxiv.org/abs/2102.09844).
  The [authors' coordinate update](https://github.com/vgsatorras/egnn/blob/3c079e7267dad0aa6443813ac1a12425c3717558/models/egnn_clean/egnn_clean.py)
  combines relative vectors with scalar messages. The Black Star experiment
  uses a single shared neighborhood summary and a force readout.
* Schütt et al. (2017), [SchNet](https://papers.nips.cc/paper/6700-schnet-a-continuous-filter-convolutional-neural-network-for-modeling-quantum-interactions).
  See the [SchNetPack authors' implementation of energy gradients](https://github.com/atomistic-machine-learning/schnetpack/blob/69d26f3842a012f1f1e461ad7f1984d353843c8d/src/schnetpack/atomistic/response.py).
  Here the scalar potential is constructed from a small directed-edge network.
* SciPy [Jacobi elliptic functions](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.ellipj.html)
  and [incomplete elliptic integral of the first kind](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.ellipkinc.html).
  Both use the parameter m, equal to the squared elliptic modulus. The
  Duffing and pendulum solutions are cross-checked with DOP853.

## Predictive representations

- Assran et al. (2023), [Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture](https://arxiv.org/abs/2301.08243).
  The [authors’ training loop](https://github.com/facebookresearch/ijepa/blob/52c1ae95d05f743e000e8f10a1f3a79b10cff048/src/train.py#L295-L338)
  uses a stopped, normalized target, masked regions, smooth L1 and momentum updates.
- Bardes et al. (2024), [Revisiting Feature Prediction for Learning Visual Representations from Video](https://arxiv.org/abs/2404.08471).
  The [official implementation](https://github.com/facebookresearch/jepa/blob/51c59d518fc63c08464af6de585f78ac0c7ed4d5/app/vjepa/train.py#L419-L488)
  separates target and context passes and a momentum teacher.
  Black Star's normalized auxiliary forecast, observations, data and
  supervision are specific to this work.

## Structure, identification and reference checks

* The sparse controls use the library idea of Brunton, Proctor and Kutz
  above. Black Star enumerates small supports and checks coefficients
  by SVD. The histories already contain force measurements. This is a
  restricted regression problem with additional sign and rank gates.
* PyTorch 2.16 [singular values](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/linalg/__init__.py#L1899),
  SciPy 1.17 [DOP853](https://github.com/scipy/scipy/blob/v1.17.0/scipy/integrate/_ivp/ivp.py#L214)
  and [chi-squared distribution](https://github.com/scipy/scipy/blob/v1.17.0/scipy/stats/_continuous_distns.py#L1608)
  document the numerical primitives used for rank, independent trajectories
  and the conditional Gaussian residual sets.
* Python's [decimal rounding modes](https://github.com/python/cpython/blob/3.12/Doc/library/decimal.rst#L1568-L1579)
  support the second, outward-rounded enclosure calculation. The
  [decision argument](AUTONOMOUS_INTELLIGENCE_ARCHITECTURE.md#when-does-an-upward-recurrence-suffice)
  and the bounded-error assumptions are specific to the stored networks.
