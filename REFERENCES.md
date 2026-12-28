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
