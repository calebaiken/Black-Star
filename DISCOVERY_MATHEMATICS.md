# Exact mathematics in the discovery experiments

## Partitions and Euler factors

Work in the formal ring of integer power series in q. Each color is independent. A free size s contributes the unit-denominator factor 1/(1−qˢ). A cap m contributes 1+qˢ+…+qᵐˢ = (1−q⁽ᵐ⁺¹⁾ˢ)/(1−qˢ). Multiplying the factors enumerates allowed choices by total weight. Modular restrictions first select the allowed sizes from a finite interval. Independent colors of the same size add to its exponent.

Write F(q) = ∏ₛ(1−qˢ)⁻ᵃˢ with constant coefficient 1. The smallest index at which two finite exponent vectors differ also changes the first remaining coefficient at that index. This gives a triangular reconstruction. After recovering exponents below n, read the qⁿ coefficient of the residual series as aₙ, then multiply the residual by (1−qⁿ)ᵃⁿ. The implementation uses forward/backward integer updates according to the sign. Equivalently, logarithmic differentiation gives qF′/F = ∑ₙ bₙqⁿ with bₙ = ∑_{s|n} s aₛ. For coefficients f₀=1, comparing coefficients of qF′ = F∑bₙqⁿ yields n fₙ = ∑_{j=1}ⁿ bⱼ fₙ₋ⱼ. A finite prefix determines exponents only through its last index.

The independent count uses one dynamic-programming pass per allowed size. For a free color add the updated count at n−s. For a capped color also subtract the previous-color count at n−(m+1)s. The grader first compares observed coefficients, then independently generated coefficients through degree 64. For final acceptance it multiplies both sides by the finite products of their unit denominators and compares all integer polynomial coefficients. A delayed cap can pass both finite screens and fail this equality.

For Glaisher's identity, multiplying (1−qᵐˢ)/(1−qˢ) for all positive s cancels the denominator factors indexed by multiples of m. Thus multiplicity less than m and parts indivisible by m have equal series. Euler's odd/distinct identity is m=2. The two Rogers–Ramanujan fixtures compare counts with gaps at least two and smallest part respectively 1 or 2 with parts congruent to ±1 or ±2 modulo 5. For maximum allowed size p, omitting p preserves the previous count; using p leaves a partition of n−p with maximum at most p−2. The tests verify coefficients through 24 and make no machine-proof claim for the infinite identities.

## First integrals, coordinates and independence

For an autonomous polynomial field ż = F(z), the chain rule gives dH/dt = ∇H·F. In the full plane an identically zero polynomial Lie derivative certifies conservation along all differentiable solutions on their interval of existence. Evaluation at finitely many points can refute conservation. Universal acceptance requires exact coefficient cancellation. With a rational H=N/D the numerator of its Lie derivative is D(∇N·F)−N(∇D·F). The original guard D≠0 survives cancellation. Constants, the zero expression and identically zero denominators are inadmissible. For example x/y is conserved under (ẋ,ẏ)=(x,y) wherever y≠0.

Plant a nonconstant polynomial H and choose F=g(x,y)(∂ᵧH,−∂ₓH), with positive polynomial speed g. The Lie derivative vanishes by antisymmetry. For a public monomial basis φⱼ and coefficients cⱼ, each observed velocity produces the linear equation ∑ⱼ cⱼ ∇φⱼ(zᵢ)·F(zᵢ)=0. Exact rational nullspace reconstruction supplies hypotheses. A sampled null vector can be spurious, and a basis can omit the plant. Each reconstructed grammar word still goes through the same independent grader.

Under an invertible linear coordinate change u=Tz, the conjugate field is Fᵤ(u)=T F(T⁻¹u) and Hᵤ(u)=H(T⁻¹u). For the shear u=x+y, v=y, the harmonic field becomes (−u+2v,−u+v) and twice its energy becomes (u−v)²+v². The Duffing example uses ẍ=−x−x³ and H=ẋ²/2+x²/2+x⁴/4. Adding even a small nonzero damping term produces a nonzero exact residual.

In two variables, the polynomial determinant HₓKᵧ−HᵧKₓ tests generic functional independence: a nonzero polynomial is nonzero on an open set. Consequently H and H² are dependent. On a nonzero planar field, two independent first integrals cannot both constrain the same nonstationary patch. Counting planted recoveries, first integrals independent within a submission set, and invariants independent of the plant answers three different questions.

## Learning objectives

For a target signed atom mask y and known length l, the new transfer study minimizes mean binary cross entropy with logits for the 24 atom positions plus categorical cross entropy for the three lengths. Scoring a legal program sums its active atom logits and its length logit. These are the program-dependent terms of independent Bernoulli plus categorical log likelihood. This factorization supplies the search grammar and imposes a strong conditional-independence approximation.

The older representation comparison added squared distance between observation and symbolic latents, or squared prediction error to a stop-gradient target. A per-coordinate variance penalty discouraged collapse. Effective rank is exp of the entropy of the normalized covariance eigenvalues. A finite positive rank does not by itself show better discovery. The new transfer experiment isolates the shared numerical encoder. It does not train a new JEPA objective.
