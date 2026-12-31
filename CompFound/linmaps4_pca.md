# PCA reconstruction

Principal component analysis (PCA) is the case where the transpose really is the inverse. The basis is orthonormal by construction, so levels 1 and 2 of the [reconstruction hierarchy](linmaps2_reconstruction.md) coincide. That makes PCA the cleanest example of "encode, then decode with the same weights."

:::{admonition} Ways to run this page's code
:class: seealso
- **In your browser, nothing to install:** open the [Python lab for this page](labs/linmaps4_pca_python.ipynb) and click the **⏻ power icon** at the top right. Run the cells from top to bottom.
- **In the cloud:** [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/torwager/ComputationalFoundations/blob/main/CompFound/labs/linmaps4_pca_python.ipynb) · [![Open in MATLAB Online](https://www.mathworks.com/images/responsive/global/open-in-matlab-online.svg)](https://matlab.mathworks.com/open/github/v1?repo=torwager/ComputationalFoundations&file=CompFound/matlab_code/linmaps4_pca.m) (MATLAB Online needs a MathWorks account)
- The **MATLAB** and **Python** tabs below show the same steps. They are static previews: the code runs in the lab or in MATLAB. The two languages draw different random numbers, so their printed values differ a little.
:::

## Encode and decode

Take centered data $X$ ($n \times p$) with singular value decomposition $X = USV^T$ (see the [SVD page](svd.ipynb)). The columns of $V$ are the principal directions. They are the eigenvectors of $X^TX$, and therefore of $\text{cov}(X)$. Keep the first $k$ and call them $V_k$ ($p \times k$).

**Encode.** Project each observation onto the $k$ directions to get its scores:

$$z = V_k^Tx \qquad\qquad Z = XV_k \quad (n \times k)$$

**Decode.** Map the scores back to predictor space with the same matrix:

$$\hat{x} = V_kz = V_kV_k^Tx \qquad\qquad \hat{X} = XV_kV_k^T$$

In the notation of the previous pages, $V_k$ plays the role of the weights $B$, and the scores $Z$ play the role of the model output $\hat{Y}$.

## Why the transpose is enough here

The columns of $V_k$ are orthonormal:

$$V_k^TV_k = I_k$$

Three things follow.

- **The transpose is the pseudoinverse.** $V_k^+ = (V_k^TV_k)^{-1}V_k^T = V_k^T$. No Gram-matrix correction is needed.
- **$V_kV_k^T$ is a true projector.** It is symmetric and idempotent, the hat matrix for the subspace spanned by $V_k$.
- **The scores are regression coefficients.** $z = V_k^Tx$ is the least-squares solution for writing $x$ as a combination of the columns of $V_k$.

Note the asymmetry again. $V_k^TV_k = I_k$ exactly, but $V_kV_k^T \neq I_p$ unless $k = p$. Encoding then decoding loses whatever lies outside the $k$-dimensional subspace.

## Why these directions

Any orthonormal basis $Q$ ($p \times k$) gives a valid projector $QQ^T$. What is special about $V_k$ is the Eckart–Young theorem (1936): among all rank-$k$ reconstructions of $X$, the one from the top $k$ singular directions has the smallest squared error. That error equals the sum of the discarded squared singular values:

$$\lVert X - XV_kV_k^T \rVert_F^2 = \sum_{i > k} s_i^2$$

Since $s_i^2/(n-1)$ is the variance along component $i$, this is the familiar statement that PCA keeps the directions of greatest variance.

## A basis that is not orthonormal

Suppose you have a basis $B$ for the same subspace whose columns are not orthonormal. This happens with factor loadings after an oblique rotation, with ICA components, or with any learned dictionary. Then:

- $BB^T$ is no longer a projector. Level 1 fails.
- $B(B^TB)^{-1}B^T$ is the projector, and it equals $V_kV_k^T$ if $B$ spans the same subspace. Level 2 repairs it.

The correction $(B^TB)^{-1}$ is the same one that turns $X^T$ into $X^+$ in regression.

## Tied weights and the linear autoencoder

A **linear autoencoder** is a network that encodes $x$ into $k$ hidden units and decodes it back, trained to minimize reconstruction error. With **tied weights**, the decoder is constrained to be the transpose of the encoder:

$$\hat{x} = WW^Tx \qquad\qquad \text{minimize} \;\; \lVert X - XWW^T \rVert_F^2 \;\; \text{over } W \; (p \times k)$$

The best $W$ has orthonormal columns spanning the same subspace as $V_k$. The network learns PCA, up to a rotation within the subspace. With untied weights the linear autoencoder still recovers the same subspace (Baldi & Hornik, 1989).

This is the sense in which a tied-weights model "wants" its weights to be orthonormal. When it is free to learn them for reconstruction, it makes the transpose a correct inverse. When the weights are trained for some other purpose, as in a language model, there is no such guarantee. See the [logit lens page](linmaps7_logit_lens.md).

## Worked example

::::{tab-set}
:::{tab-item} MATLAB
:sync: matlab
```matlab
rng(4);
n = 300;  p = 8;  k = 2;

% Data with two strong latent dimensions plus noise
Z_true = randn(n, k) .* [3 2];
X = Z_true * randn(k, p) + 0.3 * randn(n, p);
X = X - mean(X);

[U, S, V] = svd(X, 'econ');
Vk = V(:, 1:k);

scores = X * Vk;              % encode: n x k
Xhat   = scores * Vk';        % decode with the transpose
P      = Vk * Vk';            % p x p projector onto the principal subspace

assert(norm(Vk' * Vk - eye(k)) < 1e-10)      % orthonormal columns
assert(norm(pinv(Vk) - Vk') < 1e-10)         % transpose = pseudoinverse
assert(norm(P * P - P) < 1e-10)              % idempotent
fprintf('norm(Vk*Vk'' - I) = %.2f  (not the identity: rank %d of %d)\n', ...
    norm(P - eye(p)), rank(P), p);
```

Output:

```text
norm(Vk*Vk' - I) = 1.00  (not the identity: rank 2 of 8)
```
:::
:::{tab-item} Python
:sync: python
```python
import numpy as np
from numpy.linalg import norm, solve, pinv, svd, eigh, matrix_rank
from scipy.linalg import orth, subspace_angles

rng = np.random.default_rng(14)
n, p, k = 300, 8, 2

# Data with two strong latent dimensions plus noise
Z_true = rng.standard_normal((n, k)) * np.array([3, 2])
X = Z_true @ rng.standard_normal((k, p)) + 0.3 * rng.standard_normal((n, p))
X = X - X.mean(axis=0)

U, s, Vt = svd(X, full_matrices=False)
V  = Vt.T
Vk = V[:, :k]

scores = X @ Vk               # encode: n x k
Xhat   = scores @ Vk.T        # decode with the transpose
P      = Vk @ Vk.T            # p x p projector onto the principal subspace

assert norm(Vk.T @ Vk - np.eye(k)) < 1e-10   # orthonormal columns
assert norm(pinv(Vk) - Vk.T) < 1e-10         # transpose = pseudoinverse
assert norm(P @ P - P) < 1e-10               # idempotent
print(f"norm(Vk@Vk' - I) = {norm(P - np.eye(p), 2):.2f}  (not the identity: rank {matrix_rank(P)} of {p})")
```

Output:

```text
norm(Vk@Vk' - I) = 1.00  (not the identity: rank 2 of 8)
```
:::
::::

Eckart–Young, and the link to the covariance matrix:

::::{tab-set}
:::{tab-item} MATLAB
:sync: matlab
```matlab
s = diag(S);
err_pca = norm(X - Xhat, 'fro')^2;
assert(abs(err_pca - sum(s(k+1:end).^2)) < 1e-6)
fprintf('Variance explained by %d components: %.3f\n', k, 1 - err_pca / norm(X, 'fro')^2);

% Principal directions are eigenvectors of cov(X); eigenvalues are s^2/(n-1)
[Vc, D] = eig(cov(X));
[evals, order] = sort(diag(D), 'descend');
assert(norm(evals - s.^2 / (n - 1)) < 1e-8)
assert(subspace(Vc(:, order(1:k)), Vk) < 1e-6)

% Any other orthonormal basis is a valid projector but reconstructs worse
Qr = orth(randn(p, k));
err_rand = norm(X - X * (Qr * Qr'), 'fro')^2;
fprintf('Reconstruction error: PCA basis %.1f, random orthonormal basis %.1f\n', err_pca, err_rand);
```

Output:

```text
Variance explained by 2 components: 0.993
Reconstruction error: PCA basis 160.3, random orthonormal basis 21075.0
```
:::
:::{tab-item} Python
:sync: python
```python
err_pca = norm(X - Xhat, 'fro')**2
assert abs(err_pca - np.sum(s[k:]**2)) < 1e-6
print(f"Variance explained by {k} components: {1 - err_pca / norm(X, 'fro')**2:.3f}")

# Principal directions are eigenvectors of cov(X); eigenvalues are s^2/(n-1)
evals, Vc = eigh(np.cov(X, rowvar=False))
order = np.argsort(evals)[::-1]
assert norm(evals[order] - s**2 / (n - 1)) < 1e-8
assert subspace_angles(Vc[:, order[:k]], Vk).max() < 1e-6

# Any other orthonormal basis is a valid projector but reconstructs worse
Qr = orth(rng.standard_normal((p, k)))
err_rand = norm(X - X @ (Qr @ Qr.T), 'fro')**2
print(f"Reconstruction error: PCA basis {err_pca:.1f}, random orthonormal basis {err_rand:.1f}")
```

Output:

```text
Variance explained by 2 components: 0.997
Reconstruction error: PCA basis 159.7, random orthonormal basis 41064.4
```
:::
::::

A non-orthonormal basis for the same subspace:

::::{tab-set}
:::{tab-item} MATLAB
:sync: matlab
```matlab
Bn = Vk * [2 1; 0 0.5];                      % same subspace, columns not orthonormal
P1 = Bn * Bn';                               % level 1: transpose
P2 = Bn * ((Bn' * Bn) \ Bn');                % level 2: with the Gram correction

fprintf('Level 1: norm(P1*P1 - P1) = %.2f  (not a projector)\n', norm(P1 * P1 - P1));
assert(norm(P2 - P) < 1e-10)                 % level 2 recovers the PCA projector
```

Output:

```text
Level 1: norm(P1*P1 - P1) = 20.47  (not a projector)
```
:::
:::{tab-item} Python
:sync: python
```python
Bn = Vk @ np.array([[2, 1], [0, 0.5]])       # same subspace, columns not orthonormal
P1 = Bn @ Bn.T                               # level 1: transpose
P2 = Bn @ solve(Bn.T @ Bn, Bn.T)             # level 2: with the Gram correction

print(f"Level 1: norm(P1@P1 - P1) = {norm(P1 @ P1 - P1, 2):.2f}  (not a projector)")
assert norm(P2 - P) < 1e-10                  # level 2 recovers the PCA projector
```

Output:

```text
Level 1: norm(P1@P1 - P1) = 20.47  (not a projector)
```
:::
::::

A tied-weights linear autoencoder trained by gradient descent finds the PCA subspace:

::::{tab-set}
:::{tab-item} MATLAB
:sync: matlab
```matlab
W  = 0.1 * randn(p, k);                      % small random starting weights
lr = 1e-4;
for it = 1:5000
    E    = X - X * (W * W');                 % reconstruction error
    grad = -2 * (X' * E * W + E' * X * W);   % gradient of norm(E,'fro')^2 w.r.t. W
    W    = W - lr * grad / n;
end

fprintf('Angle between autoencoder and PCA subspaces: %.4f radians\n', subspace(W, Vk));
fprintf('norm(W''W - I) = %.4f  (the learned weights are orthonormal)\n', norm(W' * W - eye(k)));
assert(subspace(W, Vk) < 1e-3)
assert(abs(norm(X - X * (W * W'), 'fro')^2 - err_pca) < 1e-3 * err_pca)
disp('All identities on this page verified.')
```

Output:

```text
Angle between autoencoder and PCA subspaces: 0.0000 radians
norm(W'W - I) = 0.0000  (the learned weights are orthonormal)
All identities on this page verified.
```
:::
:::{tab-item} Python
:sync: python
```python
W  = 0.1 * rng.standard_normal((p, k))       # small random starting weights
lr = 1e-4
for it in range(5000):
    E    = X - X @ (W @ W.T)                 # reconstruction error
    grad = -2 * (X.T @ E @ W + E.T @ X @ W)  # gradient of norm(E, 'fro')**2 w.r.t. W
    W    = W - lr * grad / n

angle = subspace_angles(W, Vk).max()
print(f"Angle between autoencoder and PCA subspaces: {angle:.4f} radians")
print(f"norm(W'W - I) = {norm(W.T @ W - np.eye(k), 2):.4f}  (the learned weights are orthonormal)")
assert angle < 1e-3
assert abs(norm(X - X @ (W @ W.T), 'fro')**2 - err_pca) < 1e-3 * err_pca
print("All identities on this page verified.")
```

Output:

```text
Angle between autoencoder and PCA subspaces: 0.0000 radians
norm(W'W - I) = 0.0000  (the learned weights are orthonormal)
All identities on this page verified.
```
:::
::::

## Summary

- PCA encodes with $V_k^T$ and decodes with $V_k$. Because $V_k^TV_k = I$, the transpose is the pseudoinverse and $V_kV_k^T$ is an exact projector.
- $V_k$ is the best rank-$k$ basis in the least-squares sense (Eckart–Young).
- For a non-orthonormal basis $B$, use $B(B^TB)^{-1}B^T$.
- A tied-weights linear autoencoder learns the PCA subspace.

## Activity

1. PCA scores are uncorrelated. Verify that `cov(scores)` is diagonal, and that `cov(X * Bn)` is not.
2. Compare PCA reconstruction with the Haufe-style reconstruction from the [reconstruction page](linmaps2_reconstruction.md), using `Vk` as the weights `B`. Are they the same here? Explain using the formula $A = \text{cov}(X)B(B^T\text{cov}(X)B)^{-1}$ and the fact that the columns of $V_k$ are eigenvectors of $\text{cov}(X)$.

Code for this page: MATLAB script [linmaps4_pca.m](matlab_code/linmaps4_pca.m) · Python lab [linmaps4_pca_python.ipynb](labs/linmaps4_pca_python.ipynb)

## References

- Baldi, P., & Hornik, K. (1989). Neural networks and principal component analysis: Learning from examples without local minima. *Neural Networks, 2*(1), 53–58.
- Eckart, C., & Young, G. (1936). The approximation of one matrix by another of lower rank. *Psychometrika, 1*(3), 211–218.
