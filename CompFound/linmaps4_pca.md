# PCA reconstruction

Principal component analysis (PCA) is the case where the transpose really is the inverse. The basis is orthonormal by construction, so levels 1 and 2 of the [reconstruction hierarchy](linmaps2_reconstruction.md) coincide. That makes PCA the cleanest example of "encode, then decode with the same weights."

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

## MATLAB example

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

Eckart–Young, and the link to the covariance matrix:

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

A non-orthonormal basis for the same subspace:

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

A tied-weights linear autoencoder trained by gradient descent finds the PCA subspace:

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

## Summary

- PCA encodes with $V_k^T$ and decodes with $V_k$. Because $V_k^TV_k = I$, the transpose is the pseudoinverse and $V_kV_k^T$ is an exact projector.
- $V_k$ is the best rank-$k$ basis in the least-squares sense (Eckart–Young).
- For a non-orthonormal basis $B$, use $B(B^TB)^{-1}B^T$.
- A tied-weights linear autoencoder learns the PCA subspace.

## Activity

1. PCA scores are uncorrelated. Verify that `cov(scores)` is diagonal, and that `cov(X * Bn)` is not.
2. Compare PCA reconstruction with the Haufe-style reconstruction from the [reconstruction page](linmaps2_reconstruction.md), using `Vk` as the weights `B`. Are they the same here? Explain using the formula $A = \text{cov}(X)B(B^T\text{cov}(X)B)^{-1}$ and the fact that the columns of $V_k$ are eigenvectors of $\text{cov}(X)$.

Script for this page: [linmaps4_pca.m](matlab_code/linmaps4_pca.m)

## References

- Baldi, P., & Hornik, K. (1989). Neural networks and principal component analysis: Learning from examples without local minima. *Neural Networks, 2*(1), 53–58.
- Eckart, C., & Young, G. (1936). The approximation of one matrix by another of lower rank. *Psychometrika, 1*(3), 211–218.
