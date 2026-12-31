# Running the map backward: reconstruction

A decoding model reads an outcome out of many predictors, for example a pain rating out of a brain image. This page asks the reverse question: given the model's output, what can we say about the predictors? The answer comes in three levels, and the same three levels reappear in every later page.

:::{admonition} Ways to run this page's code
:class: seealso
- **In your browser, nothing to install:** open the [Python lab for this page](labs/linmaps2_reconstruction_python.ipynb) and click the **⏻ power icon** at the top right. Run the cells from top to bottom.
- **In the cloud:** [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/torwager/ComputationalFoundations/blob/main/CompFound/labs/linmaps2_reconstruction_python.ipynb) · [![Open in MATLAB Online](https://www.mathworks.com/images/responsive/global/open-in-matlab-online.svg)](https://matlab.mathworks.com/open/github/v1?repo=torwager/ComputationalFoundations&file=CompFound/matlab_code/linmaps2_reconstruction.m) (MATLAB Online needs a MathWorks account)
- The **MATLAB** and **Python** tabs below show the same steps. They are static previews: the code runs in the lab or in MATLAB. The two languages draw different random numbers, so their printed values differ a little.
:::

## Setup

Take centered predictors $X$ ($n \times p$) and any fixed set of decoding weights $B$ ($p \times q$). The weights might come from regression, from a classifier, or from anywhere else. The model output is

$$\hat{Y} = XB \qquad (n \times q)$$

For a single observation with predictor vector $x$ ($p \times 1$), the output is $\hat{y} = B^Tx$ ($q \times 1$).

The forward map $B^T$ takes $p$ numbers down to $q$. Since $q < p$, information is lost and no backward map can restore it. Every reconstruction below has rank at most $q$. The question is which rank-$q$ reconstruction to use.

## Level 1: the transpose

The simplest backward map reuses the same weights:

$$\hat{x} = B\hat{y} \qquad\qquad \hat{X}_1 = \hat{Y}B^T$$

This is what a network with **tied weights** does: the decoder is the transpose of the encoder. Composing the two maps gives $\hat{x} = BB^Tx$.

It is an exact projection only if the columns of $B$ are orthonormal, $B^TB = I$. Otherwise $BB^T$ rescales and mixes. It can still be useful as a similarity score, which is how the [logit lens](linmaps7_logit_lens.md) uses it.

## Level 2: the pseudoinverse

Ask for a reconstruction that is consistent with the forward model, meaning that feeding $\hat{x}$ back through the model returns the same output: $B^T\hat{x} = \hat{y}$. Many vectors satisfy this. The shortest one is

$$\hat{x} = B(B^TB)^{-1}\hat{y} \qquad\qquad \hat{X}_2 = \hat{Y}(B^TB)^{-1}B^T = \hat{Y}B^+$$

The matrix $B(B^TB)^{-1}$ is the pseudoinverse of $B^T$. Composing forward and backward maps gives

$$\hat{x} = B(B^TB)^{-1}B^Tx$$

which is the orthogonal projection of $x$ onto the column space of $B$. It is the hat matrix from the [previous page](linmaps1_projection.md) with $B$ in the role of $X$.

Level 2 fixes the problem with level 1 by correcting for the scale and correlation of the weight vectors. When $B^TB = I$ the correction vanishes and the two levels are identical.

## Level 3: reverse regression

Level 2 inverts the model algebraically, but it knows nothing about the data. It treats all directions in predictor space alike. Real predictors are correlated and have different variances, and a good reconstruction should use that.

The best linear prediction of $X$ from $\hat{Y}$, in the least-squares sense, is the regression of $X$ on $\hat{Y}$:

$$A = X^T\hat{Y}(\hat{Y}^T\hat{Y})^{-1} \qquad\qquad \hat{X}_3 = \hat{Y}A^T$$

For one observation, $\hat{x} = A\hat{y}$. Here $A$ is $p \times q$, one column per outcome.

Substituting $\hat{Y} = XB$ and $X^TX = (n-1)\,\text{cov}(X)$ shows what $A$ contains. The factors of $(n-1)$ cancel:

$$A = \text{cov}(X)\,B\,\big(B^T\text{cov}(X)\,B\big)^{-1}$$

Compare this with level 2, $B(B^TB)^{-1}$. They have the same form, with $\text{cov}(X)$ inserted. If the predictors are uncorrelated with equal variance, $\text{cov}(X) \propto I$, the covariance cancels and level 3 reduces to level 2.

The matrix $A$ is the **Haufe transformation** of the weights $B$. The [next page](linmaps3_haufe.md) covers its interpretation.

Two properties are worth knowing:

- **Level 3 is also consistent with the forward model.** $B^TA = I_q$, so $B^T\hat{x} = \hat{y}$. Levels 2 and 3 both reproduce the output exactly. They differ in what else they assume about $x$.
- **Level 3 has the smallest reconstruction error** of any linear map from $\hat{Y}$ to $X$ on the data it was fit to. Level 2 has the smallest norm.

## The three levels side by side

| Level | Backward map $\hat{y} \mapsto \hat{x}$ | Uses | Reduces to the level above when |
|---|---|---|---|
| 1. Transpose | $B\hat{y}$ | $B$ only | |
| 2. Pseudoinverse | $B(B^TB)^{-1}\hat{y}$ | $B$ and its Gram matrix | $B^TB = I$ |
| 3. Reverse regression | $\text{cov}(X)B\big(B^T\text{cov}(X)B\big)^{-1}\hat{y}$ | $B$ and the data covariance | $\text{cov}(X) \propto I$ |

Each level needs more information than the last and is exact under weaker conditions.

## Worked example

::::{tab-set}
:::{tab-item} MATLAB
:sync: matlab
```matlab
rng(2);
n = 200;  p = 6;  q = 2;

% Correlated predictors with unequal variances
X = randn(n, p) * randn(p);
X = X - mean(X);

B    = randn(p, q);          % arbitrary decoding weights (not orthonormal)
Yhat = X * B;                % model output

% Level 1: transpose
X1 = Yhat * B';

% Level 2: pseudoinverse of the forward map
X2 = Yhat * pinv(B);         % = Yhat * inv(B'*B) * B'

% Level 3: reverse regression (Haufe patterns)
A  = (X' * Yhat) / (Yhat' * Yhat);
X3 = Yhat * A';

relerr = @(Xr) norm(X - Xr, 'fro')^2 / norm(X, 'fro')^2;
fprintf('Reconstruction error (proportion of variance in X not recovered)\n');
fprintf('  Level 1, transpose:          %8.3f\n', relerr(X1));
fprintf('  Level 2, pseudoinverse:      %8.3f\n', relerr(X2));
fprintf('  Level 3, reverse regression: %8.3f\n', relerr(X3));
```

Output:

```text
Reconstruction error (proportion of variance in X not recovered)
  Level 1, transpose:            10.787
  Level 2, pseudoinverse:         0.868
  Level 3, reverse regression:    0.542
```
:::
:::{tab-item} Python
:sync: python
```python
import numpy as np
from numpy.linalg import norm, inv, pinv
from scipy.linalg import orth, sqrtm

rng = np.random.default_rng(2)
n, p, q = 200, 6, 2

# Correlated predictors with unequal variances
X = rng.standard_normal((n, p)) @ rng.standard_normal((p, p))
X = X - X.mean(axis=0)

B    = rng.standard_normal((p, q))   # arbitrary decoding weights (not orthonormal)
Yhat = X @ B                         # model output

# Level 1: transpose
X1 = Yhat @ B.T

# Level 2: pseudoinverse of the forward map
X2 = Yhat @ pinv(B)                  # = Yhat @ inv(B.T @ B) @ B.T

# Level 3: reverse regression (Haufe patterns)
A  = (X.T @ Yhat) @ inv(Yhat.T @ Yhat)
X3 = Yhat @ A.T

def relerr(Xr):
    return norm(X - Xr, 'fro')**2 / norm(X, 'fro')**2

print("Reconstruction error (proportion of variance in X not recovered)")
print(f"  Level 1, transpose:          {relerr(X1):8.3f}")
print(f"  Level 2, pseudoinverse:      {relerr(X2):8.3f}")
print(f"  Level 3, reverse regression: {relerr(X3):8.3f}")
```

Output:

```text
Reconstruction error (proportion of variance in X not recovered)
  Level 1, transpose:            20.491
  Level 2, pseudoinverse:         0.609
  Level 3, reverse regression:    0.451
```
:::
::::

Level 1 can have an error far above 1, because the transpose applies the wrong scale. With $q = 2$ outcomes and $p = 6$ predictors, even level 3 cannot recover everything.

Now check the properties claimed above:

::::{tab-set}
:::{tab-item} MATLAB
:sync: matlab
```matlab
% Levels 2 and 3 are consistent with the forward model; level 1 is not
assert(norm(X2 * B - Yhat) < 1e-8)
assert(norm(X3 * B - Yhat) < 1e-8)
fprintf('Level 1 fed back through the model misses Yhat by %.1f\n', norm(X1 * B - Yhat));

% B'A = I
assert(norm(B' * A - eye(q)) < 1e-10)

% The covariance form of A
C = cov(X);
assert(norm(A - C * B / (B' * C * B)) < 1e-8)

% Level 2 has the smaller norm, level 3 the smaller error
assert(norm(X2, 'fro') <= norm(X3, 'fro'))
assert(relerr(X3) <= relerr(X2))
```

Output:

```text
Level 1 fed back through the model misses Yhat by 1524.9
```
:::
:::{tab-item} Python
:sync: python
```python
# Levels 2 and 3 are consistent with the forward model; level 1 is not
assert norm(X2 @ B - Yhat) < 1e-8
assert norm(X3 @ B - Yhat) < 1e-8
print(f"Level 1 fed back through the model misses Yhat by {norm(X1 @ B - Yhat, 2):.1f}")

# B'A = I
assert norm(B.T @ A - np.eye(q)) < 1e-10

# The covariance form of A
C = np.cov(X, rowvar=False)
assert norm(A - C @ B @ inv(B.T @ C @ B)) < 1e-8

# Level 2 has the smaller norm, level 3 the smaller error
assert norm(X2, 'fro') <= norm(X3, 'fro')
assert relerr(X3) <= relerr(X2)
```

Output:

```text
Level 1 fed back through the model misses Yhat by 1027.6
```
:::
::::

And the conditions under which the levels coincide:

::::{tab-set}
:::{tab-item} MATLAB
:sync: matlab
```matlab
% (a) Orthonormal weights: level 1 = level 2
Bo = orth(B);                               % same column space, Bo'*Bo = I
Yo = X * Bo;
assert(norm(Yo * Bo' - Yo * pinv(Bo)) < 1e-10)

% (b) Whitened predictors: level 2 = level 3
Xw = X / sqrtm(C);                          % now cov(Xw) = I
assert(norm(cov(Xw) - eye(p)) < 1e-8)
Yw = Xw * B;
Aw = (Xw' * Yw) / (Yw' * Yw);
assert(norm(Aw - B / (B' * B)) < 1e-8)      % Haufe pattern = pseudoinverse map
disp('All identities on this page verified.')
```

Output:

```text
All identities on this page verified.
```
:::
:::{tab-item} Python
:sync: python
```python
# (a) Orthonormal weights: level 1 = level 2
Bo = orth(B)                                # same column space, Bo.T @ Bo = I
Yo = X @ Bo
assert norm(Yo @ Bo.T - Yo @ pinv(Bo)) < 1e-10

# (b) Whitened predictors: level 2 = level 3
Xw = X @ inv(np.real(sqrtm(C)))             # now cov(Xw) = I
assert norm(np.cov(Xw, rowvar=False) - np.eye(p)) < 1e-8
Yw = Xw @ B
Aw = (Xw.T @ Yw) @ inv(Yw.T @ Yw)
assert norm(Aw - B @ inv(B.T @ B)) < 1e-8   # Haufe pattern = pseudoinverse map
print("All identities on this page verified.")
```

Output:

```text
All identities on this page verified.
```
:::
::::

## Summary

- A forward map from $p$ dimensions to $q < p$ cannot be inverted. Reconstructions differ in what they assume about the lost dimensions.
- The transpose is exact for orthonormal weights. The pseudoinverse is exact for any weights if the predictors are white. Reverse regression is the best linear reconstruction for the data at hand.
- Levels 2 and 3 both reproduce the model output when fed back through the model. Level 1 does not.

## Activity

1. Set `q = p` and make `B` square and invertible. What happens to the three reconstructions, and why?
2. Fit `A` on the first half of the observations and evaluate all three levels on the second half. Is level 3 still best out of sample?

Code for this page: MATLAB script [linmaps2_reconstruction.m](matlab_code/linmaps2_reconstruction.m) · Python lab [linmaps2_reconstruction_python.ipynb](labs/linmaps2_reconstruction_python.ipynb)
