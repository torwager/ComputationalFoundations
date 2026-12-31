# Ridge regression and the dual form

So far $X$ has had more observations than predictors. In neuroimaging, genomics, and language modeling it is usually the other way around: $p \gg n$. Then $X^TX$ is singular and the OLS formula fails. This page shows how regression is rewritten in terms of $XX^T$ instead, what solution that produces, and how ridge regression connects the transpose to the pseudoinverse.

:::{admonition} Ways to run this page's code
:class: seealso
- **In your browser, nothing to install:** open the [Python lab for this page](labs/linmaps5_ridge_dual_python.ipynb) and click the **⏻ power icon** at the top right. Run the cells from top to bottom.
- **In the cloud:** [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/torwager/ComputationalFoundations/blob/main/CompFound/labs/linmaps5_ridge_dual_python.ipynb) · [![Open in MATLAB Online](https://www.mathworks.com/images/responsive/global/open-in-matlab-online.svg)](https://matlab.mathworks.com/open/github/v1?repo=torwager/ComputationalFoundations&file=CompFound/matlab_code/linmaps5_ridge_dual.m) (MATLAB Online needs a MathWorks account)
- The **MATLAB** and **Python** tabs below show the same steps. They are static previews: the code runs in the lab or in MATLAB. The two languages draw different random numbers, so their printed values differ a little.
:::

## Ridge regression

Ridge regression (Hoerl & Kennard, 1970) adds a penalty on the size of the coefficients:

$$\hat{\beta}_\lambda = \arg\min_\beta \; \lVert y - X\beta \rVert^2 + \lambda\lVert \beta \rVert^2 \qquad\qquad \lambda > 0$$

The solution is

$$\hat{\beta}_\lambda = (X^TX + \lambda I_p)^{-1}X^Ty$$

Adding $\lambda I_p$ makes the matrix invertible for any $X$, including $p > n$. This is the **primal form**. It requires solving a $p \times p$ system.

## The dual form

The same coefficients can be computed another way:

$$\hat{\beta}_\lambda = X^T(XX^T + \lambda I_n)^{-1}y$$

This is the **dual form**. It requires solving an $n \times n$ system, which is far cheaper when $p \gg n$ (Saunders, Gammerman & Vovk, 1998; Hastie & Tibshirani, 2004).

The two forms are the same estimator, not two similar ones. The proof is one line. Start from the identity

$$X^T(XX^T + \lambda I_n) = (X^TX + \lambda I_p)X^T$$

which holds because both sides equal $X^TXX^T + \lambda X^T$. Multiply on the left by $(X^TX + \lambda I_p)^{-1}$ and on the right by $(XX^T + \lambda I_n)^{-1}$:

$$(X^TX + \lambda I_p)^{-1}X^T = X^T(XX^T + \lambda I_n)^{-1}$$

It is usual to write the dual form in two steps. Let $K = XX^T$, the $n \times n$ Gram matrix of inner products between observations. Then

$$\alpha = (K + \lambda I_n)^{-1}y \qquad\qquad \hat{\beta}_\lambda = X^T\alpha$$

The vector $\alpha$ has one entry per observation. The second equation says that **the weight vector is a weighted sum of the observations** (the rows of $X$), with weights $\alpha_i$. This is a simple case of the *representer theorem* (Kimeldorf & Wahba, 1971; Schölkopf, Herbrich & Smola, 2001).

**Why "dual"?** The name comes from optimization. The original ("primal") problem searches over $p$ coefficients, one per predictor. Its Lagrangian dual searches over $n$ variables, one per observation. The two problems have the same optimum, linked by $\hat{\beta} = X^T\alpha$.

**A note on names.** This method is called *dual-form ridge regression*, or *kernel ridge regression with a linear kernel*. Sudre et al. (2012), for example, call their MEG decoding method kernel ridge regression. In neuroimaging, avoid the bare phrase "dual regression," which refers to an unrelated two-stage ICA procedure.

## No regularization: two regimes

Let $\lambda \to 0$. Only one of the two Gram matrices is invertible, and which one depends on the shape of $X$:

| | $n > p$ (tall) | $n < p$ (wide) |
|---|---|---|
| Invertible Gram matrix | $X^TX$ ($p \times p$) | $XX^T$ ($n \times n$) |
| Solution as $\lambda \to 0$ | $(X^TX)^{-1}X^Ty$ | $X^T(XX^T)^{-1}y$ |
| Name | ordinary least squares | minimum-norm solution |
| Fit to training data | residuals are nonzero | exact, $X\hat{\beta} = y$ |

Both are the pseudoinverse solution $\hat{\beta} = X^+y$. The pseudoinverse has two formulas, one for each regime:

$$X^+ = (X^TX)^{-1}X^T \;\; (n > p) \qquad\qquad X^+ = X^T(XX^T)^{-1} \;\; (n < p)$$

## What "minimum norm" means

When $n < p$ there are infinitely many coefficient vectors that fit the training data exactly. If $\hat{\beta}$ is one of them and $v$ is any vector with $Xv = 0$, then $\hat{\beta} + v$ fits equally well. Such $v$ form the **null space** of $X$, which has dimension $p - n$.

The solution $X^T(XX^T)^{-1}y$ is the one with the smallest Euclidean norm $\lVert\beta\rVert$. The reason is geometric. Any solution splits into a part in the row space of $X$ and a part in the null space. The null-space part changes no predictions on the training data but adds length. The shortest solution sets it to zero.

That is why $\hat{\beta} = X^T\alpha$ always lies in the **row space**: it is built from the rows of $X$ and nothing else.

Fitting the training data exactly sounds like overfitting, and often is. The behavior of this "ridgeless" interpolating solution in high dimensions is an active research topic (Hastie, Montanari, Rosset & Tibshirani, 2022). In practice some $\lambda > 0$, chosen by cross-validation, is nearly always better.

## The projectors in each regime

The two regimes mirror each other. Whichever Gram matrix is smaller is the invertible one, and the corresponding projector is the one that does real work.

| | $n > p$ (tall) | $n < p$ (wide) |
|---|---|---|
| Column-space projector $X(X^TX)^{-1}X^T$ or $XX^+$ ($n \times n$) | rank $p$: the hat matrix | identity $I_n$: perfect fit |
| Row-space projector $X^T(XX^T)^{-1}X$ or $X^+X$ ($p \times p$) | identity $I_p$ | rank $n$: confines $\hat{\beta}$ to the row space |

In the tall case, the data are projected and the coefficients are unconstrained. In the wide case, the data are fit exactly and the coefficients are projected.

## Ridge slides from the transpose to the pseudoinverse

With the SVD $X = USV^T$, the ridge solution is

$$\hat{\beta}_\lambda = V\,\text{diag}\!\left(\frac{s_i}{s_i^2 + \lambda}\right)U^Ty$$

Compare the factor applied to each singular direction with the table on the [projection page](linmaps1_projection.md):

- **$\lambda \to 0$:** the factor is $1/s_i$. This is the pseudoinverse, $\hat{\beta} = X^+y$.
- **$\lambda \to \infty$:** the factor approaches $s_i/\lambda$. This is the transpose, $\hat{\beta} \approx X^Ty/\lambda$.

Heavily regularized ridge regression points in the direction of $X^Ty$, the univariate covariance map. Unregularized ridge is the pseudoinverse. The penalty $\lambda$ moves smoothly between level 1 and level 2 of the hierarchy. Directions with small singular values, where dividing by $s_i$ would amplify noise, are the ones pulled back toward the transpose first.

## Worked example

::::{tab-set}
:::{tab-item} MATLAB
:sync: matlab
```matlab
rng(5);
n = 20;  p = 100;                            % more predictors than observations

X = randn(n, p);
beta_true = zeros(p, 1);
beta_true(1:5) = [3 -2 2 1 -1];
y = X * beta_true + 0.5 * randn(n, 1);

fprintf('rank(X''X) = %d of %d;  rank(XX'') = %d of %d\n', rank(X' * X), p, rank(X * X'), n);
```

Output:

```text
rank(X'X) = 20 of 100;  rank(XX') = 20 of 20
```
:::
:::{tab-item} Python
:sync: python
```python
import numpy as np
from numpy.linalg import norm, solve, pinv, svd, matrix_rank
from scipy.linalg import null_space

rng = np.random.default_rng(5)
n, p = 20, 100                               # more predictors than observations

X = rng.standard_normal((n, p))
beta_true = np.zeros(p)
beta_true[:5] = [3, -2, 2, 1, -1]
y = X @ beta_true + 0.5 * rng.standard_normal(n)

print(f"rank(X'X) = {matrix_rank(X.T @ X)} of {p};  rank(XX') = {matrix_rank(X @ X.T)} of {n}")
```

Output:

```text
rank(X'X) = 20 of 100;  rank(XX') = 20 of 20
```
:::
::::

To keep the algebra visible, this example has no intercept and does not center the data. See the note on centering below.

Primal and dual ridge give identical coefficients:

::::{tab-set}
:::{tab-item} MATLAB
:sync: matlab
```matlab
lambda = 5;

b_primal = (X' * X + lambda * eye(p)) \ (X' * y);      % solve a p x p system

K        = X * X';                                     % n x n Gram matrix
alpha    = (K + lambda * eye(n)) \ y;                  % solve an n x n system
b_dual   = X' * alpha;

assert(norm(b_primal - b_dual) < 1e-8)
fprintf('Largest difference between primal and dual coefficients: %.1e\n', max(abs(b_primal - b_dual)));
```

Output:

```text
Largest difference between primal and dual coefficients: 3.1e-15
```
:::
:::{tab-item} Python
:sync: python
```python
lam = 5

b_primal = solve(X.T @ X + lam * np.eye(p), X.T @ y)   # solve a p x p system

K        = X @ X.T                                     # n x n Gram matrix
alpha    = solve(K + lam * np.eye(n), y)               # solve an n x n system
b_dual   = X.T @ alpha

assert norm(b_primal - b_dual) < 1e-8
print(f"Largest difference between primal and dual coefficients: {np.max(np.abs(b_primal - b_dual)):.1e}")
```

Output:

```text
Largest difference between primal and dual coefficients: 2.4e-15
```
:::
::::

The minimum-norm solution:

::::{tab-set}
:::{tab-item} MATLAB
:sync: matlab
```matlab
b_mn = X' * ((X * X') \ y);                  % lambda = 0, wide case
assert(norm(b_mn - pinv(X) * y) < 1e-8)      % it is the pseudoinverse solution
assert(norm(X * b_mn - y) < 1e-8)            % it fits the training data exactly

% Another exact solution: add anything from the null space of X
N       = null(X);                           % p x (p - n) basis for the null space
b_other = b_mn + N * randn(p - n, 1);
assert(norm(X * b_other - y) < 1e-8)         % fits just as well...
fprintf('norm of minimum-norm solution: %.2f;  of the other solution: %.2f\n', norm(b_mn), norm(b_other));
```

Output:

```text
norm of minimum-norm solution: 2.31;  of the other solution: 10.43
```
:::
:::{tab-item} Python
:sync: python
```python
b_mn = X.T @ solve(X @ X.T, y)               # lambda = 0, wide case
assert norm(b_mn - pinv(X) @ y) < 1e-8       # it is the pseudoinverse solution
assert norm(X @ b_mn - y) < 1e-8             # it fits the training data exactly

# Another exact solution: add anything from the null space of X
N       = null_space(X)                      # p x (p - n) basis for the null space
b_other = b_mn + N @ rng.standard_normal(p - n)
assert norm(X @ b_other - y) < 1e-8          # fits just as well...
print(f"norm of minimum-norm solution: {norm(b_mn):.2f};  of the other solution: {norm(b_other):.2f}")
```

Output:

```text
norm of minimum-norm solution: 1.86;  of the other solution: 9.94
```
:::
::::

The projectors:

::::{tab-set}
:::{tab-item} MATLAB
:sync: matlab
```matlab
P_col = X * pinv(X);                         % n x n
P_row = X' * ((X * X') \ X);                 % p x p

assert(norm(P_col - eye(n)) < 1e-8)          % column-space projector is the identity
assert(norm(P_row * P_row - P_row) < 1e-8)   % row-space projector is a real projector
fprintf('Row-space projector: %d x %d, rank %d\n', size(P_row, 1), size(P_row, 2), rank(P_row));

assert(norm(P_row * b_mn - b_mn) < 1e-8)     % b_mn lies entirely in the row space
fprintf('Part of b_other outside the row space: norm %.2f\n', norm(b_other - P_row * b_other));

% For comparison, a tall matrix: the roles swap
Xt = randn(100, 20);
assert(norm(pinv(Xt) * Xt - eye(20)) < 1e-8)                  % row-space projector = I
fprintf('Tall case: hat matrix is %d x %d with rank %d\n', 100, 100, rank(Xt * pinv(Xt)));
```

Output:

```text
Row-space projector: 100 x 100, rank 20
Part of b_other outside the row space: norm 10.17
Tall case: hat matrix is 100 x 100 with rank 20
```
:::
:::{tab-item} Python
:sync: python
```python
P_col = X @ pinv(X)                          # n x n
P_row = X.T @ solve(X @ X.T, X)              # p x p

assert norm(P_col - np.eye(n)) < 1e-8        # column-space projector is the identity
assert norm(P_row @ P_row - P_row) < 1e-8    # row-space projector is a real projector
print(f"Row-space projector: {P_row.shape[0]} x {P_row.shape[1]}, rank {matrix_rank(P_row)}")

assert norm(P_row @ b_mn - b_mn) < 1e-8      # b_mn lies entirely in the row space
print(f"Part of b_other outside the row space: norm {norm(b_other - P_row @ b_other):.2f}")

# For comparison, a tall matrix: the roles swap
Xt = rng.standard_normal((100, 20))
assert norm(pinv(Xt) @ Xt - np.eye(20)) < 1e-8                 # row-space projector = I
print(f"Tall case: hat matrix is 100 x 100 with rank {matrix_rank(Xt @ pinv(Xt))}")
```

Output:

```text
Row-space projector: 100 x 100, rank 20
Part of b_other outside the row space: norm 9.76
Tall case: hat matrix is 100 x 100 with rank 20
```
:::
::::

Ridge between the transpose and the pseudoinverse:

::::{tab-set}
:::{tab-item} MATLAB
:sync: matlab
```matlab
[U, S, V] = svd(X, 'econ');
s = diag(S);
b_svd = V * ((s ./ (s.^2 + lambda)) .* (U' * y));
assert(norm(b_svd - b_primal) < 1e-8)

cosine = @(a, b) (a' * b) / (norm(a) * norm(b));
ridge  = @(lam) X' * ((K + lam * eye(n)) \ y);

fprintf('\n  lambda     cos(ridge, pinv)   cos(ridge, transpose)\n');
for lam = [1e-6 1 10 100 1e4 1e8]
    fprintf('  %-9.0e  %8.4f           %8.4f\n', lam, cosine(ridge(lam), b_mn), cosine(ridge(lam), X' * y));
end
disp('All identities on this page verified.')
```

Output:

```text
  lambda     cos(ridge, pinv)   cos(ridge, transpose)
  1e-06        1.0000             0.9384
  1e+00        1.0000             0.9400
  1e+01        0.9991             0.9514
  1e+02        0.9808             0.9865
  1e+04        0.9395             1.0000
  1e+08        0.9384             1.0000
All identities on this page verified.
```
:::
:::{tab-item} Python
:sync: python
```python
U, s, Vt = svd(X, full_matrices=False)
V = Vt.T
b_svd = V @ ((s / (s**2 + lam)) * (U.T @ y))
assert norm(b_svd - b_primal) < 1e-8

def cosine(a, b):
    return (a @ b) / (norm(a) * norm(b))

def ridge(lam):
    return X.T @ solve(K + lam * np.eye(n), y)

print("\n  lambda     cos(ridge, pinv)   cos(ridge, transpose)")
for lam_i in [1e-6, 1, 10, 100, 1e4, 1e8]:
    print(f"  {lam_i:<9.0e}  {cosine(ridge(lam_i), b_mn):8.4f}           {cosine(ridge(lam_i), X.T @ y):8.4f}")
print("All identities on this page verified.")
```

Output:

```text
  lambda     cos(ridge, pinv)   cos(ridge, transpose)
  1e-06        1.0000             0.9063
  1e+00        1.0000             0.9085
  1e+01        0.9988             0.9256
  1e+02        0.9705             0.9808
  1e+04        0.9078             1.0000
  1e+08        0.9063             1.0000
All identities on this page verified.
```
:::
::::

The ridge solution lines up with the pseudoinverse solution for small $\lambda$ and with $X^Ty$ for large $\lambda$. In this example the two end points are themselves fairly similar, because a random wide matrix has singular values of similar size. With strongly correlated predictors they differ much more.

## A note on centering and the intercept

In practice you center the columns of $X$ and center $y$, which fits an unpenalized intercept. Centering has a side effect when $n < p$. The rows of a column-centered $X$ sum to zero, so $X$ has rank $n - 1$ and $K = XX^T$ is singular. The formula $X^T(XX^T)^{-1}y$ then fails. Use `pinv(X) * y`, or keep $\lambda > 0$, either of which handles it correctly.

## Summary

- Ridge regression has two algebraically identical forms. The primal form inverts a $p \times p$ matrix and the dual form an $n \times n$ matrix.
- In the dual form, $\hat{\beta} = X^T\alpha$: the weights are a combination of the observations and lie in the row space of $X$.
- With $n < p$ and $\lambda \to 0$, the result is the minimum-norm solution $X^T(XX^T)^{-1}y = X^+y$, which interpolates the training data.
- As $\lambda$ grows, ridge moves from the pseudoinverse toward the transpose.

## Activity

1. Split the data into training and test sets. Plot test error as a function of $\lambda$ on a log scale. Where is the minimum-norm solution on this curve?
2. Time the primal and dual solutions for `n = 100` and `p = 5000` using `tic` and `toc`.
3. Center the columns of `X` and confirm that `rank(X * X')` drops to `n - 1`.

Code for this page: MATLAB script [linmaps5_ridge_dual.m](matlab_code/linmaps5_ridge_dual.m) · Python lab [linmaps5_ridge_dual_python.ipynb](labs/linmaps5_ridge_dual_python.ipynb)

## References

- Hastie, T., Montanari, A., Rosset, S., & Tibshirani, R. J. (2022). Surprises in high-dimensional ridgeless least squares interpolation. *Annals of Statistics, 50*(2), 949–986.
- Hastie, T., & Tibshirani, R. (2004). Efficient quadratic regularization for expression arrays. *Biostatistics, 5*(3), 329–340.
- Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. *Technometrics, 12*(1), 55–67.
- Kimeldorf, G., & Wahba, G. (1971). Some results on Tchebycheffian spline functions. *Journal of Mathematical Analysis and Applications, 33*(1), 82–95.
- Saunders, C., Gammerman, A., & Vovk, V. (1998). Ridge regression learning algorithm in dual variables. *Proceedings of the 15th International Conference on Machine Learning (ICML '98)*, 515–521.
- Schölkopf, B., Herbrich, R., & Smola, A. J. (2001). A generalized representer theorem. *Computational Learning Theory (COLT 2001)*, 416–426.
- Sudre, G., Pomerleau, D., Palatucci, M., Wehbe, L., Fyshe, A., Salmelin, R., & Mitchell, T. (2012). Tracking neural coding of perceptual and semantic features of concrete nouns. *NeuroImage, 62*(1), 451–463.
