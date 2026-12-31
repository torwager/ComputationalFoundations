# Regression as projection

This page restates ordinary least squares (OLS) from the [GLM pages](glm1.md) with attention to one detail: which space each matrix lives in. That detail is what the rest of the series builds on.

:::{admonition} Ways to run this page's code
:class: seealso
- **In your browser, nothing to install:** open the [Python lab for this page](labs/linmaps1_projection_python.ipynb) and click the **⏻ power icon** at the top right. Run the cells from top to bottom.
- **In the cloud:** [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/torwager/ComputationalFoundations/blob/main/CompFound/labs/linmaps1_projection_python.ipynb) · [![Open in MATLAB Online](https://www.mathworks.com/images/responsive/global/open-in-matlab-online.svg)](https://matlab.mathworks.com/open/github/v1?repo=torwager/ComputationalFoundations&file=CompFound/matlab_code/linmaps1_projection.m) (MATLAB Online needs a MathWorks account)
- The **MATLAB** and **Python** tabs below show the same steps. They are static previews: the code runs in the lab or in MATLAB. The two languages draw different random numbers, so their printed values differ a little.
:::

## Two spaces

The model is

$$y = X\beta + \epsilon$$

with $X$ of size $n \times p$. Assume for now that $n > p$ and that the columns of $X$ are linearly independent. Columns of $X$ and $y$ are mean-centered, which replaces the intercept.

There are two different spaces here:

- **Observation space**, $\mathbb{R}^n$. One axis per observation. The vector $y$ lives here, and so does each column of $X$.
- **Coefficient space**, $\mathbb{R}^p$. One axis per predictor. The vector $\beta$ lives here, and so does each row of $X$.

The matrix $X$ maps coefficient space into observation space: give it a $\beta$ and it returns fitted values $X\beta$. The transpose $X^T$ goes the other way: give it a vector in observation space and it returns $p$ numbers.

The **column space** of $X$ is the set of all vectors $X\beta$. It is a $p$-dimensional subspace sitting inside the $n$-dimensional observation space. Fitted values can only ever land in this subspace.

## Two Gram matrices

There are two ways to multiply $X$ by its own transpose, and they are different objects:

| | Size | Entries are inner products between | Rank |
|---|---|---|---|
| $X^TX$ | $p \times p$ | predictors (columns) | $p$, so it is invertible |
| $XX^T$ | $n \times n$ | observations (rows) | $p$, so it is not invertible when $n > p$ |

For centered data, $X^TX = (n-1)\,\text{cov}(X)$. The two matrices share the same nonzero eigenvalues. $XX^T$ just has $n - p$ extra zeros.

The smaller Gram matrix is the invertible one. Here that is $X^TX$. When there are more predictors than observations the roles swap, which is the subject of the [ridge and dual form page](linmaps5_ridge_dual.md).

::::{tab-set}
:::{tab-item} MATLAB
:sync: matlab
```matlab
rng(1);
n = 50;  p = 3;

% Three correlated predictors, mean-centered
X = randn(n, p) * [1 0.6 0; 0 1 0.4; 0 0 1];
X = X - mean(X);
y = X * [2; -1; 0.5] + randn(n, 1);
y = y - mean(y);

G_small = X' * X;      % p x p: inner products between predictors
G_big   = X * X';      % n x n: inner products between observations

fprintf('rank(X''X) = %d of %d\n', rank(G_small), p);
fprintf('rank(XX'') = %d of %d\n', rank(G_big), n);

% Same nonzero eigenvalues
ev_small = sort(eig(G_small), 'descend');
ev_big   = sort(eig(G_big), 'descend');
assert(norm(ev_small - ev_big(1:p)) < 1e-8)
```

Output:

```text
rank(X'X) = 3 of 3
rank(XX') = 3 of 50
```
:::
:::{tab-item} Python
:sync: python
```python
import numpy as np
from numpy.linalg import norm, solve, pinv, svd, qr, eigvalsh, matrix_rank

rng = np.random.default_rng(1)
n, p = 50, 3

# Three correlated predictors, mean-centered
X = rng.standard_normal((n, p)) @ np.array([[1, 0.6, 0], [0, 1, 0.4], [0, 0, 1]])
X = X - X.mean(axis=0)
y = X @ np.array([2, -1, 0.5]) + rng.standard_normal(n)
y = y - y.mean()

G_small = X.T @ X      # p x p: inner products between predictors
G_big   = X @ X.T      # n x n: inner products between observations

print(f"rank(X'X) = {matrix_rank(G_small)} of {p}")
print(f"rank(XX') = {matrix_rank(G_big)} of {n}")

# Same nonzero eigenvalues
ev_small = np.sort(eigvalsh(G_small))[::-1]
ev_big   = np.sort(eigvalsh(G_big))[::-1]
assert norm(ev_small - ev_big[:p]) < 1e-8
```

Output:

```text
rank(X'X) = 3 of 3
rank(XX') = 3 of 50
```
:::
::::

## OLS and the hat matrix

The least-squares coefficients and fitted values are

$$\hat{\beta} = (X^TX)^{-1}X^Ty \qquad\qquad \hat{y} = X\hat{\beta} = \underbrace{X(X^TX)^{-1}X^T}_{H}\,y$$

$H$ is the **hat matrix**. It is the orthogonal projector onto the column space of $X$:

- It is $n \times n$, because it takes a vector in observation space ($y$) and returns another vector in observation space ($\hat{y}$).
- It has rank $p$ and trace $p$, because the subspace it projects onto is $p$-dimensional. The trace is the model degrees of freedom.
- It is symmetric and idempotent, $HH = H$. Projecting twice changes nothing.
- The residuals $e = (I - H)y$ are orthogonal to every column of $X$, so $X^Te = 0$.

A common slip is to call $H$ a projection onto the row space because it is $n \times n$. The size of a projector matches the space the subspace sits in, not the dimension of the subspace. The row space sits in $\mathbb{R}^p$, and when $X$ has full column rank the row space is all of $\mathbb{R}^p$, so its projector is just $I_p$.

::::{tab-set}
:::{tab-item} MATLAB
:sync: matlab
```matlab
bhat = (X' * X) \ (X' * y);       % same result as inv(X'*X) * X' * y
H    = X * ((X' * X) \ X');       % hat matrix
yhat = H * y;
e    = y - yhat;

assert(norm(yhat - X * bhat) < 1e-10)   % two routes to the fitted values
assert(norm(H * H - H) < 1e-10)         % idempotent
assert(norm(H - H') < 1e-10)            % symmetric
assert(norm(X' * e) < 1e-10)            % residuals orthogonal to predictors

fprintf('H is %d x %d, rank %d, trace %.2f\n', size(H, 1), size(H, 2), rank(H), trace(H));
```

Output:

```text
H is 50 x 50, rank 3, trace 3.00
```
:::
:::{tab-item} Python
:sync: python
```python
bhat = solve(X.T @ X, X.T @ y)        # same result as inv(X.T @ X) @ X.T @ y
H    = X @ solve(X.T @ X, X.T)        # hat matrix
yhat = H @ y
e    = y - yhat

assert norm(yhat - X @ bhat) < 1e-10    # two routes to the fitted values
assert norm(H @ H - H) < 1e-10          # idempotent
assert norm(H - H.T) < 1e-10            # symmetric
assert norm(X.T @ e) < 1e-10            # residuals orthogonal to predictors

print(f"H is {H.shape[0]} x {H.shape[1]}, rank {matrix_rank(H)}, trace {np.trace(H):.2f}")
```

Output:

```text
H is 50 x 50, rank 3, trace 3.00
```
:::
::::

## The transpose is not the inverse

Look at the formula for $\hat{\beta}$ in two steps.

**Step 1: $X^Ty$.** This maps $y$ into coefficient space. Entry $j$ is the inner product of predictor $j$ with $y$, which for centered data is $(n-1)$ times their covariance. These are one-predictor-at-a-time association scores. They ignore the scale of each predictor and the correlations among predictors.

**Step 2: $(X^TX)^{-1}$.** This corrects for exactly those two things. It rescales, and it removes the overlap between correlated predictors, so that each coefficient reflects a predictor's contribution with the others held fixed.

If you skip step 2 and use the transpose as though it were an inverse, you get a different answer. The fitted values $X X^T y$ do land in the column space, because anything of the form $X(\cdot)$ does. But $XX^T$ is not a projector. It stretches along directions where the predictors are large or correlated.

The exception is when the predictors are orthonormal, $X^TX = I$. Then step 2 does nothing, $\hat{\beta} = X^Ty$, and $H = XX^T$.

$$X^TX = I \quad\Longrightarrow\quad (X^TX)^{-1}X^T = X^T$$

::::{tab-set}
:::{tab-item} MATLAB
:sync: matlab
```matlab
b_transpose = X' * y;             % "level 1": transpose in place of the inverse
disp(table(bhat, b_transpose, 'VariableNames', {'OLS', 'Transpose'}))

T = X * X';                       % candidate projector built from the transpose
fprintf('norm(T*T - T) = %.1f  (zero for a true projector)\n', norm(T * T - T));
assert(norm((eye(n) - H) * T * y) < 1e-8)    % T*y does land in the column space

% Orthonormalize the predictors: now the transpose IS the (pseudo)inverse
[Q, ~] = qr(X, 0);                % Q has the same column space as X, and Q'Q = I
assert(norm(Q' * Q - eye(p)) < 1e-10)
assert(norm(Q * Q' - H) < 1e-10)                         % QQ' is the hat matrix
assert(norm(Q' * y - (Q' * Q) \ (Q' * y)) < 1e-10)       % OLS on Q is just Q'y
```

Output:

```text
      OLS      Transpose
    _______    _________

     1.7663      66.502
    -1.0193     -18.614
    0.36223     -15.159

norm(T*T - T) = 5306.4  (zero for a true projector)
```
:::
:::{tab-item} Python
:sync: python
```python
b_transpose = X.T @ y             # "level 1": transpose in place of the inverse
print("       OLS   Transpose")
for b_ols, b_t in zip(bhat, b_transpose):
    print(f"{b_ols:10.4f}  {b_t:10.3f}")

T = X @ X.T                       # candidate projector built from the transpose
# norm(A, 2) is the largest singular value, which is what MATLAB's norm(A) returns
print(f"\nnorm(T@T - T) = {norm(T @ T - T, 2):.1f}  (zero for a true projector)")
assert norm((np.eye(n) - H) @ T @ y) < 1e-8      # T @ y does land in the column space

# Orthonormalize the predictors: now the transpose IS the (pseudo)inverse
Q, _ = qr(X)                      # Q has the same column space as X, and Q'Q = I
assert norm(Q.T @ Q - np.eye(p)) < 1e-10
assert norm(Q @ Q.T - H) < 1e-10                        # QQ' is the hat matrix
assert norm(Q.T @ y - solve(Q.T @ Q, Q.T @ y)) < 1e-10  # OLS on Q is just Q'y
```

Output:

```text
       OLS   Transpose
    2.2861      66.648
   -0.7696      21.280
    0.6371       6.738

norm(T@T - T) = 5318.4  (zero for a true projector)
```
:::
::::

## The pseudoinverse

The matrix that appears in OLS has a name. For $X$ with full column rank, the **Moore–Penrose pseudoinverse** is

$$X^+ = (X^TX)^{-1}X^T$$

so that $\hat{\beta} = X^+y$. It is a one-sided inverse:

$$X^+X = I_p \qquad\qquad XX^+ = H \neq I_n$$

Going from coefficients to data and back recovers the coefficients exactly. Going from data to coefficients and back recovers only the part of the data inside the column space. That asymmetry is the price of $X$ being rectangular.

## The SVD shows all three maps at once

Write the singular value decomposition $X = USV^T$, where $U$ ($n \times p$) and $V$ ($p \times p$) have orthonormal columns and $S$ is diagonal with singular values $s_1, \dots, s_p$. See the [SVD page](svd.ipynb). Then

| Map | SVD form | What it does to each singular direction |
|---|---|---|
| $X$ | $USV^T$ | multiplies by $s_i$ |
| $X^T$ | $VSU^T$ | multiplies by $s_i$ again |
| $X^+$ | $VS^{-1}U^T$ | divides by $s_i$ |
| $H = XX^+$ | $UU^T$ | multiplies by 1 |
| $XX^T$ | $US^2U^T$ | multiplies by $s_i^2$ |

The transpose and the pseudoinverse use the same directions $U$ and $V$. They differ only in whether they multiply or divide by the singular values. They agree exactly when every $s_i = 1$, which is the same as saying $X^TX = I$.

This is the most compact way to remember the difference: **the transpose applies the stretch a second time, and the pseudoinverse undoes it.**

::::{tab-set}
:::{tab-item} MATLAB
:sync: matlab
```matlab
Xplus = pinv(X);
assert(norm(Xplus - (X' * X) \ X') < 1e-10)
assert(norm(Xplus * X - eye(p)) < 1e-10)     % left inverse
assert(norm(X * Xplus - H) < 1e-10)          % but X * pinv(X) is H, not I

[U, S, V] = svd(X, 'econ');
assert(norm(X' - V * S * U') < 1e-10)        % transpose: multiply by s
assert(norm(Xplus - V * (S \ U')) < 1e-10)   % pseudoinverse: divide by s
assert(norm(H - U * U') < 1e-10)             % hat matrix: singular values all 1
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
Xplus = pinv(X)
assert norm(Xplus - solve(X.T @ X, X.T)) < 1e-10
assert norm(Xplus @ X - np.eye(p)) < 1e-10      # left inverse
assert norm(X @ Xplus - H) < 1e-10              # but X @ pinv(X) is H, not I

U, s, Vt = svd(X, full_matrices=False)          # numpy returns s as a vector and V transposed
S, V = np.diag(s), Vt.T
assert norm(X.T - V @ S @ U.T) < 1e-10          # transpose: multiply by s
assert norm(Xplus - V @ solve(S, U.T)) < 1e-10  # pseudoinverse: divide by s
assert norm(H - U @ U.T) < 1e-10                # hat matrix: singular values all 1
print("All identities on this page verified.")
```

Output:

```text
All identities on this page verified.
```
:::
::::

## Summary

- $X$ maps coefficient space ($\mathbb{R}^p$) to observation space ($\mathbb{R}^n$). $X^T$ maps back, but it is not an inverse.
- The hat matrix $H = X(X^TX)^{-1}X^T$ projects onto the column space. It is $n \times n$ with rank $p$.
- $(X^TX)^{-1}$ is what turns the transpose into the pseudoinverse. It is unnecessary only when the predictors are orthonormal.
- In SVD terms, the transpose multiplies by the singular values and the pseudoinverse divides by them.

## Activity

1. Standardize the columns of `X` to unit variance and re-run the comparison of `bhat` and `b_transpose`. Which discrepancy disappears and which remains?
2. Make the predictors uncorrelated as well (for example with `X = Q * sqrt(n-1)`). What is the relation between the two sets of coefficients now?
3. Show algebraically that $H$ and $I - H$ are both idempotent and that $H(I - H) = 0$.

Code for this page: MATLAB script [linmaps1_projection.m](matlab_code/linmaps1_projection.m) · Python lab [linmaps1_projection_python.ipynb](labs/linmaps1_projection_python.ipynb)
