# The kernel trick

The [dual form](linmaps5_ridge_dual.md) of ridge regression was introduced as a computational shortcut for $p \gg n$. It has a second, more important consequence. In the dual form, the data appear only through inner products between observations. Replacing that inner product with another function turns a linear model into a nonlinear one at no extra cost. This is the **kernel trick**.

:::{admonition} Ways to run this page's code
:class: seealso
- **In your browser, nothing to install:** open the [Python lab for this page](labs/linmaps6_kernel_trick_python.ipynb) and click the **⏻ power icon** at the top right. Run the cells from top to bottom.
- **In the cloud:** [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/torwager/ComputationalFoundations/blob/main/CompFound/labs/linmaps6_kernel_trick_python.ipynb) · [![Open in MATLAB Online](https://www.mathworks.com/images/responsive/global/open-in-matlab-online.svg)](https://matlab.mathworks.com/open/github/v1?repo=torwager/ComputationalFoundations&file=CompFound/matlab_code/linmaps6_kernel_trick.m) (MATLAB Online needs a MathWorks account)
- The **MATLAB** and **Python** tabs below show the same steps. They are static previews: the code runs in the lab or in MATLAB. The two languages draw different random numbers, so their printed values differ a little.
:::

## Prediction uses only inner products

Recall the dual form of ridge regression, with $K = XX^T$:

$$\alpha = (K + \lambda I)^{-1}y \qquad\qquad \hat{\beta} = X^T\alpha$$

Predict for a new observation $x_*$ ($p \times 1$):

$$\hat{y}(x_*) = x_*^T\hat{\beta} = x_*^TX^T\alpha = \sum_{i=1}^{n}\alpha_i\,\langle x_i, x_* \rangle$$

The prediction is a weighted sum of the inner products between the new observation and each training observation $x_i$. Neither fitting nor prediction needs $\hat{\beta}$ or the individual predictor values. Both need only inner products:

- **Fitting** uses $K$, whose entry $(i, j)$ is $\langle x_i, x_j \rangle$, an inner product between two training observations.
- **Prediction** uses inner products between test and training observations.

## Kernel ridge regression: the full equations

For a set of $m$ new observations stacked in $X_*$ ($m \times p$), define

$$K = XX^T \;\; (n \times n) \qquad\qquad K_* = X_*X^T \;\; (m \times n)$$

Entry $[i, j]$ of $K$ compares training rows $i$ and $j$. Entry $[r, i]$ of $K_*$ compares test row $r$ with training row $i$. Then

| Step | Equation | Size |
|---|---|---|
| Fit | $\alpha = (K + \lambda I_n)^{-1}y$ | $n \times 1$ |
| Fitted values (training data) | $\hat{y} = K\alpha = K(K + \lambda I_n)^{-1}y$ | $n \times 1$ |
| Predictions (new data) | $\hat{y}_* = K_*\alpha$ | $m \times 1$ |

The matrix $K(K + \lambda I)^{-1}$ plays the role of the hat matrix. When $n < p$ it approaches the identity as $\lambda \to 0$, which is the "perfect fit" of the minimum-norm solution.

With several outcomes, replace $y$ by $Y$ ($n \times q$). Then $\alpha$ is $n \times q$ and nothing else changes.

## Replacing the inner product

A **kernel function** $k(x, z)$ is a function that equals an inner product in some feature space:

$$k(x, z) = \langle \phi(x), \phi(z) \rangle$$

Here $\phi$ maps each observation to a new, usually much larger, set of features. The linear kernel is the case $\phi(x) = x$.

Because the dual form touches the data only through inner products, we can substitute any kernel:

$$K[i, j] = k(x_i, x_j) \qquad\qquad K_*[r, i] = k(x_{*r}, x_i)$$

and use the same three equations in the table above. The result is ridge regression carried out in the feature space $\phi$, a model that is linear in $\phi(x)$ and nonlinear in $x$. We never compute $\phi$. We only ever evaluate $k$.

Common kernels:

| Kernel | $k(x, z)$ | Implicit feature space |
|---|---|---|
| Linear | $x^Tz$ | the original predictors |
| Polynomial, degree $d$ | $(x^Tz + c)^d$ | all products of up to $d$ predictors |
| Gaussian (RBF) | $\exp\!\left(-\lVert x - z \rVert^2 / 2\sigma^2\right)$ | infinite-dimensional |

For the Gaussian kernel the feature space is infinite-dimensional, so the primal form cannot be written down at all. The dual form still requires only an $n \times n$ matrix.

A small example makes the idea concrete. For two predictors and the kernel $k(x, z) = (x^Tz)^2$:

$$(x_1z_1 + x_2z_2)^2 = x_1^2z_1^2 + 2x_1x_2z_1z_2 + x_2^2z_2^2 = \langle \phi(x), \phi(z) \rangle \qquad \phi(x) = \begin{bmatrix} x_1^2 \\ \sqrt{2}\,x_1x_2 \\ x_2^2 \end{bmatrix}$$

Squaring one inner product in two dimensions gives the same number as an inner product in a three-dimensional space of quadratic features.

## Relation to support vector machines

Support vector machines (Boser, Guyon & Vapnik, 1992; Cortes & Vapnik, 1995) have the same structure. The decision function is

$$f(x_*) = \sum_{i=1}^{n}\alpha_i\,y_i\,k(x_i, x_*) + b \qquad\qquad y_i \in \{-1, +1\}$$

and for a linear kernel the weight vector is again a combination of observations, $\hat{\beta} = \sum_i \alpha_i y_i x_i$. The geometry is the same as in kernel ridge regression. The differences come from the loss function:

| | Kernel ridge regression | Support vector machine |
|---|---|---|
| Loss | squared error | hinge loss |
| Solution | closed form, $(K + \lambda I)^{-1}y$ | quadratic program, no closed form |
| Dual coefficients $\alpha$ | all nonzero | mostly zero |
| Observations that define the model | all of them | the *support vectors*, those on or inside the margin |

A linear SVM with $n < p$ is the case $K = XX^T$.

Kernel ridge regression has another close relative. Its predictions equal the posterior mean of Gaussian process regression with the same kernel, with $\lambda$ as the noise variance.

## Worked example

Linear kernel: predictions on new data match ordinary ridge regression.

::::{tab-set}
:::{tab-item} MATLAB
:sync: matlab
```matlab
rng(6);
n = 30;  p = 200;  m = 10;                   % m = number of new (test) observations

X  = randn(n, p);                            % training data
Xs = randn(m, p);                            % test data ("X star")
y  = X(:, 1) - X(:, 2) + 0.3 * randn(n, 1);
lambda = 2;

K  = X  * X';                                % n x n: training vs training
Ks = Xs * X';                                % m x n: test vs training

alpha  = (K + lambda * eye(n)) \ y;          % fit
yhat   = K  * alpha;                         % fitted values, training data
yhat_s = Ks * alpha;                         % predictions, test data

% Same predictions as primal ridge regression
b = (X' * X + lambda * eye(p)) \ (X' * y);
assert(norm(yhat_s - Xs * b) < 1e-8)
assert(norm(yhat - X * b) < 1e-8)
fprintf('K is %d x %d, K* is %d x %d\n', size(K, 1), size(K, 2), size(Ks, 1), size(Ks, 2));
```

Output:

```text
K is 30 x 30, K* is 10 x 30
```
:::
:::{tab-item} Python
:sync: python
```python
import numpy as np
import matplotlib.pyplot as plt
from numpy.linalg import norm, solve

rng = np.random.default_rng(6)
n, p, m = 30, 200, 10                        # m = number of new (test) observations

X  = rng.standard_normal((n, p))             # training data
Xs = rng.standard_normal((m, p))             # test data ("X star")
y  = X[:, 0] - X[:, 1] + 0.3 * rng.standard_normal(n)
lam = 2

K  = X  @ X.T                                # n x n: training vs training
Ks = Xs @ X.T                                # m x n: test vs training

alpha  = solve(K + lam * np.eye(n), y)       # fit
yhat   = K  @ alpha                          # fitted values, training data
yhat_s = Ks @ alpha                          # predictions, test data

# Same predictions as primal ridge regression
b = solve(X.T @ X + lam * np.eye(p), X.T @ y)
assert norm(yhat_s - Xs @ b) < 1e-8
assert norm(yhat - X @ b) < 1e-8
print(f"K is {K.shape[0]} x {K.shape[1]}, K* is {Ks.shape[0]} x {Ks.shape[1]}")
```

Output:

```text
K is 30 x 30, K* is 10 x 30
```
:::
::::

A kernel is an inner product in a feature space:

::::{tab-set}
:::{tab-item} MATLAB
:sync: matlab
```matlab
x = [1; 2];  z = [3; 1];
phi = @(v) [v(1)^2; sqrt(2) * v(1) * v(2); v(2)^2];    % explicit quadratic features
assert(abs((x' * z)^2 - phi(x)' * phi(z)) < 1e-12)
fprintf('k(x,z) = (x''z)^2 = %g;  <phi(x), phi(z)> = %g\n', (x' * z)^2, phi(x)' * phi(z));
```

Output:

```text
k(x,z) = (x'z)^2 = 25;  <phi(x), phi(z)> = 25
```
:::
:::{tab-item} Python
:sync: python
```python
x = np.array([1.0, 2.0])
z = np.array([3.0, 1.0])

def phi(v):
    return np.array([v[0]**2, np.sqrt(2) * v[0] * v[1], v[1]**2])   # explicit quadratic features

assert abs((x @ z)**2 - phi(x) @ phi(z)) < 1e-12
print(f"k(x,z) = (x'z)^2 = {(x @ z)**2:g};  <phi(x), phi(z)> = {phi(x) @ phi(z):g}")
```

Output:

```text
k(x,z) = (x'z)^2 = 25;  <phi(x), phi(z)> = 25
```
:::
::::

A Gaussian kernel fits a nonlinear function with the same equations:

::::{tab-set}
:::{tab-item} MATLAB
:sync: matlab
```matlab
n  = 60;
x  = sort(6 * rand(n, 1) - 3);               % one predictor
y  = sin(2 * x) + 0.2 * randn(n, 1);         % nonlinear relationship
xs = linspace(-3, 3, 200)';                  % test points

rbf = @(a, b, sigma) exp(-(a - b').^2 / (2 * sigma^2));
sigma = 0.5;  lambda = 0.1;

K      = rbf(x, x, sigma);                   % n x n
Ks     = rbf(xs, x, sigma);                  % m x n
alpha  = (K + lambda * eye(n)) \ y;
f_kern = Ks * alpha;

f_lin  = xs * (x \ y);                       % linear fit, for comparison
truth  = sin(2 * xs);
fprintf('Test MSE against the true function: linear %.3f, Gaussian kernel %.3f\n', ...
    mean((f_lin - truth).^2), mean((f_kern - truth).^2));

figure('Color', 'w');  hold on;
plot(x, y, 'k.', 'MarkerSize', 12);
plot(xs, truth, 'k--', 'LineWidth', 1);
plot(xs, f_lin, 'LineWidth', 2);
plot(xs, f_kern, 'LineWidth', 2);
legend({'Data', 'True function', 'Linear ridge', 'Gaussian kernel ridge'}, ...
    'Location', 'southoutside', 'Orientation', 'horizontal');
xlabel('x');  ylabel('y');  title('Kernel ridge regression');
```

Output:

```text
Test MSE against the true function: linear 0.444, Gaussian kernel 0.006
```
:::
:::{tab-item} Python
:sync: python
```python
n  = 60
x  = np.sort(6 * rng.random(n) - 3)          # one predictor
y  = np.sin(2 * x) + 0.2 * rng.standard_normal(n)   # nonlinear relationship
xs = np.linspace(-3, 3, 200)                 # test points

def rbf(a, b, sigma):
    return np.exp(-(a[:, None] - b[None, :])**2 / (2 * sigma**2))

sigma, lam = 0.5, 0.1

K      = rbf(x, x, sigma)                    # n x n
Ks     = rbf(xs, x, sigma)                   # m x n
alpha  = solve(K + lam * np.eye(n), y)
f_kern = Ks @ alpha

f_lin  = xs * (x @ y) / (x @ x)              # linear fit, for comparison
truth  = np.sin(2 * xs)
print(f"Test MSE against the true function: linear {np.mean((f_lin - truth)**2):.3f}, "
      f"Gaussian kernel {np.mean((f_kern - truth)**2):.3f}")

fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(x, y, "k.", ms=8, label="Data")
ax.plot(xs, truth, "k--", lw=1, label="True function")
ax.plot(xs, f_lin, lw=2, label="Linear ridge")
ax.plot(xs, f_kern, lw=2, label="Gaussian kernel ridge")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_title("Kernel ridge regression")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4, frameon=False)
plt.tight_layout()
plt.show()
```

Output:

```text
Test MSE against the true function: linear 0.438, Gaussian kernel 0.012
```
:::
::::

![Kernel ridge regression with a Gaussian kernel fits a nonlinear function](images/linmaps6_fig1.png)

A linear SVM has the same form, with sparse dual coefficients. The MATLAB version needs the Statistics and Machine Learning Toolbox; the Python version uses scikit-learn.

::::{tab-set}
:::{tab-item} MATLAB
:sync: matlab
```matlab
rng(7);
n = 100;
Xsvm = [randn(n/2, 2) + 1.5; randn(n/2, 2) - 1.5];     % two classes
lab  = [ones(n/2, 1); -ones(n/2, 1)];

mdl = fitcsvm(Xsvm, lab, 'KernelFunction', 'linear');
sv  = mdl.IsSupportVector;

% The weight vector is a combination of the support vectors only
w = Xsvm(sv, :)' * (mdl.Alpha .* lab(sv));
assert(norm(w - mdl.Beta) < 1e-8)
fprintf('%d of %d observations are support vectors\n', sum(sv), n);
disp('All identities on this page verified.')
```

Output:

```text
5 of 100 observations are support vectors
All identities on this page verified.
```
:::
:::{tab-item} Python
:sync: python
```python
from sklearn.svm import SVC

rng = np.random.default_rng(7)
n = 100
Xsvm = np.vstack([rng.standard_normal((n // 2, 2)) + 1.5,
                  rng.standard_normal((n // 2, 2)) - 1.5])     # two classes
lab  = np.concatenate([np.ones(n // 2), -np.ones(n // 2)])

mdl = SVC(kernel="linear", C=1.0).fit(Xsvm, lab)
sv  = mdl.support_                           # row indices of the support vectors

# The weight vector is a combination of the support vectors only.
# dual_coef_ holds alpha_i * y_i for each support vector.
w = Xsvm[sv].T @ mdl.dual_coef_.ravel()
assert norm(w - mdl.coef_.ravel()) < 1e-8
print(f"{len(sv)} of {n} observations are support vectors")
print("All identities on this page verified.")
```

Output:

```text
8 of 100 observations are support vectors
All identities on this page verified.
```
:::
::::

## Practical notes

- **Centering.** With a nonlinear kernel you cannot center $\phi(x)$ directly, because it is never computed. Center the kernel matrix instead, $K_c = (I - \tfrac{1}{n}\mathbf{1}\mathbf{1}^T)K(I - \tfrac{1}{n}\mathbf{1}\mathbf{1}^T)$, or include an explicit offset.
- **Tuning.** Both $\lambda$ and the kernel parameters, such as $\sigma$, must be chosen, usually by cross-validation.
- **Cost.** Fitting scales with $n^3$ instead of $p^3$. Kernel methods suit problems with few observations and many (or implicitly infinite) features.
- **Interpretation.** With a nonlinear kernel there is no weight vector $\hat{\beta}$ in the original predictor space, so there is no direct counterpart of a weight map or a [Haufe pattern](linmaps3_haufe.md).

## Summary

- In the dual form, fitting and prediction depend on the data only through inner products between observations.
- Substituting a kernel $k(x, z)$ for the inner product fits a linear model in an implicit feature space.
- Kernel ridge regression: $\alpha = (K + \lambda I)^{-1}y$ and $\hat{y}_* = K_*\alpha$.
- SVMs share the same form and differ in the loss function, which makes their dual coefficients sparse.

## Activity

1. Change `sigma` to 0.05 and to 5 in the Gaussian kernel example. Describe what happens to the fit, and relate it to the bias–variance tradeoff.
2. Implement kernel ridge regression with the quadratic kernel $(x^Tz)^2$ and confirm that it gives the same predictions as primal ridge regression on the explicit features $\phi(x)$.

Code for this page: MATLAB script [linmaps6_kernel_trick.m](matlab_code/linmaps6_kernel_trick.m) · Python lab [linmaps6_kernel_trick_python.ipynb](labs/linmaps6_kernel_trick_python.ipynb)

## References

- Boser, B. E., Guyon, I. M., & Vapnik, V. N. (1992). A training algorithm for optimal margin classifiers. *Proceedings of the Fifth Annual Workshop on Computational Learning Theory (COLT '92)*, 144–152.
- Chu, C., Ni, Y., Tan, G., Saunders, C. J., & Ashburner, J. (2011). Kernel regression for fMRI pattern prediction. *NeuroImage, 56*(2), 662–673.
- Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine Learning, 20*(3), 273–297.
- Saunders, C., Gammerman, A., & Vovk, V. (1998). Ridge regression learning algorithm in dual variables. *Proceedings of the 15th International Conference on Machine Learning (ICML '98)*, 515–521.
