# Encoding maps from decoding models: the Haufe transformation

A multivariate decoding model assigns a weight to every predictor. It is tempting to read those weights as a map of where the signal is. This page explains why that fails, and how reverse regression ("level 3" on the [previous page](linmaps2_reconstruction.md)) gives a map that can be read that way.

## Weights and patterns answer different questions

There are two kinds of linear model relating predictors $X$ (for example, voxels or sensors) to an outcome $y$.

**Backward, or decoding, model.** Predict the outcome from all predictors together:

$$\hat{y} = X\hat{\beta}$$

The weights $\hat{\beta}$ are sometimes called a *filter*. They answer: *how should I combine the predictors to extract $y$?*

**Forward, or encoding, model.** Describe each predictor as a function of the outcome:

$$X = \hat{y}\,a^T + \text{noise}$$

The vector $a$ is called a *pattern*. Entry $a_j$ answers: *how much does predictor $j$ change when the decoded outcome changes by one unit?*

These are different questions. A predictor can have a large weight without carrying any signal, because it helps cancel noise in another predictor. A predictor can carry strong signal and have a near-zero weight, because another predictor carries the same signal. Haufe et al. (2014) showed that a weight map therefore cannot be interpreted as a map of signal, and gave the transformation from weights to patterns.

## The transformation

For centered $X$ and fitted values $\hat{Y} = X\hat{B}$, the pattern matrix is the regression of $X$ on $\hat{Y}$:

$$A = X^T\hat{Y}\,(\hat{Y}^T\hat{Y})^{-1} \qquad (p \times q)$$

With one outcome this is a ratio:

$$a = \frac{X^T\hat{y}}{\hat{y}^T\hat{y}}$$

Three equivalent ways to write it are useful.

**Covariance form.** Substitute $\hat{Y} = X\hat{B}$. The $(n-1)$ factors cancel, giving the formula as it appears in Haufe et al.:

$$A = \text{cov}(X)\,\hat{B}\,\big(\hat{B}^T\text{cov}(X)\,\hat{B}\big)^{-1} = \text{cov}(X)\,\hat{B}\;\text{cov}(\hat{Y})^{-1}$$

**One predictor at a time.** For a single outcome, entry $j$ is

$$a_j = \frac{\text{cov}(x_j, \hat{y})}{\text{var}(\hat{y})}$$

This is the slope from a simple regression of predictor $j$ on $\hat{y}$. The whole pattern is a set of $p$ separate univariate regressions. With several outcomes, each predictor is regressed on all the $\hat{y}$'s jointly. That equals separate univariate regressions only if the $\hat{y}$'s are uncorrelated.

**Pseudoinverse form.** Because $\hat{Y}^+ = (\hat{Y}^T\hat{Y})^{-1}\hat{Y}^T$,

$$A^T = \hat{Y}^+X \qquad\qquad \hat{X} = \hat{Y}A^T = \hat{Y}\hat{Y}^+X$$

$A$ contains coefficients, not predictions. The reconstruction $\hat{X}$ is a separate step. $\hat{Y}\hat{Y}^+$ is the hat matrix built from $\hat{Y}$, applied to each column of $X$.

## Centering

The formulas above require centered data. If $X$ and $\hat{y}$ have nonzero means and you apply $X^T\hat{y}/(\hat{y}^T\hat{y})$ directly, you get a regression through the origin, which is a different and usually meaningless answer. It is not enough to add the means back afterward.

Centering one side is sufficient. With $\hat{Y}_c$ equal to $\hat{Y}$ minus its column means:

$$A = X^T\hat{Y}_c\,(\hat{Y}_c^T\hat{Y}_c)^{-1} \qquad\qquad \hat{X} = \mathbf{1}\bar{x}^T + \hat{Y}_cA^T$$

The means of $X$ enter only in the reconstruction. This is the same as including an intercept in the regression of $X$ on $\hat{Y}$.

## A simplification for OLS

If $\hat{\beta}$ is the OLS solution, the residuals are orthogonal to $X$, so $X^T\hat{y} = X^Ty$. For a single outcome,

$$a = \frac{X^Ty}{\hat{y}^T\hat{y}} \;\propto\; \text{cov}(X, y)$$

The Haufe pattern of an OLS model is proportional to the ordinary univariate covariance map between each predictor and the outcome. This identity is exact for OLS. It holds only approximately for ridge and other regularized models, where the residuals are not orthogonal to $X$.

## Relation to structure coefficients

Psychometrics has long used **structure coefficients** to interpret regression weights (Courville & Thompson, 2001). The structure coefficient of predictor $j$ is its correlation with the fitted values:

$$r_{s,j} = \text{corr}(x_j, \hat{y})$$

This is the Haufe pattern in standardized units. A slope and a correlation differ only by a ratio of standard deviations:

$$r_{s,j} = a_j\,\frac{\text{sd}(\hat{y})}{\text{sd}(x_j)}$$

For OLS there is a second identity, $r_{s,j} = \text{corr}(x_j, y)/R$, where $R$ is the multiple correlation. Structure coefficients are the univariate correlations, rescaled by a constant.

So the two literatures arrived at the same advice. Do not interpret the weights alone. Look also at how each predictor relates to the model's output.

## MATLAB example: a channel that carries no signal

The example follows the two-channel illustration in Haufe et al. (2014). There is a signal $s$ and a distractor $d$. Channel 1 measures both. Channel 2 measures only the distractor.

```matlab
rng(3);
n = 500;
s = randn(n, 1);                            % signal we want to decode
d = randn(n, 1);                            % distractor, unrelated to the signal

X = [s + d,  d] + 0.05 * randn(n, 2);       % channel 1: signal + distractor
                                            % channel 2: distractor only
y = s + 0.1 * randn(n, 1);

X = X + [10 20];                            % give the data nonzero means,
y = y + 5;                                  % as real data would have

% Decoding model with an intercept
b    = [ones(n, 1) X] \ y;
bhat = b(2:end);
yhat = [ones(n, 1) X] * b;
fprintf('Decoding weights:  channel 1 = %5.2f, channel 2 = %5.2f\n', bhat);
```

Output:

```text
Decoding weights:  channel 1 =  0.99, channel 2 = -0.98
```

The best decoder subtracts channel 2 from channel 1. Channel 2 gets a weight near $-1$ even though it contains no signal at all. Its job is to cancel the distractor.

```matlab
% Haufe pattern: regress each channel on the centered fitted values
yc = yhat - mean(yhat);
A  = (X' * yc) / (yc' * yc);
fprintf('Encoding pattern:  channel 1 = %5.2f, channel 2 = %5.2f\n', A);
```

Output:

```text
Encoding pattern:  channel 1 =  1.00, channel 2 = -0.01
```

The pattern is near $[1, 0]$. It correctly shows that only channel 1 varies with the decoded signal.

```matlab
figure('Color', 'w');
bar([bhat A]);
set(gca, 'XTickLabel', {'Channel 1 (signal + distractor)', 'Channel 2 (distractor only)'});
legend({'Decoding weight', 'Encoding pattern (Haufe)'}, 'Location', 'southwest');
ylabel('Value');  title('Weights are not patterns');
```

![Decoding weights and encoding patterns for the two-channel example](images/linmaps3_fig1.png)

Now verify the equivalent forms:

```matlab
% Covariance form (Haufe et al., 2014)
C = cov(X);
assert(norm(A - C * bhat / (bhat' * C * bhat)) < 1e-8)

% One predictor at a time: slope of x_j regressed on yhat
A_uni = zeros(2, 1);
for j = 1:2
    c = cov(X(:, j), yhat);
    A_uni(j) = c(1, 2) / c(2, 2);
end
assert(norm(A - A_uni) < 1e-8)

% Pseudoinverse form
assert(norm(A - (pinv(yc) * X)') < 1e-8)

% Forgetting to center gives a different (wrong) answer
A_origin = (X' * yhat) / (yhat' * yhat);
fprintf('Without centering: channel 1 = %5.2f, channel 2 = %5.2f\n', A_origin);

% Reconstruction: add the means of X back
Xhat = mean(X) + yc * A';
fprintf('Variance in X explained by the reconstruction: %.2f\n', ...
    1 - norm(X - Xhat, 'fro')^2 / norm(X - mean(X), 'fro')^2);
```

Output:

```text
Without centering: channel 1 =  1.97, channel 2 =  3.85
Variance in X explained by the reconstruction: 0.34
```

The OLS simplification and the link to structure coefficients:

```matlab
Xc = X - mean(X);

% For OLS, X'yhat = X'y (after centering), so the pattern is proportional
% to the univariate covariance between each channel and y
assert(norm(Xc' * yc - Xc' * (y - mean(y))) < 1e-6)

% Structure coefficients: corr(x_j, yhat)
R   = corrcoef([X yhat y]);
r_s = R(1:2, 3);
assert(norm(r_s - A .* std(yhat) ./ std(X)') < 1e-8)   % pattern in standardized units
assert(norm(r_s - R(1:2, 4) / R(3, 4)) < 1e-8)         % = corr(x_j, y) / multiple R
fprintf('Structure coefficients: channel 1 = %5.2f, channel 2 = %5.2f\n', r_s);
```

Output:

```text
Structure coefficients: channel 1 =  0.72, channel 2 = -0.01
```

With several outcomes the matrix form is needed:

```matlab
Y2 = [s, d] + 0.1 * randn(n, 2);            % two outcomes: decode signal and distractor
Y2 = Y2 - mean(Y2);
B2 = Xc \ Y2;                               % p x q decoding weights
Yh = Xc * B2;
A2 = (Xc' * Yh) / (Yh' * Yh);               % p x q patterns
assert(norm(A2 - C * B2 / (B2' * C * B2)) < 1e-8)
disp('Weights (rows = channels, columns = outcomes):');   disp(B2)
disp('Patterns:');                                        disp(A2)
disp('All identities on this page verified.')
```

Output:

```text
Weights (rows = channels, columns = outcomes):
    0.9871    0.0066
   -0.9870    0.9943

Patterns:
    1.0064    0.9990
   -0.0067    0.9991

All identities on this page verified.
```

The second column of the pattern matrix, for the decoded distractor, is near $[1, 1]$: the distractor is expressed in both channels. The second column of the weight matrix is near $[0, 1]$: reading it out needs only channel 2.

## Cautions

- **Patterns depend on the estimated covariance.** With many predictors and few observations, $\text{cov}(X)$ is noisy. Computing $A$ as $X^T\hat{Y}_c(\hat{Y}_c^T\hat{Y}_c)^{-1}$ avoids forming the $p \times p$ covariance, but the estimate is only as good as the data.
- **A pattern is a marginal association.** It tells you which predictors covary with the model output. It does not tell you which predictors the model needs, which is what the weights say. The two views are complementary (Kriegeskorte & Douglas, 2019).
- **The transformation is defined for linear models.** For nonlinear decoders there is no single pattern.
- **Regularized weights.** The transformation can be applied to ridge or other regularized weights, and often is. The OLS identity $a \propto \text{cov}(X, y)$ then no longer holds exactly.

## Summary

- Decoding weights say how to extract a signal. Encoding patterns say where the signal is expressed.
- The Haufe pattern is the regression of each predictor on the model output: $A = X^T\hat{Y}_c(\hat{Y}_c^T\hat{Y}_c)^{-1}$.
- It is level 3 of the reconstruction hierarchy, and it equals the structure coefficient up to scaling.

## Activity

1. Increase the noise on channel 2 (for example to `0.5 * randn`). How do the weights change? How does the pattern change?
2. Refit the decoder with ridge regression (see the [ridge page](linmaps5_ridge_dual.md)) and compare its Haufe pattern with the univariate covariance map `Xc' * (y - mean(y))`. How close to proportional are they?

Script for this page: [linmaps3_haufe.m](matlab_code/linmaps3_haufe.m)

## References

- Courville, T., & Thompson, B. (2001). Use of structure coefficients in published multiple regression articles: β is not enough. *Educational and Psychological Measurement, 61*(2), 229–248.
- Haufe, S., Meinecke, F., Görgen, K., Dähne, S., Haynes, J.-D., Blankertz, B., & Bießmann, F. (2014). On the interpretation of weight vectors of linear models in multivariate neuroimaging. *NeuroImage, 87*, 96–110.
- Kriegeskorte, N., & Douglas, P. K. (2019). Interpreting encoding and decoding models. *Current Opinion in Neurobiology, 55*, 167–179.
