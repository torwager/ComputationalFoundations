# Satterthwaite correction for degrees of freedom

The Satterthwaite approximation is used to approximate the effective degrees of freedom in situations where the assumption of homoscedasticity (equal variances) is not met. This approach provides a corrected degree of freedom, which can be particularly important in the context of t-tests with unequal variances and mixed models.

Given two sample variances $s^2_1$ and $s^2_2$ with respective sample sizes $n_1$ and $n_2$, the Satterthwaite approximation for the degrees of freedom is:

$$
\text{df}_{\text{Satterthwaite}} = \frac{\left(\frac{s^2_1}{n_1} + \frac{s^2_2}{n_2}\right)^2}{\frac{\left(\frac{s^2_1}{n_1}\right)^2}{n_1 - 1} + \frac{\left(\frac{s^2_2}{n_2}\right)^2}{n_2 - 1}}
$$

The numerator represents the squared sum of the individual variances divided by their sample sizes, while the denominator adjusts this sum based on the sample sizes minus one.

**Where the formula comes from.** The variance of the difference between the two means is estimated by $s^2_1/n_1 + s^2_2/n_2$. This is a sum of two variance estimates that have different degrees of freedom and, when the variances are unequal, different sizes. It is not distributed as chi-square. Satterthwaite (1946) proposed approximating its distribution with the chi-square distribution that has the same mean and variance. A chi-square variable with $\nu$ degrees of freedom, multiplied by a constant, has $\nu = 2 \times \text{mean}^2 / \text{variance}$. Here, the mean of the estimate is $\sigma^2_1/n_1 + \sigma^2_2/n_2$, and its variance is $2(\sigma^2_1/n_1)^2/(n_1 - 1) + 2(\sigma^2_2/n_2)^2/(n_2 - 1)$. Putting these into the expression for $\nu$, and replacing the unknown population variances with the sample variances, gives the formula above. Welch (1947) derived the corresponding test for comparing means, so the result is often called the Welch-Satterthwaite equation.

The result is always between the smaller of $n_1 - 1$ and $n_2 - 1$, and $n_1 + n_2 - 2$. It is close to $n_1 + n_2 - 2$ when the two terms $s^2/n$ are balanced, and close to the degrees of freedom of one group when that group's term dominates. The degrees of freedom reflect how precisely the variance is estimated.

**Satterthwaite's Approximation for Degrees of Freedom (DF):**

The Satterthwaite approximation is often employed in the context of linear mixed models, where the degrees of freedom for tests of fixed effects are not trivially obtained. The approximation provides a way to estimate these degrees of freedom.

Let's say you're comparing the means of two populations with unequal variances. Satterthwaite's formula is used to approximate the effective degrees of freedom in situations when the two samples have unequal variances, leading to the use of a modified t-test known as the "Welch's t-test."

Note that Welch's t-test compares means. It allows the variances to differ, but does not test whether they differ. To test whether the variances themselves are different, use Levene's test, which is an ANOVA on the absolute deviations of each observation from its group mean. The Brown-Forsythe test is the same, but uses deviations from the group median, which makes it more robust when the data are skewed or have outliers. It is usually the better choice. (In Matlab: `vartestn(y, group, 'TestType', 'BrownForsythe')`. In Python: `scipy.stats.levene(a, b, center='median')`.) These tests do not use the Satterthwaite approximation.

In matrix notation, we can represent this in terms of the residual-inducing matrix $R$ and the variance-covariance matrix of the residuals, $V$.

The basic form in scalar notation is:

$$ \text{DF} = \frac{(s_1^2/n_1 + s_2^2/n_2)^2}{(s_1^2/n_1)^2/(n_1-1) + (s_2^2/n_2)^2/(n_2-1)} $$

In matrix notation, with $X$ as the design matrix, and using the residual-inducing matrix concept, the formula gets a bit more involved. For the sake of simplicity, let's look at the variance-covariance matrix of the residuals, which can be written in terms of the design matrix $X$ and the residual-inducing matrix $R$, such that:

$$ V = R \Sigma R' $$

Where:
- $R = I - X(X'X)^{-1}X'$ is the residual-inducing matrix.
- $\Sigma$ is the error variance-covariance matrix.

Using this concept, and considering the Satterthwaite approximation, the degrees of freedom can be written in terms of trace operations:

$$ \text{DF} = \frac{[\text{trace}(R V)]^2}{\text{trace}(R V^2)} $$

Because $R$ is symmetric and idempotent, this is the same as $[\text{trace}(R\Sigma)]^2 / \text{trace}(R\Sigma R\Sigma)$, the form given for an ordinary least squares fit with correlated errors in the [introduction to mixed effects](mixedfx1_intro.md). This is a general form for the degrees of freedom based on the residual-inducing matrix and the error covariance. Note, the exact computation can vary based on the specific model and its assumptions.

For regression with correlated errors, and for how mixed-model software applies the same idea when the covariance is estimated, see [Degrees of freedom in mixed models](mixedfx1_intro.md#degrees-of-freedom-in-mixed-models).

## References

Brown, M. B., & Forsythe, A. B. (1974). Robust tests for the equality of variances. *Journal of the American Statistical Association, 69*(346), 364-367. https://doi.org/10.1080/01621459.1974.10482955

Satterthwaite, F. E. (1946). An approximate distribution of estimates of variance components. *Biometrics Bulletin, 2*(6), 110-114. https://doi.org/10.2307/3002019

Welch, B. L. (1947). The generalization of 'Student's' problem when several different population variances are involved. *Biometrika, 34*(1-2), 28-35. doi:10.1093/biomet/34.1-2.28

Worsley, K. J., & Friston, K. J. (1995). Analysis of fMRI time-series revisited—again. *NeuroImage, 2*(3), 173-181. https://doi.org/10.1006/nimg.1995.1023
