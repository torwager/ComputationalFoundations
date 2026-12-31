# Satterthwaite correction for degrees of freedom

The Satterthwaite approximation is used to approximate the effective degrees of freedom in situations where the assumption of homoscedasticity (equal variances) is not met. This approach provides a corrected degree of freedom, which can be particularly important in the context of t-tests with unequal variances and mixed models.

Given two sample variances $s^2_1$ and $s^2_2$ with respective sample sizes $n_1$ and $n_2$, the Satterthwaite approximation for the degrees of freedom is:

$$
\text{df}_{\text{Satterthwaite}} = \frac{\left(\frac{s^2_1}{n_1} + \frac{s^2_2}{n_2}\right)^2}{\frac{\left(\frac{s^2_1}{n_1}\right)^2}{n_1 - 1} + \frac{\left(\frac{s^2_2}{n_2}\right)^2}{n_2 - 1}}
$$

The numerator represents the squared sum of the individual variances divided by their sample sizes, while the denominator adjusts this sum based on the sample sizes minus one.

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
