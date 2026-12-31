
# Generalized Least Squares (GLS)

Generalized least squares (GLS) is an extension of the ordinary least squares (OLS) method used for regression analysis that allows for the weighting of cases and whitening of correlated residuals.

The standard GLM equation assumes that errors are IID, $ \sigma^2I $, where $I$ is an $n \times n$ identity matrix. This implies that the variances of all errors are equal and uncorrelated. But in many cases, the variances are not equal (i.e., show heteroscedasticity), including:

- Outliers: Some observations are assumed to come from a different distribution, perhaps with poor process control or data acquisition errors or artifacts
- Group differences in variance: Some groups (e.g., patient groups) have higher or lower error variances
- Missing data: If the observations reflect averages of lower-level observations, there may be less data for some observations than others.
- Time series autocorrelation: Observations are correlated across time

Generalized least squares is used in **robust regression**, **time series** models, and **mixed effects** models.

We begin with an error covariance matrix $\Sigma = \sigma^2 V$. Here $V$ is known: it describes the relative variances of the errors and the correlations among them. $\sigma^2$ is an overall scale, which we estimate from the data. In this case, the optimal solution is to project the cases onto the inverse of $V$. Define $W = V^{-1}$. The diagonals of $W$ reflect the weights on the cases.  The off-diagonal elements reflect what is needed to "decorrelate" the observations (sometimes called "whitening" or "sphering", in the sense that "white noise" is uncorrelated).  

The GLS solution minimizes the "decorrelated" SSE, which are projected onto a space defined by $W$, the inverse of the known covariance structure $V$:

$$ SSE = (y - X\beta)^TW(y - X\beta) $$

Using $\Sigma^{-1}$ in place of $W$ gives the same $\hat{\beta}$, because the two differ only by the constant $\sigma^2$.

Given a design matrix $X$, a response vector $Y$, and a weight matrix $W$, the normal equations are:

$$

(X^TWX)\hat{\beta}=X^TWy

$$

The GLS estimator $\hat{\beta}_{GLS}$ for the regression coefficients is given by:

$$
\hat{\beta}_{GLS} = (X^T W X)^{-1} X^T W Y
$$

With $W = V^{-1}$, the inner multiplication by $W$ is equivalent to applying a whitening/sphering transformation $Q$, with $Q^TQ = W$ (see below), to both $X$ and $y$. Whitening transforms a set of random variables with a known covariance structure into a set of new variables whose covariance is proportional to the identity matrix, meaning that they are uncorrelated and have equal variance.

## Weighted Least Squares

A special case is **weighted least squares**, in which W is a diagonal matrix such that the diagonals of W contain weights on the observations and the off-diagonals are 0.

If the errors are still assumed to be uncorrelated, but have unequal variance, then the optimal solution is to weight the observations by the inverse of their error variances. Weighting means that some observations have more influence on the regression slopes $\beta$ than others.

Generally, weighting applies if the error variances of some cases are known and assumed to be different than those of other cases. Alexander Craig Aitken (1936) showed that when a weighted sum of squared residuals is minimized, $\hat{\beta}$ is the Best Linear Unbiased Estimate if each weight is equal to the reciprocal of the variance of the measurement. The best in this context is the minimum variance estimate.  Thus, if we knew the variance of the observations, weighting by their inverse (the **precision**) would give us the BLUE.

This idea motivates the downweighting of outliers in **robust regression**, and the downweighting of low-precision groups of observations (e.g., low-precision subjects) in **mixed effects models**.

## Variance of $\hat{\beta}_{GLS}$ and BLUE

The generalization of the GLM to account for correlated variables and unequal variances is an extension of the GLM. Let $Q$ be the Cholesky decomposition of $W$, that is, a matrix such that $W = Q^TQ$. If we multiply each side by $Q$, applying $Q$ to both $X$ and $y$, we obtain $Qy=QX\beta + Q\epsilon$.

The SSE is ${(Q\epsilon)}^T(Q\epsilon)$

WLS therefore minimizes the weighted sums of squares, with weights of $Q^TQ=W$.

The residual variance $\sigma^2$ is:

$$
\hat{\sigma}^2 = \frac{\hat{e}^T W \hat{e}}{n - p}
$$

Where:
- $\hat{e}$ is a vector of residuals
- $W$ is the weight matrix, equal to $V^{-1}$, the inverse of the known covariance structure of the errors (so that $\Sigma = \sigma^2 V$)
- $n$ is the number of observations
- $p$ is the number of parameters estimated, including the intercept
- $n-p$ is the error degrees of freedom

The variance-covariance matrix of $\hat{\beta}_{GLS}$ is:

$$
\text{Var}(\hat{\beta}_{GLS}) = \sigma^2(X^T W X)^{-1}
$$

There are multiple choices of Q. The important constraint is that $Q^TQ = W = V^{-1}$. Some choices are:
1. Mahalanobis or ZCA whitening: $Q=V^{-1/2}$
2. Cholesky whitening: $Q=L^T$, where $L$ is the Cholesky decomposition of $V^{-1}$
3. PCA whitening

A few more details are in [this paper](https://www.sciencedirect.com/science/article/abs/pii/S1053811905000364) on robust regression and pages on [WLS](https://en.wikipedia.org/wiki/Weighted_least_squares), GLS, whitening, and the Faraway book.

## Relationship with Mahalanobis Distance

The GLS solution is closely related to the Mahalanobis Distance.  Mahalanobis distance is a measure of the distance between a point and the center of a distribution, taking into account the variances and covariances of the variables. It is especially useful in multivariate data analysis when variables are correlated. The distance is defined as:

$$
D^2 = diag((X - \bar{X}) \Sigma^{-1} (X - \bar{X})^T)
$$

Where:

- $D^2$ is the squared Mahalanobis distance
- $X$ is an $n \times p$ matrix of observations, where each row is a point in $p$-dimensional space
- $\bar{X}$ is the mean vector of the data.
- $\Sigma^{-1}$ is the inverse of the covariance matrix of the data.

With $X$ as an $n \times p$ matrix (rows are observations), as is our convention here, Matlab code for Mahalanobis distance is:
*d2 = diag((X - mean(X)) * inv(cov(X)) * (X - mean(X))')*

The Mahalanobis distance transforms the data into a space where the covariance matrix is the identity, and then computes the Euclidean distance in this transformed space. This allows it to account for correlations between variables and the relative variability of each variable. Thus, the distance is expressed in units of the standard deviation along the major axes of covariance. The distances are "whitened" or "sphered".

Mahalanobis distance is a multivariate distance metric widely used in cluster analysis and classification techniques. It is closely related to Hotelling's T-square distribution in multivariate statistical testing and Fisher's Linear Discriminant Analysis, a supervised classification method.

In the GLS case, if we consider a mean-zero residual error vector $e$ in $n$-dimensional space, where $n$ is the number of observations, the Mahalanobis distance becomes the weighted SSE, where each point is weighted by the inverse (co)variance of the errors:

$$
D^2 = e^T\Sigma^{-1}e
$$

$\Sigma$ here is the covariance of errors conditional on design matrix $X$ (i.e., on fixed effects), or $cov(\epsilon|X)$. If $\Sigma$ is diagonal (no correlations among errors), $\Sigma^{-1}$ is a matrix of the inverse variances:

$$
\begin{bmatrix}
1/\sigma^2_1 & 0 & 0 & \ldots & 0 \\
0 & 1/\sigma^2_2 & 0 & \ldots & 0 \\
\vdots & \vdots & \vdots & \ddots & \vdots \\
0 & 0 & 0 & \ldots & 1/\sigma^2_n \\
\end{bmatrix}
$$

This is the *weighted least squares* weight matrix.

## Iterative estimation: Unknown $\Sigma$

In practice, the true variance/covariance matrix $\Sigma$ is typically unknown. Thus, both the regression coefficients (betas) and the covariance structure of the errors (and thus the weights) must be estimated. As these depend on one another, iterative methods come into play. Some algorithms and methods used for this purpose are:

Cochrane-Orcutt Algorithm: An iterative procedure to deal with first-order autocorrelation (AR1) in time-series regression. It focuses on estimating the autocorrelation parameter and the regression coefficients iteratively. See [Iterative estimation of GLS models](glsiterativeestimation.md) for the steps.

Iterative Feasible Generalized Least Squares (IFGLS): This is a more generalized approach than the previous two and can be applied when the covariance structure is more complicated. It alternates between estimating the covariance structure from residuals and then the regression parameters using this structure until convergence.

Expectation-Maximization (EM) Algorithm: Especially useful when the error covariance matrix has certain parametric forms. The EM algorithm iterates between estimating the expected value of the likelihood function (E-step) and maximizing this expected value to update parameter estimates (M-step). See [this paper](https://www.tandfonline.com/doi/abs/10.1080/01621459.1988.10478693).

Newton-Raphson and Quasi-Newton Methods: These are optimization techniques that can be applied to the likelihood function in GLS problems, especially when estimating parameters of the covariance structure. They use information about the gradient (and possibly the second derivative) of the likelihood to find the parameter values that maximize (or minimize) it.

Generalized Estimating Equations (GEE): While not GLS in the strictest sense, GEE is another approach to handle correlated data, especially for repeated measures or clustered data. It provides a way to estimate regression parameters without fully specifying the entire covariance structure, using a "working" correlation matrix. Iterative methods are used to update parameter estimates based on this working correlation.

## GLS in Mixed Effects Models

Mixed effects models include both fixed and random effects. The fixed effects describe the average outcome. The random effects describe sources of random variation, and each source has its own variance, called a **variance component**. In a study with repeated measures on each person, there are at least two: the *between-person* variance (how much people differ from one another in their intercepts and slopes) and the *within-person*, or residual, variance (how much one person's observations vary around that person's own regression line). More generally, there is one set of variance components for each *level* of the data, such as observations within sessions, sessions within people, and people within sites, which is why these are also called multilevel or hierarchical models. Together, the variance components determine the error covariance $\Sigma$. Random effects that are shared by observations from the same person make those observations correlated, and the residual variance might also differ across people. GLS becomes particularly useful in this context.

When fitting mixed-effects models, the weights $W$ are used to adjust for this heteroscedasticity and correlation in the residuals. The weighted model gives more weight to observations with smaller variances (higher precision) and less weight to those with larger variances (lower precision).



## Extra considerations
### Gauss-Markov Theorem

The Gauss-Markov theorem is a fundamental result in the theory of linear regression. It states that, under certain conditions, the ordinary least squares (OLS) estimator has the smallest variance among all linear unbiased estimators. In other words, OLS is the Best Linear Unbiased Estimator (BLUE).

The conditions or assumptions of the Gauss-Markov theorem are:

1. Linearity: The response variable is a linear function of the parameters, plus error.
2. Full rank: No predictor is a perfect linear combination of the others, so $X^TX$ is invertible.
3. No endogeneity: The errors have mean zero and are unrelated to the predictors. (See below.)
4. Homoscedasticity: The variance of the errors is constant across all observations.
5. Uncorrelated errors: The errors of different observations are uncorrelated with one another. (Independent observations satisfy this.)

**Endogeneity.** A predictor is *endogenous* if it is correlated with the error term, and *exogenous* if it is not. When a predictor is endogenous, its estimated coefficient is biased, and the bias does not shrink as the sample size grows. The error term contains everything that affects the outcome and is not in the model, so there are several ways for a predictor to become correlated with it:

- **Omitted variables.** A variable that affects the outcome, and is correlated with a predictor, is left out of the model. Its effect is in the error term, so the error is correlated with that predictor. This is confounding.
- **Measurement error in a predictor.** Suppose the outcome depends on a true value $x$, but we observe $x^* = x + u$, where $u$ is measurement noise. Substituting into the model gives $y = \beta x^* + (\epsilon - \beta u)$. The new error term contains $u$, and so does the predictor $x^*$, so the two are correlated. The estimated slope is biased toward zero by the factor $var(x) / (var(x) + var(u))$, which is the reliability of the predictor. This is called attenuation, or regression dilution. Models that represent the noise in the predictors explicitly are called **errors-in-variables** models (examples are Deming regression, total least squares, and structural equation models with latent variables). Note that measurement error in the *outcome* does not cause this problem. It adds to the error variance, but it is not correlated with the predictors.
- **Simultaneity, or reverse causation.** The outcome also affects the predictor, so whatever influences the outcome, including the error, feeds back into the predictor.
- **Selection.** Whether an observation is included in the sample depends on the outcome.

**Which way is the bias?** It can go in either direction, so endogeneity does not always mean more false positives. The direction depends on the sign of the correlation between the predictor and the error:

- With an omitted variable $z$, the estimated slope for $x$ is shifted by (the effect of $z$ on the outcome) $\times$ (the slope of $z$ regressed on $x$). If those two have the same sign, the slope for $x$ is pushed upward. If they have opposite signs, it is pushed downward, and a real effect can be hidden or even reversed. For example, with a true slope of 0.3, an omitted variable with an effect of 0.5, and a correlation of +0.5 or -0.5 between $x$ and $z$, the estimated slope is 0.55 or 0.05.
- Random measurement error in a single predictor always biases its slope toward zero, which reduces power and does not create false positives for that predictor.
- Measurement error in a *covariate* is different. A noisy covariate removes only part of the variable it is meant to control for, and the rest is credited to the other predictors that are correlated with it. This does inflate false positives, and the inflation grows with sample size (Westfall & Yarkoni, 2016). In a simulation with 200 observations, a predictor with no effect, and a covariate correlated 0.5 with it, the false positive rate for the predictor was 0.06 when the covariate was measured perfectly, 0.12 when its reliability was 0.8, and 0.30 when its reliability was 0.6.

In practice, the direction is known only if you know the signs of the relationships with whatever was left out, which is usually what is in doubt.

Randomly assigning the values of a predictor, as in an experiment, guarantees that it is exogenous. With observational predictors, this assumption cannot be verified from the data alone.

It's important to note that the Gauss-Markov theorem does not require the errors to be normally distributed. However, for hypothesis testing and the construction of confidence intervals, the additional assumption of normally distributed errors is often made.

One of the Gauss-Markov assumptions is the homoscedasticity of errors. When this assumption is violated, OLS is no longer the Best Linear Unbiased Estimator (BLUE). However, WLS, when correctly specified with the inverse of the variances as weights, becomes BLUE. The "best" in BLUE refers to having the smallest variance among the class of linear unbiased estimators.

## References

Aitken, A. C. (1936). On least squares and linear combination of observations. *Proceedings of the Royal Society of Edinburgh, 55*, 42-48. https://doi.org/10.1017/S0370164600014346

Westfall, J., & Yarkoni, T. (2016). Statistically controlling for confounding constructs is harder than you think. *PLoS ONE, 11*(3), e0152719. https://doi.org/10.1371/journal.pone.0152719
