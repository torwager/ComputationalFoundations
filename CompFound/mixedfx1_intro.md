# Mixed effects: Introduction

Note: This is not intended to be a full treatment of mixed effects, and this tutorial assumes you have some exposure. It does review a few key concepts, however.

Mixed effects models extend the idea of GLS to more complex error structures. In particular, errors can be correlated because they belong to the same **group**. Groups can include multiple measures taken from the same:
- Participant: e.g. trials in a psychology study, or time points in a physiological study (e.g., fMRI)
- Geographic area: e.g., zip code, in epidemiological or political studies
- Item: e.g., individual pictures, words, or other stimuli in a psychology experiment
- Family: e.g., twins or extended family members
- Cohort: e.g., the same group in a group therapy study
- Time frame: e.g., day, if multiple participants are tested on a given day
- Experimenter: e.g., therapist, nurse, or other experimental personnel

In some cases we are interested in the variation across specific levels of these and other experimental variables. In other cases, we would like to **generalize** across levels of these variables. For example, in a marketing study, we may be interested in the difference between two specific items, Advertisement A vs. B. We may test participants in groups, and we would like to generalize across the groups to the population of people exposed to the ad at large. In this case, quantifying the uncertainty (i.e., error variance) so that we can have an appropriate level of confidence in generalizing to new groups requires accounting for the possibility that there may be a random effect of the particular group in which a person is tested.

As with any GLM, we would like to estimate and make inferences about the population values of some **fixed effects**. Fixed effects are those for which differences across the levels of the specific variables tested are meaningful to us.  e.g.:
- Drug: Prozac vs. placebo
- Sex: Male vs. female
- Item: Advertisement A vs. B

We model these in the design matrix, $X$.

Effects whose levels we would like to generalize over when making inferences on the fixed effects must be modeled in the error structure, $\Sigma$. These are **random effects**. We estimate parameters for **variance components**--generally, one for residual variance $\sigma^2$ and a series of parameters reflecting the variances and covariances across observations from the same group. Each variance component describes one source of random variation. With repeated measures on each participant, the residual variance is the *within-person* variance, and the variances of the random intercepts and slopes are *between-person* variances. If the data have more levels (for example, trials within sessions within participants within sites), there are variance components for each level. In the example above, Item would be modeled as fixed (estimated with $\hat\beta$), and Group would be random (estimated with $\hat{U}$ below).

$\Sigma$ is structured so that errors on observations from the same groups may be correlated. In the OLS case, $\Sigma=\sigma^2I$. In the general mixed effects case, the diagonal elements may be unequal across blocks of observations, reflecting different error variances across different groups or subsamples. The off-diagonal elements will reflect error covariance among observations collected from the same groups.  We model this structure by estimating parameters reflecting these covariances.

## Within- and between-person effects
In psychology and neuroscience experiments (and many other types of studies), it is very common to collect multiple observations from the same individuals.  It is also common to manipulate and/or test effects that vary *within-person*, e.g., an experimental manipulation of a factor where each person experiences all the levels of a factor. These are **within-person** effects. Examples include:

- Multiple levels of experimental pain intensity administered within-person
- Difficult and easy math questions assessed within-person
- Repeated measures across time: Participants are assessed pre- and post-intervention (as with the Ashar dataset)
- Treatment (in a **crossover** design, in which each person experiences each treatment)
- Age (in a **longitudinal** study)

These effects would usually be treated as fixed effects. If each person experiences each level of the effect, they are said to be **crossed** with person. In rare cases, e.g., people sampled over multiple years but at different ages, or with missing data, they may not be fully crossed.

Other things being equal, within-person effects have much lower error variances and are much less susceptible to confounds, because they eliminate many sources of variability among people that can influence the observations. With such effects, "Each person serves as their own control". Fully crossed designs are also the most powerful.

Another class of variable is assessed only at the person-level, with one value per person. These are **between-person** variables.
Examples include:
- Patient status (patient or control)
- Treatment (in a **parallel groups** design, in which each person experiences only one treatment)
- Age (in a **cross-sectional** study)
- Sex

These effects would usually be treated as fixed effects. People are **nested** within these effects, since each person experiences or belongs to only one level of the variable.   

Together, these two kinds of effects can be thought of as organized in a **hierarchy**, with the **1st level** reflecting within-person effects, and the **2nd level** reflecting between-person effects. The intercept at the 2nd level reflects the expected (average) within-person observation when all 2nd-level (between-person) predictors are at 0.

## Crossed and nested random effects

If lower-level effects are nested within or crossed with a random effect (e.g., participant), we need to specify that the errors are grouped by that random effect.

Here are some common structures:
![structure1](images/mixedfx_structural_diagrams1.png)

In the sleepstudy dataset, day (fixed) is measured within-participant. These are crossed, because each participant is measured on each day.  We would model this in Wilkinson notation with the term *(day | participant)*.

In the Ashar pain dataset, time (fixed) is measured within-participant (Pre- vs. Post treatment scores). Time is crossed with participant, because each participant is measured at each time.  Group (3 levels, fixed) is between-participant, as each participant belongs to only one group. We are most interested in the Group x Time interaction (or, perhaps better, the effect on Post controlling for Pre). The errors on the Group effect are *not* grouped by participant, but the errors on Time are.  We would therefore model Group with only fixed effects, and time grouped by the random participant effect. In Wilkinson notation: *Group + Time + Group x Time + (Time | participant)*.

Note, however, that with only one observation per participant at each of the two time points, the random slope for Time cannot be separated from the residual error. The model has four variance parameters (the variance of the intercepts, the variance of the slopes, their covariance, and the residual variance), but two observations per person provide only three variances and covariances to estimate them from. The estimable model is *Group + Time + Group x Time + (1 | participant)*. This is valid because, in this special case, the variation across participants in the effect of Time is included in the error term. With complete data, the tests of Time and Group x Time are then identical to tests on the Post - Pre difference scores. If there are multiple observations per participant at each time point, random slopes should be modeled as well as the random intercept. (Random slopes can also be estimated with one observation per time point when there are more than two time points and time is modeled as a linear trend, as with day in the sleepstudy data above.)

Random effects can be crossed or nested as well. Below, Items (e.g., emotional pictures) are nested within Valence (negative or positive for simplicity, but this could be a continuous variable as well). If we are interested in generalizing to new Items, we should model item-related variance as a random effect.
![structure1](images/mixedfx_structural_diagrams2.png)

If each Item I1...Ik is measured for each person, Item and Participant are **crossed**.
We would indicate that with separate random effects:  *Valence + (Valence | participant) + (1 | Item)*. This means that each unique item has its own item-level mean estimate in the model, and the Item-level variance is independent of the Participant-level variance.

However, if  each Item I1...Ik is measured on only ONE person, so that different participants see different items, Item and Participant are **nested**.
We would indicate that with a nested random effects:  *Valence + (Valence | participant/item)*. However, if you do not have multiple measures on each item, you cannot estimate such a model, because you can't separate item-level variance from residual error variance.

Designs can have combinations of crossed and nested random and fixed factors.
Here are some more examples, from [Krzywinski 2014 Nature Methods](papers/Krzywinski_et_al-2014-Nature_Methods.pdf):  
![crossednestedfactors.png](images/crossednestedfactors.png)

This schematic uses mouse instead of person, but the same principles apply. We always want to model mouse as a random effect. Unique cells assessed are also a random factor. If we  assess each cell only once, we don't need to model cell as a random effect explicitly; no errors are grouped by cell if there is only one observation per cell. But if we assess each cell multiple times through "technical replicates" (multiple tests of an assay), yielding multiple observations per cell, then we must include Cell as a random effect nested within Mouse.

(a) Has only fixed factors. This would be a design in which different animals are used in different combinations of treatments. Our model would have fixed effects of Drug * Dose * Diet (the 3-way interaction implies all main effects and pairwise interactions are also estimated). These are included automatically. As diagrammed, only one cell is assessed and there are no "technical replicates", so there are no random effects.

(b) Is a "parallel groups" design in which different mice are tested on each of 2 drugs. We'd model Drug + (1 | Mouse). Errors are grouped by mouse (with multiple observations per mouse), but Drug is not assessed within-mouse (i.e., crossed with mouse). If there is only one measurement per cell, we do not need to model Cell as a random effect, because no errors are grouped by Cell.  However, if we have technical replicates, we would model Cell as a random effect as well, in which case we would have **nested random effects**. We'd model  Drug + (1 | Mouse/Cell). The random effects include an intercept only, because we do not have Drug effects varying within-Mouse or within-Cell (i.e., Drug and Mouse are not crossed), so we cannot estimate the Drug x Mouse interaction or Drug x Cell interaction.

(c) Is a "within-participant crossover" design, where Drug is crossed with Mouse.  We would model this Drug + (Drug | Mouse).  This models the Drug x Mouse interaction (the differences in Drug effect across individual levels of Mouse) and includes it in the error term. Equivalently, we can say that it estimates the error variance in the slope of Drug (Drug effect) across mice.

Including (Drug | Mouse) implies a random intercept term as well, which is included automatically. Thus, this is equivalent to (1 + Drug | Mouse).

Most models will also include error covariance terms for the random effects terms as well. Here, this means that the variances across individual mice in the intercept (1) and slope (Drug) may be correlated, and the mixed effects model estimates cov(intercept, Drug). If we wanted to explicitly assume uncorrelated random effects, we would separate the terms like so: (1 | Mouse) + (0 + Drug | Mouse).

If there are technical replicates, i.e., multiple observations per cell, we'd model both the random effects crossed with Drug and the nested structure, i.e., Drug + (Drug | Mouse/Cell).

(d) Tests different drugs on different cells extracted from 2 tissues. Drug and Tissue are fixed because we are interested in these specific drugs and tissues (not generalizing to new ones). All effects are crossed with Mouse, so we'd do Tissue * Drug + (Tissue * Drug | Mouse)

**!Important!** In all the cases with random effects above, if we ignore the random error structure, we will (a) not estimate the error variance correctly, and (b) not adjust the degrees of freedom correctly. This invalidates statistical inferences made on fixed effects. More detail is below.

Here is a guide to Wilkinson notation for a number of common structures:
![Wilkinson](images/wilkinsonnotation.png)

[This page](https://www.mathworks.com/help/stats/wilkinson-notation.html) on Wilkinson notation is also really helpful!

For more on crossed and nested random effects, see
[Krzywinski 2014 Nature Methods](papers/Krzywinski_et_al-2014-Nature_Methods.pdf)

the Clapham mixed effects video on Youtube:
[![Clapham](https://img.youtube.com/vi/QCqF-2E86r0/0.jpg)](https://www.youtube.com/watch?v=QCqF-2E86r0)

## Two-stage summary statistics and mixed effects

Let's see how this maps onto the Ashar clinical trial dataset.

What we have done so far with the Ashar dataset is a version of a mixed effects model.
It is a **two-stage summary statistics** approach.

Time (Post vs. Pre-treatment) is a within-person (1st-level) variable.
Group (PRT vs. Placebo vs. Control) is a between-person (2nd-level) variable.
Pain (BPI) is the outcome or DV.

Previously, we used two approaches:
1. We estimated a difference score, Post - Pre-treatment Pain, for each individual. This is a within-person contrast. Then, we used a GLM to assess the effect of Group (2 regressors) on the difference scores. The F-test for Group corresponds to a one-way ANOVA on improvement scores by Group, and we coded the 2 regressors for Group to estimate specific contrasts of interest (PRT - Placebo, mean(PRT + Placebo) - Control).
2. We analyzed Group differences in Post-treatment scores (the pain measure expected to show a group difference) controlling for Pre-treatment Pain. This entailed including regressors for Group (as above) and a continuous covariate for Pre-treatment Pain.

The data were organized in a "wide format" table, with only one row per participant. Therefore, when we ran the analyses above, $y$ was always an $[m x 1]$ vector with 1 value for each of $m$ participants. Assuming participants' errors are uncorrelated, the OLS approach is valid.  

The difference scores are contrast values, with a [1 -1] contrast across the **within-person** variable Time (pre vs. post)

The group membership (PRT, Placebo, Control) is a **between-person** variable, because each person has only one value.

Therefore, we used contrasts to estimate summary statistics for each person that capture the within-person effects, and analyzed the between-person effects on those difference scores using a single-level GLM. This corresponds to testing the [Group x Post vs. Pre-treatment] interaction.  

Another way to do this is using a mixed effects model.  Instead of organizing data in a "wide format" table with one row per participant, we can use the "long format" table, in which $y$ (i.e., Pain) is an $[mk x 1]$ vector with $k$ values measured for each of $m$ participants. We model the correlation between within-person repeated measures (Pre and Post-treatment pain) by including a random effect of participant in the error model.

We explore that in the next module.

## Degrees of freedom in mixed models

Most mixed models do not usually directly estimate the individual participants' predictions (or, more generally, individual level effects for any random effect). Instead, they estimate the variances across levels of those predictions, and use generalized least squares (GLS) to decorrelate the error and estimate the error degrees of freedom (dfe).  (The dfe is debated, and some packages like lmer decline to estimate degrees of freedom).

Two ways to obtain P-values for fixed effects are:
1. Use the Satterthwaite approximation to estimate the dfe. For within-person variables crossed with a random effect of participant, these should usually be close to the number of participants. The same holds for effects nested within or crossed with a random effect.

2. Use model comparison with a likelihood ratio test to compare models with and without a fixed effect of interest (but keeping the random effects in the reduced model).

### Satterthwaite

**The idea.** A t-test or F-test needs an estimate of a variance. The t and F distributions assume that this estimate behaves like a chi-square variable with a known number of degrees of freedom. A chi-square variable with $\nu$ degrees of freedom is a sum of $\nu$ independent squared normal values that all have the same variance. The residual variance from an OLS model with independent errors is exactly like this, with $\nu = n - p$.

In many situations the variance estimate is still a sum of squared values, but they are correlated with one another, or they contribute unequally. Examples are a comparison of two groups with unequal variances, a regression with correlated errors, and a mixed model, where the standard error of a fixed effect combines several variance components. The estimate is then not distributed as chi-square with any number of degrees of freedom.

Satterthwaite (1946) proposed approximating the distribution of such an estimate with the chi-square distribution that has the same mean and variance. Welch (1947) developed the same approach for comparing means of groups with unequal variances. A chi-square variable with $\nu$ degrees of freedom, multiplied by a constant $a$, has mean $a\nu$ and variance $2a^2\nu$. Solving for $\nu$ gives:

$$
\nu = \frac{2 \, (\text{mean of the variance estimate})^2}{\text{variance of the variance estimate}}
$$

This is the Satterthwaite approximation. All of the formulas below are this equation, applied to different variance estimates. It says that the degrees of freedom measure how precisely the variance itself is known: the more variable the variance estimate, the fewer the degrees of freedom, and the wider the tails of the t distribution used for the test.

**In matrix form.** Suppose that the residuals can be written as $e = Mz$, where $z$ is a vector of independent normal values with variance $\sigma^2$, and $M$ is the matrix that turns them into residuals. The residual sum of squares $e^Te$ has mean $\sigma^2 tr(M^TM)$ and variance $2\sigma^4 tr(M^TMM^TM)$. Putting these into the equation above:

$$
dfe = \frac{[tr(M^TM)]^2}{tr(M^TMM^TM)}
$$

Why does the formula look like this? The residual sum of squares is a weighted sum of independent squared normal values, and the weights are the eigenvalues $\lambda_j$ of $M^TM$. The formula is $(\sum_j \lambda_j)^2 / \sum_j \lambda_j^2$. If $k$ of the weights are equal and the rest are zero, this is exactly $k$. If the weights are unequal, so that a few of the squared values dominate the sum, it is less than the number of nonzero weights. It is the effective number of equally weighted, independent pieces of information that the variance estimate is based on.

**Independent errors.** With OLS, the residuals are $e = R\epsilon$, where $R$ is the residual-inducing matrix and the errors $\epsilon$ are independent. So $M = R$. Given the hat (projection) matrix:

$$
H = X(X^TX)^{-1}X^T
$$

$$
R = I - H
$$

the degrees of freedom for the model and for the error are:

$$
\frac{[tr(H^TH)]^2}{tr(H^THH^TH)} \quad \text{and} \quad \frac{[tr(R^TR)]^2}{tr(R^TRR^TR)}
$$

```matlab
% Matlab code
H = X * inv(X'*X) * X';
dfmodel_Satt = trace(H'*H)^2/trace(H'*H*H'*H) % Degrees of freedom for the column space (model)

R = eye(size(H)) - H;  % Residual-inducing matrix
dfe_Satt = trace(R'*R)^2/trace(R'*R*R'*R)     % Error degrees of freedom
```

$H$ and $R$ are projection matrices, whose eigenvalues are all 1 or 0, so these equations simply return $p$ for the model and $n - p$ for the error. No approximation is involved. The equations become useful when the errors are correlated. Given a known correlation matrix $V$, so that the errors have covariance $\sigma^2V$, there are two cases.

**Case 1: Correlated errors, and the model is fit with ordinary least squares anyway.** $H$ and $R$ are as above, but the errors are no longer independent, so $M$ is no longer $R$. Correlated errors can be written as $\epsilon = V^{1/2}z$, where $z$ is uncorrelated and $V^{1/2}$ is the matrix square root of $V$ (so that the covariance of $\epsilon$ is $\sigma^2 V^{1/2}V^{1/2} = \sigma^2 V$). The residuals are then $e = R\epsilon = RV^{1/2}z$. The matrix that turns uncorrelated noise into residuals is $M = RV^{1/2}$. Putting this into the matrix equation gives (Worsley & Friston, 1995):

$$
dfe = \frac{[tr(RV)]^2}{tr(RVRV)}
$$

This is smaller than $n - p$ when the errors are correlated, and equals $n - p$ when $V = I$. For example, with $n = 40$, $p = 3$, and first-order autoregressive errors with correlation 0.5 between neighboring observations, it is about 23 rather than 37. Correlated errors make some combinations of the residuals vary much more than others, so the residual sum of squares is dominated by fewer independent pieces of information. (Note that the correlation enters as $V^{1/2}$ in $M$, and so as $V$ in the result. Using $M = RV$ would apply the correlation twice, and gives a dfe that is much too small.)

The correlated errors affect two other quantities as well, and all three are needed for a valid t-test (Worsley & Friston, 1995):

$$
\hat{\sigma}^2 = \frac{e^Te}{tr(RV)}
$$

$$
Var(\hat{\beta}) = \sigma^2 (X^TX)^{-1}X^TVX(X^TX)^{-1}
$$

$$
t = \frac{c^T\hat{\beta}}{\sqrt{\hat{\sigma}^2 \, c^T(X^TX)^{-1}X^TVX(X^TX)^{-1}c}}, \quad \text{with } dfe = \frac{[tr(RV)]^2}{tr(RVRV)}
$$

where $c$ is a contrast vector. With $V = I$, these reduce to the usual OLS expressions.

**Case 2: The model is fit with GLS, using the known $V$.** The GLS solution for $H$ and $R$ are:

$$
H = X(X^TV^{-1}X)^{-1}X^TV^{-1}
$$

$$
R = I - H
$$

GLS decorrelates (whitens) the residuals, and the residual variance is estimated from the whitened residuals, $\hat{\sigma}^2 = e^TV^{-1}e / (n - p)$. In this case the dfe is exactly $n - p$, and no approximation is needed.

Why does the correlation not reduce the dfe here? Whitening multiplies both sides of the model by a matrix $Q$ with $Q^TQ = V^{-1}$, giving $Qy = QX\beta + Q\epsilon$. The new errors $Q\epsilon$ are uncorrelated and have equal variance. This is an ordinary regression with $n$ observations and $p$ parameters, so its residual variance estimate is a sum of $n - p$ independent, equally weighted squared values.

The cost of the correlation has not disappeared. It appears in the standard errors, not in the dfe. The dfe describes only how precisely $\sigma^2$ is estimated. How precisely $\beta$ is estimated is given by:

$$
Var(\hat{\beta}) = \sigma^2(X^TV^{-1}X)^{-1}
$$

With positively correlated errors, neighboring observations partly repeat one another, so there is less information about any predictor that changes slowly across observations. In the example above ($n = 40$, autoregressive correlation of 0.5), the standard error of the slope of a linear trend is 1.6 times larger than it would be with independent errors, and for a predictor that alternates in blocks of 10 observations it is 1.35 times larger. (For a predictor that alternates from one observation to the next, it is smaller.) The t-statistic is reduced accordingly, even though its dfe is still $n - p$.

**The general form.** The two cases are special cases of one result. Apply any filter matrix $K$ to both the data and the design, $Ky = KX\beta + K\epsilon$, and fit the filtered model by ordinary least squares. Let $R$ be the residual-inducing matrix for the filtered design $KX$, and let $V_K = KVK^T$ be the correlation matrix of the filtered errors. Then:

$$
dfe = \frac{[tr(RV_K)]^2}{tr(RV_KRV_K)}
$$

With no filtering ($K = I$), this is Case 1. With whitening ($K = Q$), $V_K = I$ and the dfe is $n - p$, which is Case 2. Worsley and Friston (1995) introduced this form for fMRI time series, where $K$ was a temporal smoothing filter.

**The Worsley-Friston dfe is not an alternative to Satterthwaite.** It is the Satterthwaite approximation, applied to the residual sum of squares of a model with one variance parameter and a known correlation matrix. The two names give different numbers in practice only because they are used for different problems:

- The Worsley-Friston form treats $V$ as known. The only thing estimated is one $\sigma^2$, from all $n$ observations, so the dfe is somewhat below $n - p$.
- In a mixed model, $V$ is itself estimated, from several variance components. The same approximation, applied there, gives a dfe that is usually close to the number of participants, which is much smaller (see [When $V$ is estimated](#when-v-is-estimated) below).

So the Worsley-Friston dfe is the larger (more generous) of the two, but only because it leaves out the uncertainty in $V$. It is appropriate when $V$ really is known or is estimated very precisely, and too generous otherwise.

```matlab
% Matlab code
% Simulate a known autocorrelated error structure (AR(1))
c = 0.5.^[0:size(X, 1)-1];  % autocorrelation matrix V under ar(1) with rho = 0.5
V = toeplitz(c);
figure; imagesc(V)

% Case 1: OLS fit, correlated errors
H = X * inv(X'*X) * X';                     % Hat matrix
R = eye(size(H)) - H;                       % Residual-inducing matrix
dfe_Satt = trace(R*V)^2 / trace(R*V*R*V)    % Effective error degrees of freedom (less than n - p)

% The same number from the matrix equation, using the matrix that turns
% uncorrelated noise into the residuals
M = R * sqrtm(V);
dfe_Satt2 = trace(M'*M)^2 / trace(M'*M*M'*M)

% Case 2: GLS fit with known V
H = X * inv(X'*inv(V) * X) * X' * inv(V);   % Hat matrix
R = eye(size(H)) - H;                       % Residual-inducing matrix
dfe_GLS = trace(R' * inv(V) * R * V)        % Error degrees of freedom: exactly n - p

% The same number from the general form: whiten, then fit by OLS
Q = inv(sqrtm(V));                          % Whitening matrix, Q'*Q = inv(V)
QX = Q * X;
R = eye(size(H)) - QX * inv(QX'*QX) * QX';  % Residual-inducing matrix for the whitened design
VK = Q * V * Q';                            % Correlation of the whitened errors: the identity matrix
dfe_GLS2 = trace(R*VK)^2 / trace(R*VK*R*VK)
```

For a two-sample t-test with unequal variances (Welch's t-test), the same idea gives the familiar Welch-Satterthwaite dfe. See [Satterthwaite correction for degrees of freedom](satterthwaite.md).

(when-v-is-estimated)=
### When $V$ is estimated

Everything above assumes that $V$ is known. Usually it is not. Its parameters are estimated from the same data, and treating the estimate as if it were the true $V$ ignores a source of uncertainty. The result is too many false positives, and the problem is worse when the sample is small. How much it matters, and what to do about it, depends on the model.

**Mixed models.** In a mixed model, $V$ is built from several variance components: the variances and covariances of the random effects, and the residual variance. All of them are estimated. There is no single $\sigma^2$ multiplying a known matrix, so Case 2 does not apply, and $n - p$ is not the right dfe. For mixed models, the Satterthwaite approximation (or another correction) is needed.

The reason is that the standard error of a fixed effect depends mainly on the variance components for the random effects that vary with it. For example, the standard error of a within-person effect that has a random slope depends mostly on the between-person variance of that slope. That variance is estimated from $m$ participants, not from $n$ observations, so the dfe is close to $m - 1$. With 5 participants and 20 observations each, $n - p$ is 98, but the correct dfe is 4.

**The Satterthwaite dfe for a mixed model.** Mixed-model software applies the Satterthwaite equation to the estimated variance of each fixed effect or contrast (Giesbrecht & Burns, 1985; Fai & Cornelius, 1996). Collect the variance components in a vector $\theta$. The variance of a contrast $c$ of the fixed effects is a function of them:

$$
f(\theta) = c^T \left( X^T V(\theta)^{-1} X \right)^{-1} c
$$

We only have the estimate $f(\hat{\theta})$, and it has sampling variability because $\hat{\theta}$ does. Let $g$ be the gradient of $f$ with respect to $\theta$, evaluated at $\hat{\theta}$, and let $A$ be the covariance matrix of $\hat{\theta}$, which comes from the curvature of the REML likelihood. Then the sampling variance of $f(\hat{\theta})$ is approximately $g^T A g$, and the dfe is, as before, two times the squared mean divided by the variance:

$$
dfe = \frac{2 f(\hat{\theta})^2}{g^T A g}
$$

Three things to note:

- Each fixed effect or contrast has its own dfe, and the dfe is usually not a whole number.
- The method changes only the dfe. The estimates and their standard errors are the same as without it.
- This is the method implemented by the `lmerTest` package in R (Kuznetsova et al., 2017), for models fit with `lmer` in the `lme4` package (Bates et al., 2015), and by the `'DFMethod', 'satterthwaite'` option in Matlab's `fitlme`. They are the same approximation, so the two programs should agree when they fit the same model with the same estimation method. As a check, coding the equation above by hand reproduced the dfe from `fitlme` to four decimal places (9.2937 for the intercept and 5.1541 for the slope, in a simulated dataset with 10 participants, where the residual dfe is 179).

```matlab
% Matlab code
lme = fitlme(tbl, 'y ~ x + (1 + x | id)', 'FitMethod', 'REML');
anova(lme, 'DFMethod', 'satterthwaite')                          % F-tests
[beta, names, stats] = fixedEffects(lme, 'DFMethod', 'satterthwaite');   % t-tests, with stats.DF
```

```r
# R code
library(lmerTest)     # loads lme4, and adds Satterthwaite dfe and P-values to summary() and anova()
fit <- lmer(y ~ x + (1 + x | id), data = d, REML = TRUE)
summary(fit)
```

Two defaults in Matlab need to be changed. Its default dfe is the residual dfe, $n - p$, and its default estimation method is maximum likelihood (ML).

**Use REML, not ML, when there are few participants.** The Satterthwaite dfe does not fix a second problem. ML estimates of the variance components are biased downward, because they do not account for the degrees of freedom used up by the fixed effects. With $m$ participants, the standard errors of the fixed effects are too small by a factor of about $\sqrt{(m-1)/m}$. Restricted maximum likelihood (REML) corrects this. `lmer` uses REML by default, but `fitlme` uses ML, so add `'FitMethod', 'REML'`. In simulations with 5 participants and 20 observations each, the false positive rate for a within-person slope at a nominal 0.05 was:

| Estimation | dfe | False positive rate |
|---|---|---|
| ML (the `fitlme` default) | Satterthwaite | 0.094 |
| REML | Satterthwaite | 0.052 |
| REML | Residual, $n - p$ (the `fitlme` default) | 0.123 |

*Note.* 1,000 simulated datasets per row, with random intercepts and slopes and no true fixed effects. The inflation shrinks as participants are added: with 20 participants the three rates were 0.050, 0.037, and 0.059. See [Mixed effects simulations: what they show](mixedfx5_sim_results.md). For `lmer`, Luke (2017) found that false positive rates were closest to 0.05 with REML and Satterthwaite or Kenward-Roger dfe.

**Kenward-Roger.** The Kenward-Roger method (Kenward & Roger, 1997) goes one step further. An estimated $V$ makes the fixed effects themselves more variable than $(X^T\hat{V}^{-1}X)^{-1}$ implies (Kackar & Harville, 1984). Kenward-Roger inflates the standard errors to account for this, and then calculates a Satterthwaite-type dfe. It is available in the `pbkrtest` package for R.

**A single correlation parameter in a time series.** If $V$ has one or a few parameters, such as the autocorrelation in a time series, a common practice is to estimate them, whiten the data with the estimate, and use $n - p$ as in Case 2. This inflates the false positive rate. The inflation is larger when $n$ is small, and much larger for predictors that change slowly. In simulations with a true autocorrelation of 0.5, estimated from the OLS residuals, the false positive rates at a nominal 0.05 were:

| $n$ | Linear trend | Blocks | Random predictor |
|---|---|---|---|
| 10 | 0.23 | 0.10 | 0.07 |
| 20 | 0.16 | 0.12 | 0.06 |
| 40 | 0.12 | 0.10 | 0.05 |
| 80 | 0.08 | 0.08 | 0.05 |
| 160 | 0.07 | 0.07 | 0.05 |

*Note.* False positive rates at a nominal 0.05 for a test of one predictor, in simulated time series with AR(1) errors (autocorrelation 0.5) and no true effect. The autocorrelation was estimated from the residuals of an ordinary least squares fit, the data and design were whitened with that estimate, and the test used $n - p$ dfe, as if $V$ were known. The predictor was a linear trend, a block design, or independent random values. When the true autocorrelation was used in place of the estimate, the rate was 0.05 in every cell.

**Most of the inflation comes from bias, not from the dfe.** In a short series, the autocorrelation estimated from residuals is too small (0.26 on average, instead of 0.5, with $n = 20$ and a linear trend), so the data are not whitened enough. A smaller dfe alone does not fix this. Remedies are to use a less biased estimate of the correlation (for example from REML), to estimate it from much more data than a single series (in fMRI, it is often pooled over many voxels), or to use resampling methods to obtain P-values.

### References

Bates, D., Mächler, M., Bolker, B., & Walker, S. (2015). Fitting linear mixed-effects models using lme4. *Journal of Statistical Software, 67*(1), 1-48. https://doi.org/10.18637/jss.v067.i01

Fai, A. H.-T., & Cornelius, P. L. (1996). Approximate F-tests of multiple degree of freedom hypotheses in generalized least squares analyses of unbalanced split-plot experiments. *Journal of Statistical Computation and Simulation, 54*(4), 363-378. https://doi.org/10.1080/00949659608811740

Giesbrecht, F. G., & Burns, J. C. (1985). Two-stage analysis based on a mixed model: Large-sample asymptotic theory and small-sample simulation results. *Biometrics, 41*(2), 477-486. https://doi.org/10.2307/2530872

Kackar, R. N., & Harville, D. A. (1984). Approximations for standard errors of estimators of fixed and random effects in mixed linear models. *Journal of the American Statistical Association, 79*(388), 853-862. https://doi.org/10.1080/01621459.1984.10477102

Kenward, M. G., & Roger, J. H. (1997). Small sample inference for fixed effects from restricted maximum likelihood. *Biometrics, 53*(3), 983-997. https://doi.org/10.2307/2533558

Kuznetsova, A., Brockhoff, P. B., & Christensen, R. H. B. (2017). lmerTest package: Tests in linear mixed effects models. *Journal of Statistical Software, 82*(13), 1-26. https://doi.org/10.18637/jss.v082.i13

Luke, S. G. (2017). Evaluating significance in linear mixed-effects models in R. *Behavior Research Methods, 49*(4), 1494-1502. https://doi.org/10.3758/s13428-016-0809-y

Satterthwaite, F. E. (1946). An approximate distribution of estimates of variance components. *Biometrics Bulletin, 2*(6), 110-114. https://doi.org/10.2307/3002019

Welch, B. L. (1947). The generalization of 'Student's' problem when several different population variances are involved. *Biometrika, 34*(1-2), 28-35. doi:10.1093/biomet/34.1-2.28

Worsley, K. J., & Friston, K. J. (1995). Analysis of fMRI time-series revisited—again. *NeuroImage, 2*(3), 173-181. https://doi.org/10.1006/nimg.1995.1023

## Shrinkage in mixed models

Most mixed models do not explicitly identify effects for individual levels of random effects (e.g., slopes for individual participants) in the course of model estimation. All that is required for statistical inference is to estimate their variances and the associated reduction in degrees of freedom for the fixed effects.

It is possible to obtain individual slope values. These are often called the Best Linear Unbiased Predictors (BLUPs), or in lmer, Conditional Modes (CM, modal random effect levels conditional on fixed population effects).  

The BLUPs/CMs shrink the individual estimates towards the population means in proportion to the variance (inverse precision) of each level of the individual level estimates. For example, they would shrink individual participant slope estimates by the variance for each individual participant when modeling participant as a random effect). In the rest of the discussion below, we use participant to illustrate levels of a random effect, but the same principles apply to all types of random effects (e.g., items, cells, etc).

More precisely, the variance of an individual level (e.g., person's) estimate (e.g., slope) is the sum of the between-person variance for a given effect $i$, $\sigma^2_{b, i}$ and within-person variance $\sigma^2_{w, i}$. Note these are not residual variances, but variances of regression slopes $i={1...I}$.

$\sigma^2_{b, i}$ depends on the true inter-person variation in effects.  People will differ no matter how much data is collected per person.

$\sigma^2_{w, i}$ depends on:
1.  The within-person design matrix $Z$. Some effects are estimated more precisely than others.
2.  The amount of data collected for that individual person (factored into $Z^TZ$)
3.  Other sources of error that affect some participants more than others (heteroscedasticity).
4.  The residual variance $\sigma^2$ and other correlated errors built into the within-person covariance matrix $V$.

In practice, some packages like lmer (in R) ignore (3) above and assume equal error variances across all participants.

The amount of shrinkage is the share of that total variance that is within-person, $\sigma^2_{w, i} / (\sigma^2_{b, i} + \sigma^2_{w, i})$. The individual-level BLUP or CM is a weighted average of the individual-level and population-level estimates, $W\hat{\beta}_{individual} + (I - W)\hat{\beta}_{population}$, with the weight on the individual-level estimates equal to:

$$
W = \hat{U}_g \left( \hat{U}_g + \sigma^2 (Z^TV^{-1}Z)^{-1} \right)^{-1}
$$

Here $\hat{U}_g$ is the between-person covariance matrix of the effects and $\sigma^2 (Z^TV^{-1}Z)^{-1}$ is the within-person covariance of one person's estimates. For a single effect (or uncorrelated effects), this reduces to the weight $w = \sigma^2_{b} / (\sigma^2_{b} + \sigma^2_{w})$ for each effect. As $\sigma^2 \to 0$, the individual estimate becomes very precise, and $w \to  1$.  As $U_g \to 0$, $w \to 0$, and all BLUPs are the population-level estimates. With equal within-person and population-level (random effects) variance, $w = 1/2$.

Note: This section needs further checking for accuracy and completeness.

## Don't ignore random effects
An important rule of thumb is that if we want to generalize to new, unobserved levels of a variable (e.g., participant), we must (1) estimate the variance across levels of the variable appropriately,  (2) include that variance in the error term inferential test statistics (i.e., t- and F-tests), and (3) adjust the degrees of freedom appropriately.  

If you ignore a random effect (e.g. of participant), then you will not do any of the three things above.  If you model participant as a fixed effect (i.e., create a set of regressors that capture all differences across participants), you will still not be doing any of those critical things.

If you do not model an effect as random, you will not be able to generalize to unobserved levels. For example, imagine you conduct a study of differences in brain activity for negative vs. positive words. You collect fMRI activity while participants read 10 positive words and 10 negative words (a within-person factor).  If you do not model word identity as a random effect, you will not be able to generalize to new words!  That is, your conclusions might hold for the specific words you chose, but not different words.  

Is this a problem?  Generally, yes. You're likely going to make conclusions about "positive words" as a class, but your statistical inferences can't support that generalization. Thus, the idea of "keeping it maximal" and modeling random effects that exist in your study structure is usually a good idea.

**!Important!** In all the cases with random effects above, if we ignore the random error structure, we will (a) not estimate the error variance correctly, and (b) not adjust the degrees of freedom correctly. This invalidates statistical inferences made on fixed effects.

Testing the significance of random effects requires obtaining P-values for whether the random effects variance is different from 0. This amounts to testing whether there are individual differences across levels of random factors like Subject, Mouse, or Cell above. This is sometimes done with F-tests, but their performance is poor. Likelihood ratio tests excluding the random effects is a more well-accepted approach.

Just because you do not detect a "significant" random effect, it does not mean you can exclude it from the model.  Such tests are not very accurate and are subject to low power in many cases. As with all classical significance tests, the lack of a significant effect does **not** demonstrate that no effect exists -- just that you cannot detect it with enough confidence. Therefore, do not test the significance of your random effects and omit them from the model if they are non-significant. You will mis-estimate the error variance and dfe, and make invalid inferences.


## Know when not to model an effect as random

A very common situation in psychology and neuroscience is to measure only a few levels of a variable. You might measure "hard" and "easy" math problems, or 3 levels of pain, or 8 body sites. Do you want to generalize to other levels? You might, but you can't. For example:
- You can't say that a training intervention affects performance on math problems that are harder or easier than those you tested.
- You can't say that a drug treatment affects pain responses to stimulus intensities or a body site you didn't test.

In some cases, it doesn't really make sense to think of these variables as drawn at random from a population.  There's not an infinite population of pain intensity levels or difficulty levels -- there's a continuum. And unlike participants, which we assume we can sample at random, intensity levels are not interchangeable for one another. The generalizability issue comes down to the question of whether the effects hold beyond the range of conditions under which you tested them. Thus, a solution is to sample a reasonable range and be careful not to extend inferences to levels far outside of that range.  In this situation, you'd model intensity and difficulty levels as fixed effects, or (if more levels are included) treat them as continuous fixed effects.

Likewise, there is not an infinite population of body sites, and body sites are not interchangeable. It's most appropriate to model body site as a fixed effect, and sample a range of disparate body sites. If an effect holds for some locations tested on arms, legs, head, and torso, it likely holds for other nearby ones as well. Of course, this can go wrong, and we should always consider that we don't know the boundary conditions on generalization of effects.


[Judd et al. 2012](papers/Judd_Westfall_Kenny_2012_JPSP.pdf) showed that when you have crossed random effects of item and subject, the power is limited by the smaller of the two. If you have 1 million participants but only a small number of items, you will never be able to generalize to new items with high power!  In this case you must either choose a different way to generalize, or re-design your study to include more items! By a "different way to generalize", we mean:
- Replicate the study using a different set of items
- Make and validate predictions for new (untrained) items

![juddcrossedrfxpower](images/juddcrossedrfxpower.png)

More generally, I'm not sure it's a great idea to ask your P-values to do all the generalization work for you. There will always be boundary conditions that it is difficult to test, and certainly difficult to sample broadly enough to include them as random effects in a mixed effects model. Experimenter, set and setting (testing location), time of year, population, paradigm design features, etc., etc. are all potential boundary conditions that could lead to a failure to generalize.  We need to see which effects are robust across variations in these.

Replication across different variants can be more convincing than a low P-value in a table.
