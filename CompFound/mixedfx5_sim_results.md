# Mixed effects simulations: what they show

The [previous page](mixedfx4_fpr_power_sims.md) builds a set of simulation scripts step by step and leaves the results as activities. This page lists the scripts, describes what each one does, and summarizes what the simulations show. If you plan to do the activities yourself, do them before reading the results below.

## The scripts

All of the scripts simulate the same simple model. Each of $m$ participants has $n_i$ observations of an outcome $y$ and one predictor $x$. Each participant has their own intercept and slope, drawn from a normal distribution around the population (fixed) intercept and slope with covariance $U_g$. Within-person errors are independent and normal with variance $\sigma^2$.

| Script | What it does | Links |
|---|---|---|
| `sim_generate_mixedfx_data1` | Function. Generates one simulated dataset, both as cell arrays (one cell per participant, for CANlab functions) and as a long-format table (for `fitlme`). | <a href="/matlab_html/sim_generate_mixedfx_data1.html" target="_blank">view</a> · [download](matlab_live/sim_generate_mixedfx_data1.mlx) |
| `mixedfx_sims_2_fitlme` | Generates 500 datasets, fits each with Matlab's `fitlme`, and reports the bias and variance of the fixed effects, the random-effect variances, and the residual variance. | <a href="/matlab_html/mixedfx_sims_2_fitlme.html" target="_blank">view</a> · [download](matlab_live/mixedfx_sims_2_fitlme.mlx) |
| `mixedfx_sims_2_igls` | The same, using CANlab's `igls` (iterative generalized least squares). | <a href="/matlab_html/mixedfx_sims_2_igls.html" target="_blank">view</a> · [download](matlab_live/mixedfx_sims_2_igls.mlx) |
| `sim_mixedfx_fpr_power_bias_matlablme` | Function. Runs a whole simulation with `fitlme` for one set of parameters, and returns the proportion of significant results (power, or false positive rate if the true effects are zero), mean error degrees of freedom, bias, and variance. | <a href="/matlab_html/sim_mixedfx_fpr_power_bias_matlablme.html" target="_blank">view</a> · [download](matlab_live/sim_mixedfx_fpr_power_bias_matlablme.mlx) |
| `sim_mixedfx_fpr_power_bias` | A copy of the function above under a shorter name. `mixedfx_sims_3_power_fpr` calls it for the null-hypothesis runs. | <a href="/matlab_html/sim_mixedfx_fpr_power_bias.html" target="_blank">view</a> · [download](matlab_live/sim_mixedfx_fpr_power_bias.mlx) |
| `sim_mixedfx_fpr_power_bias_glmfitmulti` | The same function, using CANlab's `glmfit_multilevel` (the two-stage summary statistics approach, with optional precision weighting). | <a href="/matlab_html/sim_mixedfx_fpr_power_bias_glmfitmulti.html" target="_blank">view</a> · [download](matlab_live/sim_mixedfx_fpr_power_bias_glmfitmulti.mlx) |
| `mixedfx_sims_3_power_fpr` | Script. Calls the functions above across a range of sample sizes and plots power, false positive rate, bias, variance, and degrees of freedom. | [shown on the previous page](mixedfx4_fpr_power_sims.md) · [download](matlab_live/mixedfx_sims_3_power_fpr.mlx) |

The CANlab functions are in [CANlab Core Tools](https://github.com/canlab/CanlabCore).

## Things to know before interpreting the output

Four points affect how the output of the scripts should be read.

**1. The scripts fit `fitlme` with REML, which is not its default.** They call `fitlme(sim_data, 'Y ~ x01 + (1 + x01|sid)', 'FitMethod', 'REML')`. Without that option, `fitlme` uses maximum likelihood (ML). ML estimates of variance components are biased downward, because they do not account for the degrees of freedom used by the fixed effects. With $m$ participants, the standard errors of the fixed effects are too small by a factor of about $\sqrt{(m-1)/m}$. This inflates the false positive rate when $m$ is small, and makes `fitlme` look more powerful than it is. Earlier versions of these scripts used the ML default, and the table below shows the difference.

**2. The default degrees of freedom in `fitlme` are the residual degrees of freedom, $n - p$.** The scripts ask for the Satterthwaite approximation with `anova(lme, 'DFMethod', 'Satterthwaite')`, which is the right choice. The table below shows what happens without it.

**3. In the `glmfit_multilevel` version, the rows labeled VarOfEstInt and VarOfEstSlope are not estimates of the random-effect variances.** They are `stats.var`, the variance across participants of the first-level estimates. That is the sum of the true between-person variance and the within-person sampling variance of each estimate. The script compares it with the between-person variance alone, so it shows a positive "bias" (about 1.5 with the settings in the scripts), which is expected. With the `'weighted'` option, `stats.var` is in weight-scaled units and cannot be compared with the true variances at all. The ErrVar row is empty (NaN) for this model.

**4. Bias is always estimate minus truth.** A positive bias t-statistic means an overestimate. Power is counted as the proportion of results that are significant *and* have the correct sign.

## False positive rates with few participants

The table shows false positive rates for the settings used in `mixedfx_sims_3_power_fpr` ($n_i = 20$, $\sigma^2 = 25$, random-effect variances of 3 and 9), with all true fixed effects set to zero. Each cell shows the rate for the intercept and for the slope, from 1,000 simulated datasets. The nominal rate is 0.05, and rates between about 0.036 and 0.064 are consistent with it.

| Participants ($m$) | ML, Satterthwaite (the `fitlme` default method) | REML, Satterthwaite | REML, residual df | Two-stage summary statistics |
|---|---|---|---|---|
| 5 | 0.078, 0.094 | 0.047, 0.052 | 0.092, 0.123 | 0.046, 0.055 |
| 10 | 0.066, 0.066 | 0.056, 0.049 | 0.081, 0.075 | 0.058, 0.049 |
| 20 | 0.067, 0.050 | 0.056, 0.037 | 0.075, 0.059 | 0.057, 0.037 |

- With REML and Satterthwaite degrees of freedom, the false positive rate is correct, and the degrees of freedom are $m - 1$ (medians of 4.0, 9.0, and 19.0).
- With ML, the standard errors were 0.898, 0.946, and 0.972 times those of the two-stage approach, which matches $\sqrt{(m-1)/m}$ = 0.894, 0.949, and 0.975. The slope variance, whose true value is 9, was estimated as 7.1, 8.0, and 8.5 on average with ML, and 9.2, 9.0, and 9.0 with REML.
- With residual degrees of freedom ($n - p$, which is 98 when $m = 5$), the false positive rate is two to two and a half times too high with 5 participants. The data contain only 5 independent estimates of each person's slope, and the test must reflect that. See [Degrees of freedom in mixed models](mixedfx1_intro.md#degrees-of-freedom-in-mixed-models).

This has a consequence for comparing models. In these simulations, `fitlme` with its default ML estimation had higher "power" than the two-stage approach with 5 participants (0.56 against 0.43 for the slope). But the estimates from the two methods were almost identical, with the same variance across datasets. The difference in power came from the inflated false positive rate, not from better estimates. Comparing power between methods only makes sense when their false positive rates are equal (see [ROC curves](roc_error_rates.md)).

## Is the two-stage summary statistics approach less powerful?

In the two-stage approach, a regression is fit to each participant's data, and the resulting slopes (or intercepts) are tested across participants with a one-sample t-test. With the settings in the scripts, this loses nothing. In other conditions it loses a lot.

The reason is as follows. The slope estimated for participant $i$ has variance $\tau^2 + v_i$, where $\tau^2$ is the true between-person variance in slopes, and $v_i$ is the within-person sampling variance of that participant's estimate. The best estimate of the population slope weights each participant by $1 / (\tau^2 + v_i)$. A simple average gives everyone equal weight. Equal weights are optimal, or nearly so, in two situations:

- when every participant has the same amount of data and the same error variance, so that all of the $v_i$ are equal (Holmes & Friston, 1998; Mumford & Nichols, 2009); or
- when the between-person variance is much larger than the within-person sampling variance ($\tau^2 \gg v_i$), so that the weights are nearly equal whatever the $v_i$ are.

The scripts satisfy both: the design is balanced, and the between-person slope variance (9) is about six times the within-person sampling variance (about 1.5).

The table below shows what happens when these conditions are relaxed. It reports results for the slope with 20 participants, from 4,000 simulated datasets per row. "Unequal n" means that the number of observations per participant varies from 5 to 60. "Unequal error variance" means that $\sigma^2$ varies across participants, with a median of 25 and about a seven-fold range between the 16th and 84th percentiles. "Small between-person variance" uses random-effect variances of 0.3 and 0.9, ten times smaller than in the scripts. Equal weights is the unweighted two-stage approach, and precision-weighted is `glmfit_multilevel` with the `'weighted'` option.

| Condition | SD of the estimate: equal weights | SD of the estimate: precision-weighted | False positive rate: equal weights | False positive rate: precision-weighted |
|---|---|---|---|---|
| Balanced (as in the scripts) | 0.714 | 0.713 | 0.050 | 0.050 |
| Unequal n | 0.718 | 0.709 | 0.050 | 0.045 |
| Unequal error variance | 0.768 | 0.752 | 0.052 | 0.051 |
| Unequal n and error variance | 0.771 | 0.736 | 0.051 | 0.048 |
| Balanced, small between-person variance | 0.348 | 0.348 | 0.051 | 0.049 |
| Unequal n and error variance, small between-person variance | 0.427 | 0.317 | 0.042 | 0.032 |

- In the first five rows, the two approaches differ by 5% or less in the standard deviation of the estimate. The simple two-stage approach is valid in every row: its false positive rate stays at the nominal level.
- In the last row, where participants differ widely in precision and the between-person variance is small, the equal-weights estimate has a standard deviation 35% larger than the precision-weighted one. In terms of variance, that is equivalent to throwing away about 45% of the participants. Power was 0.54 for equal weights and 0.61 for precision weighting.
- The precision-weighted test in `glmfit_multilevel` is conservative in the last row (a false positive rate of 0.032, with standard errors about 12% too large). Across all of the conditions tested, with 5 to 40 participants, its false positive rates for the intercept and slope ranged from 0.024 to 0.058, so it did not produce excess false positives.

With unequal n and small between-person variance, but equal error variance, a mixed model fit with `fitlme` did about as well as precision weighting, and both did better than equal weights (standard deviations of 0.308, 0.314, and 0.352, from 1,500 datasets). When the error variance differed across participants, `fitlme` did somewhat worse than precision weighting (0.370 against 0.328, from 600 datasets). `fitlme` assumes one residual variance for everyone, whereas the two-stage approach estimates a separate one for each participant.

## When does the difference in power reach 10 points?

The table above samples a few conditions. This section maps the whole surface. Two quantities control how much power the simple two-stage approach gives up:

- **How much participants differ in precision.** This is measured here by the ratio of the largest to the smallest within-person sampling variance $v_i$ across participants.
- **The between-person variance relative to the within-person sampling variance,** $\tau^2 / \bar{v}$, where $\bar{v}$ is the mean of the $v_i$.

### What the theory says

With equal weights, the variance of the estimated population slope is $(\tau^2 + \bar{v})/m$. With the best possible weights, it is $1 / \sum_i (\tau^2 + v_i)^{-1}$. The ratio of the two is

$$
\frac{\text{variance with equal weights}}{\text{variance with optimal weights}} = \frac{\text{arithmetic mean of } (\tau^2 + v_i)}{\text{harmonic mean of } (\tau^2 + v_i)}
$$

The two means are equal when all of the $v_i$ are equal, and nearly equal when $\tau^2$ is large compared with the $v_i$. For a t-test with 19 error degrees of freedom, raising power from 80% to 90% takes a variance ratio of 1.34 (a standard error 16% larger for the two-stage approach). Raising it from 50% to 60% takes a ratio of 1.28. So a rough rule is: **the two approaches differ by 10 points of power or more when the arithmetic mean of the total variances is at least 1.3 times their harmonic mean.** You can check this in your own data from the first-level estimates and their standard errors:

```matlab
% Matlab code
% b: one slope estimate per participant.  se: the standard error of each one.
v = se .^ 2;                                 % within-person sampling variances
tau2 = max(0, var(b) - mean(v));             % between-person variance (method of moments)
variance_ratio = mean(tau2 + v) / harmmean(tau2 + v)
```

This is an upper bound on what any method can gain, because it assumes that the variances are known.

### Simulation

The simulation has 20 participants, a two-condition within-person predictor, and random intercepts and slopes. The effect size is held constant: the population slope divided by the standard deviation of the per-person slope estimates is 0.66 in every cell, which gives the two-stage test 80% power. Each cell has 2,000 simulated datasets with a true effect and 2,000 without one. Precision was made unequal in two different ways:

- **Unequal numbers of observations.** Every participant has the same residual variance, but a different number of observations (for example, 8 to 68 for a ratio of 8, and 6 to 186 for a ratio of 32).
- **Unequal residual variances.** Every participant has 20 observations, but a different residual variance (noisier data for some people than for others).

Three results are shown for each: the theoretical upper bound, a mixed model (`fitlme` with REML and Satterthwaite degrees of freedom), and the two-stage approach with precision weights (`glmfit_multilevel` with the `'weighted'` option).

![Power surface](images/mixedfx_power_surface.png)

*Note.* Each cell shows power minus the power of the two-stage summary statistics approach, in percentage points, rounded. Blue means more power than two-stage, and red means less. Outlined cells differ by 10 points or more after rounding. Rows are the ratio of the largest to the smallest sampling variance, and columns are the between-person variance divided by the mean within-person sampling variance. The differences have a standard error of about 1 point or less. Simulation code: [sim_power_surface_mixedfx_vs_twostage.m](matlab_code/sim_power_surface_mixedfx_vs_twostage.m).

**When participants differ in the number of observations, the mixed model comes close to the upper bound.** It gained 10 points or more when:

| Largest / smallest sampling variance | Between-person variance / mean within-person sampling variance |
|---|---|
| 8 | 0 |
| 16 | 1/4 or less |
| 32 | 1/2 or less |

With a four-fold difference in precision or less, the gain was never more than 4 points. When the between-person variance was at least as large as the mean within-person sampling variance (a ratio of 1 or more), the gain was never more than 6 points, even with a 32-fold difference in precision. For comparison, the ratio in the course scripts is about 6.

**When participants differ in residual variance, a standard mixed model gains nothing.** Its power was 0 to 3 points *lower* than the two-stage approach in every cell. `fitlme` assumes that all participants share one residual variance. When everyone has the same number of observations, it therefore gives everyone the same weight, exactly as the two-stage approach does. The information that some participants are noisier than others is not used. The precision-weighted two-stage approach estimates a separate residual variance for each participant, so it does use it. It gained 10 points or more with a 16-fold difference in precision and a variance ratio of 1/8 or less, and with a 32-fold difference and a variance ratio of 1/4 or less. A mixed model can do the same only if it estimates a separate residual variance for each participant. `fitlme` does not do this (it accepts known observation weights through its `'Weights'` option, but does not estimate them). In R, `nlme::lme` does, with `weights = varIdent(form = ~ 1 | id)`.

**False positive rates.** The two-stage approach had false positive rates between 0.04 and 0.06 in every cell. The mixed model ranged from 0.028 to 0.062. It was conservative (0.03 to 0.04) when the true between-person variance was zero, which is why it has up to 2 points less power than two-stage when precision is equal and the between-person variance is small. The precision-weighted approach ranged from 0.018 to 0.062, and was conservative when precision was very unequal and the between-person variance was small. Using $m - 1$ error degrees of freedom with the same weights brought it closer to the nominal rate (0.037 to 0.065) and to the upper bound. With unequal residual variances, that version gained 10 points or more at a ratio of 16 with a variance ratio of 1/4 or less, and at 32 with 1/2 or less.

**Other settings.** These thresholds depend only weakly on the sample size and on the power of the reference test. Calculated from the upper bound:

| Between-person variance / mean within-person sampling variance | 0 | 1/8 | 1/4 | 1/2 | 1 |
|---|---|---|---|---|---|
| 20 participants, two-stage power 80% | 6 | 8 | 11 | 24 | more than 200 |
| 20 participants, two-stage power 50% | 5 | 7 | 9 | 17 | 90 |
| 40 participants, two-stage power 80% | 6 | 9 | 12 | 26 | more than 200 |

*Note.* Entries are the smallest ratio of largest to smallest sampling variance at which optimal weighting gains 10 points of power, with sampling variances spread evenly on a log scale across participants. With a variance ratio of 2 or more, a 10-point gain is not reached at any spread.

The shape of the spread matters too. A few very noisy participants cost more than an even spread with the same range. If 4 of 20 participants have 10 times the sampling variance of the rest, the ratio of arithmetic to harmonic mean is 2.3 with no between-person variance, 1.7 when the between-person variance is 1/4 of the mean sampling variance, and 1.3 when the two are equal. The first two are well above the threshold of about 1.3, and the third is at it.

## Summary

- Use REML, not ML, when the number of participants is small, and use Satterthwaite (or Kenward-Roger) degrees of freedom. In Matlab: `fitlme(..., 'FitMethod', 'REML')` and `anova(lme, 'DFMethod', 'Satterthwaite')`.
- Check that the false positive rate is at its nominal level before comparing power across methods.
- With balanced data, the two-stage summary statistics approach gives the same fixed-effect estimates and tests as a correctly fit mixed model.
- Its cost appears when participants differ in how precisely their effects are estimated *and* the between-person variance is not large relative to the within-person sampling variance. As a guide, with sampling variances spread evenly across participants, expect a difference of 10 points of power or more when they differ by 8-fold and there is almost no between-person variance, by 16-fold and the between-person variance is up to a quarter of the mean within-person sampling variance, or by 32-fold and it is up to half. When the between-person variance is as large as the mean within-person sampling variance, the difference stays below about 6 points.
- Which method recovers that power depends on why precision differs. If participants differ in the number of observations, a mixed model recovers it. If they differ in how noisy their data are, a standard mixed model does not, and precision weighting (or a mixed model with a separate residual variance for each participant) is needed.

## References

Holmes, A. P., & Friston, K. J. (1998). Generalisability, random effects and population inference. *NeuroImage, 7*(4), S754. https://doi.org/10.1016/S1053-8119(18)31587-8

Mumford, J. A., & Nichols, T. (2009). Simple group fMRI modeling and inference. *NeuroImage, 47*(4), 1469-1475. https://doi.org/10.1016/j.neuroimage.2009.05.034
