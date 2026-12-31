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

Checking the scripts turned up four points that affect how their output should be read.

**1. `fitlme` uses maximum likelihood (ML) by default, not REML.** The scripts call `fitlme(sim_data, 'Y ~ x01 + (1 + x01|sid)')` with no fitting option. ML estimates of variance components are biased downward, because they do not account for the degrees of freedom used by the fixed effects. With $m$ participants, the standard errors of the fixed effects are too small by a factor of about $\sqrt{(m-1)/m}$. This inflates the false positive rate when $m$ is small, and makes `fitlme` look more powerful than it is. To use restricted maximum likelihood, add `'FitMethod', 'REML'`.

**2. The default degrees of freedom in `fitlme` are the residual degrees of freedom, $n - p$.** The scripts ask for the Satterthwaite approximation with `anova(lme, 'DFMethod', 'Satterthwaite')`, which is the right choice. The table below shows what happens without it.

**3. In the `glmfit_multilevel` version, the rows labeled RandInt and RandSlope are not estimates of the random-effect variances.** They are `stats.var`, the variance across participants of the first-level estimates. That is the sum of the true between-person variance and the within-person sampling variance of each estimate. The script compares it with the between-person variance alone, so it shows a positive "bias" (about 1.5 with the settings in the scripts), which is expected. The ErrVar row is empty (NaN) for this model.

**4. In the two `mixedfx_sims_2` scripts, the residual variance deviation has the opposite sign from the others.** It is calculated as truth minus estimate, where the others are estimate minus truth. A negative bias t-statistic in that row means an overestimate.

Also note that power is counted as the proportion of results that are significant *and* have the correct sign.

## False positive rates with few participants

The table shows false positive rates for the settings used in `mixedfx_sims_3_power_fpr` ($n_i = 20$, $\sigma^2 = 25$, random-effect variances of 3 and 9), with all true fixed effects set to zero. Each cell shows the rate for the intercept and for the slope, from 1,000 simulated datasets. The nominal rate is 0.05, and rates between about 0.036 and 0.064 are consistent with it.

| Participants ($m$) | ML, Satterthwaite (as in the scripts) | REML, Satterthwaite | REML, residual df | Two-stage summary statistics |
|---|---|---|---|---|
| 5 | 0.078, 0.094 | 0.047, 0.052 | 0.092, 0.123 | 0.046, 0.055 |
| 10 | 0.066, 0.066 | 0.056, 0.049 | 0.081, 0.075 | 0.058, 0.049 |
| 20 | 0.067, 0.050 | 0.056, 0.037 | 0.075, 0.059 | 0.057, 0.037 |

- With REML and Satterthwaite degrees of freedom, the false positive rate is correct, and the degrees of freedom are $m - 1$ (medians of 4.0, 9.0, and 19.0).
- With ML, the standard errors were 0.898, 0.946, and 0.972 times those of the two-stage approach, which matches $\sqrt{(m-1)/m}$ = 0.894, 0.949, and 0.975. The slope variance, whose true value is 9, was estimated as 7.1, 8.0, and 8.5 on average with ML, and 9.2, 9.0, and 9.0 with REML.
- With residual degrees of freedom ($n - p$, which is 98 when $m = 5$), the false positive rate is two to two and a half times too high with 5 participants. The data contain only 5 independent estimates of each person's slope, and the test must reflect that. See [Degrees of freedom in mixed models](mixedfx1_intro.md#degrees-of-freedom-in-mixed-models).

This has a consequence for comparing models. In these simulations, `fitlme` as called in the scripts had higher "power" than the two-stage approach with 5 participants (0.56 against 0.43 for the slope). But the estimates from the two methods were almost identical, with the same variance across datasets. The difference in power came from the inflated false positive rate, not from better estimates. Comparing power between methods only makes sense when their false positive rates are equal (see [ROC curves](roc_error_rates.md)).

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

## Summary

- Use REML, not ML, when the number of participants is small, and use Satterthwaite (or Kenward-Roger) degrees of freedom. In Matlab: `fitlme(..., 'FitMethod', 'REML')` and `anova(lme, 'DFMethod', 'Satterthwaite')`.
- Check that the false positive rate is at its nominal level before comparing power across methods.
- With balanced data, the two-stage summary statistics approach gives the same fixed-effect estimates and tests as a correctly fit mixed model.
- Its cost appears when participants differ in how precisely their effects are estimated *and* the between-person variance is not large relative to the within-person sampling variance. In that case, a mixed model or a precision-weighted second level has more power.

## References

Holmes, A. P., & Friston, K. J. (1998). Generalisability, random effects and population inference. *NeuroImage, 7*(4), S754. https://doi.org/10.1016/S1053-8119(18)31587-8

Mumford, J. A., & Nichols, T. (2009). Simple group fMRI modeling and inference. *NeuroImage, 47*(4), 1469-1475. https://doi.org/10.1016/j.neuroimage.2009.05.034
