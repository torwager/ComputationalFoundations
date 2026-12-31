# Error rates, ROC curves, and predictive value

Any yes-or-no decision made from data can be right or wrong in two ways. This is true of a hypothesis test ("is there an effect?"), a diagnostic test ("does this person have the condition?"), and a classifier ("which category is this?"). This page defines the quantities used to describe how good such decisions are, and shows how they relate to one another.

## Four outcomes

Suppose that the truth is either "effect present" or "effect absent", and that we decide "positive" or "negative". There are four possible outcomes:

| | Decide positive | Decide negative |
|---|---|---|
| **Effect present** | True positive (hit) | False negative (miss, Type II error) |
| **Effect absent** | False positive (false alarm, Type I error) | True negative (correct rejection) |

Counting how many cases fall in each cell gives a 2 x 2 table, often called a **confusion matrix**. We write the counts as $TP$, $FN$, $FP$, and $TN$.

## Rates that condition on the truth

The first family of measures asks: *given the true state, how often is the decision correct?* These read across the rows of the table.

- **Sensitivity** is the proportion of true effects that are detected: $TP / (TP + FN)$. It is also called the true positive rate (TPR), the hit rate, or recall. In hypothesis testing it is the **power** of the test, $1 - \beta$.
- The **miss rate** is $FN / (TP + FN)$. This is the Type II error rate, $\beta$.
- **Specificity** is the proportion of null cases that are correctly called negative: $TN / (TN + FP)$.
- The **false positive rate** (FPR) is $FP / (TN + FP)$, or 1 - specificity. This is the Type I error rate, $\alpha$.

These rates are properties of the test and the threshold. They do not depend on how common true effects are.

## The threshold trades one error for the other

Most decisions come from comparing a continuous quantity, such as a t-statistic or a classifier score, with a threshold. The figure on the left below shows the distribution of a test statistic when there is no effect (gray) and when there is a true effect (blue). Every value to the right of the threshold is called positive. The red area is the false positive rate. The blue area to the right of the threshold is the sensitivity.

Moving the threshold to the right reduces false positives, but it also reduces sensitivity. Moving it to the left does the opposite. No threshold removes both kinds of error, unless the two distributions do not overlap.

![Two distributions with a threshold, and ROC curves](images/roc_threshold_and_curves.png)

## ROC curves

The **Receiver Operating Characteristic (ROC) curve**, on the right above, plots sensitivity against the false positive rate for every possible threshold. A strict threshold is at the lower left (few positives of either kind), and a lenient one is at the upper right. The red dot marks the threshold shown in the left panel.

- A test that carries no information gives the diagonal line: it produces true and false positives at the same rate.
- The more the two distributions are separated, the more the curve bends toward the upper left corner.
- The **area under the curve (AUC)** summarizes the curve in one number. It is 0.5 for an uninformative test and 1 for a perfect one. It equals the probability that a randomly chosen case with a true effect has a higher score than a randomly chosen case without one.

The separation between the two distributions, in standard deviation units, is called $d'$ ("d-prime") in signal detection theory (Green & Swets, 1966). When both distributions are normal with the same variance:

$$
AUC = \Phi\left(\frac{d'}{\sqrt{2}}\right)
$$

where $\Phi$ is the standard normal cumulative distribution function.

The ROC curve separates two things that a single pair of error rates mixes together: how well the test discriminates (the curve), and where the threshold was placed (the point on the curve). This is why simulations that compare statistical models often report power at a fixed, verified false positive rate. A method that appears more powerful may only have a more lenient threshold. For an example, see [Mixed effects simulations: what they show](mixedfx5_sim_results.md).

## Rates that condition on the decision

The second family of measures asks the question that usually matters to the person receiving the result: *given the decision, how likely is it to be correct?* These read down the columns of the table.

- **Positive predictive value** (PPV, or precision) is the proportion of positive decisions that are true positives: $TP / (TP + FP)$.
- **Negative predictive value** (NPV) is the proportion of negative decisions that are true negatives: $TN / (TN + FN)$.

Unlike sensitivity and specificity, these depend on the **base rate** (or prevalence): the proportion of cases in which the effect is truly present. By Bayes' rule:

$$
PPV = \frac{\text{sensitivity} \times \text{base rate}}{\text{sensitivity} \times \text{base rate} + (1 - \text{specificity}) \times (1 - \text{base rate})}
$$

$$
NPV = \frac{\text{specificity} \times (1 - \text{base rate})}{\text{specificity} \times (1 - \text{base rate}) + (1 - \text{sensitivity}) \times \text{base rate}}
$$

When true effects are rare, most positive results are false positives, even for a very good test. A test with 98% sensitivity and 98% specificity, applied where the base rate is 1%, has a PPV of only 0.33. Two out of three positive results are wrong. The figure below shows PPV as a function of the base rate for several values of specificity. At low base rates, PPV depends much more on specificity than on sensitivity.

![Positive predictive value as a function of base rate](images/ppv_by_base_rate.png)

The same reasoning applies to hypothesis tests. Sensitivity is the power, 1 - specificity is $\alpha$, and the base rate is the proportion of tested hypotheses that are true. With power of 0.8 and $\alpha = 0.05$, a significant result reflects a true effect 94% of the time if half of the tested hypotheses are true, but only 64% of the time if one in ten is true. With power of 0.2 and one in ten true, it is 31%. A P-value alone does not tell you how likely a significant finding is to be real.

## Accuracy

**Accuracy** is the proportion of all decisions that are correct: $(TP + TN) / (TP + FP + FN + TN)$. It is easy to understand, but it depends on the base rate and can mislead. If 95% of cases are negative, always deciding "negative" gives 95% accuracy with zero sensitivity. When the classes are unequal in size, report sensitivity and specificity separately, or report **balanced accuracy**, which is the average of the two.

## Worked example

This example simulates a test statistic with and without a true effect, applies a threshold, and computes each quantity defined above. It then traces the ROC curve by sweeping the threshold, and computes PPV at two base rates.

::::{tab-set}
:::{tab-item} MATLAB
:sync: matlab

```matlab
rng(1)
n = 10000;
truth = rand(n, 1) < 0.5;                 % a true effect is present in half the cases
stat = randn(n, 1) + 2 * truth;           % test statistic: mean 0 without an effect, mean 2 with one
threshold = 1.645;
decision = stat > threshold;              % call the result "positive" above the threshold

TP = sum(decision & truth);    FP = sum(decision & ~truth);
FN = sum(~decision & truth);   TN = sum(~decision & ~truth);

sensitivity = TP / (TP + FN);     % true positive rate, power
specificity = TN / (TN + FP);     % 1 - false positive rate
PPV = TP / (TP + FP);             % positive predictive value
NPV = TN / (TN + FN);             % negative predictive value
fprintf('sensitivity = %.3f, specificity = %.3f, PPV = %.3f, NPV = %.3f\n', sensitivity, specificity, PPV, NPV)

% ROC curve: sweep the threshold
thresholds = linspace(-4, 6, 200);
tpr = arrayfun(@(t) mean(stat(truth) > t), thresholds);
fpr = arrayfun(@(t) mean(stat(~truth) > t), thresholds);
figure; plot(fpr, tpr, 'LineWidth', 2); hold on; plot([0 1], [0 1], 'k--')
xlabel('False positive rate'); ylabel('True positive rate'); axis square

AUC = abs(trapz(fpr, tpr));               % area under the curve
AUC_theory = normcdf(2 / sqrt(2));        % for d' = 2
fprintf('AUC = %.3f (theory: %.3f)\n', AUC, AUC_theory)

% Predictive value depends on the base rate
calc_ppv = @(sens, spec, prev) sens .* prev ./ (sens .* prev + (1 - spec) .* (1 - prev));
fprintf('PPV = %.2f for a 98%%/98%% test at a 1%% base rate\n', calc_ppv(0.98, 0.98, 0.01))
fprintf('PPV = %.2f for a 90%%/90%% test at a 20%% base rate\n', calc_ppv(0.90, 0.90, 0.20))
```

```text
sensitivity = 0.652, specificity = 0.943, PPV = 0.919, NPV = 0.731
AUC = 0.919 (theory: 0.921)
PPV = 0.33 for a 98%/98% test at a 1% base rate
PPV = 0.69 for a 90%/90% test at a 20% base rate
```
:::
:::{tab-item} Python
:sync: python

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

rng = np.random.default_rng(1)
n = 10000
truth = rng.random(n) < 0.5                  # a true effect is present in half the cases
stat = rng.standard_normal(n) + 2 * truth    # test statistic: mean 0 without an effect, mean 2 with one
threshold = 1.645
decision = stat > threshold                  # call the result "positive" above the threshold

TP = np.sum(decision & truth);    FP = np.sum(decision & ~truth)
FN = np.sum(~decision & truth);   TN = np.sum(~decision & ~truth)

sensitivity = TP / (TP + FN)      # true positive rate, power
specificity = TN / (TN + FP)      # 1 - false positive rate
PPV = TP / (TP + FP)              # positive predictive value
NPV = TN / (TN + FN)              # negative predictive value
print(f"sensitivity = {sensitivity:.3f}, specificity = {specificity:.3f}, PPV = {PPV:.3f}, NPV = {NPV:.3f}")

# ROC curve: sweep the threshold
thresholds = np.linspace(-4, 6, 200)
tpr = np.array([np.mean(stat[truth] > t) for t in thresholds])
fpr = np.array([np.mean(stat[~truth] > t) for t in thresholds])
plt.plot(fpr, tpr, lw=2); plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False positive rate"); plt.ylabel("True positive rate"); plt.axis("square")

AUC = abs(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))   # area under the curve (trapezoid rule)
AUC_theory = norm.cdf(2 / np.sqrt(2))                        # for d' = 2
print(f"AUC = {AUC:.3f} (theory: {AUC_theory:.3f})")

# Predictive value depends on the base rate
def calc_ppv(sens, spec, prev):
    return sens * prev / (sens * prev + (1 - spec) * (1 - prev))

print(f"PPV = {calc_ppv(0.98, 0.98, 0.01):.2f} for a 98%/98% test at a 1% base rate")
print(f"PPV = {calc_ppv(0.90, 0.90, 0.20):.2f} for a 90%/90% test at a 20% base rate")
```

```text
sensitivity = 0.633, specificity = 0.955, PPV = 0.933, NPV = 0.726
AUC = 0.924 (theory: 0.921)
PPV = 0.33 for a 98%/98% test at a 1% base rate
PPV = 0.69 for a 90%/90% test at a 20% base rate
```
:::
::::

MATLAB and Python draw different random numbers, so the simulated values differ slightly. In this simulation the base rate is 0.5, which is why the PPV is high. Try changing `0.5` in the third line to `0.05` and see what happens to PPV and NPV, while sensitivity and specificity stay the same.

A second MATLAB example uses the CANlab function `roc_plot` to draw ROC curves and histograms for an informative and an uninformative test: <a href="/matlab_html/simple_ROC_demo.html" target="_blank">view simple_ROC_demo</a> or [download the live script](matlab_live/simple_ROC_demo.mlx). It requires [CANlab Core Tools](https://github.com/canlab/CanlabCore).

## Summary

| Quantity | Formula | Also called | Depends on base rate? |
|---|---|---|---|
| Sensitivity | $TP / (TP + FN)$ | True positive rate, hit rate, recall, power ($1 - \beta$) | No |
| Specificity | $TN / (TN + FP)$ | True negative rate ($1 - \alpha$) | No |
| False positive rate | $FP / (TN + FP)$ | Type I error rate ($\alpha$), false alarm rate | No |
| Miss rate | $FN / (TP + FN)$ | Type II error rate ($\beta$) | No |
| Positive predictive value | $TP / (TP + FP)$ | Precision | Yes |
| Negative predictive value | $TN / (TN + FN)$ | | Yes |
| Accuracy | $(TP + TN) / \text{all}$ | | Yes |
| AUC | Area under the ROC curve | | No |

## Activity

1. A screening test has 90% sensitivity and 95% specificity. Calculate the PPV when the base rate is 20%, 2%, and 0.2%. Which would improve PPV more at a 2% base rate: raising sensitivity to 99%, or raising specificity to 99%?
2. Modify the worked example so that the true effect is 1 standard deviation instead of 2. What happens to the ROC curve and the AUC? Check the AUC against the formula above.
3. In the worked example, find the threshold that gives a false positive rate of 0.01. What is the sensitivity at that threshold?

## References

Fawcett, T. (2006). An introduction to ROC analysis. *Pattern Recognition Letters, 27*(8), 861-874. https://doi.org/10.1016/j.patrec.2005.10.010

Green, D. M., & Swets, J. A. (1966). *Signal detection theory and psychophysics.* Wiley.
