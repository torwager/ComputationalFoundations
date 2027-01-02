# Parameterizing models in a GLM

Specifying, or parameterizing, a GLM involves choices about two separate processes: **Coding** turns group assignments and/or continuous variables into numeric codes in the design matrix (X), and **contrasts** specify combinations of coefficients about which statistical inferences are made. They are easy to mix up, because the same sets of numbers (1 and -1, Helmert weights, polynomial weights) can appear in either one.

1. **How the design matrix $X$ is coded.** A categorical variable such as group has to be turned into numeric columns of $X$. There are many ways to do this. The choice decides what each parameter estimate $\hat{\beta}$ means.
2. **Which contrasts $C$ are tested.** A contrast is a weighted sum of the parameter estimates, $C^T\hat{\beta}$. The weights are chosen after the model is fitted, and they combine the $\hat{\beta}s$ into the comparison we want to test.

This page covers them in that order: [Part 1](#coding-x) is about $X$, and [Part 2](#contrasts-c) is about $C$ and how the two are connected.

Two facts hold throughout:

- **Every full-rank coding of the same groups fits the data equally well.** The fitted values, the residuals, the error variance $\hat{\sigma}^2$ and the overall F-test for group are identical. Only the meaning of the individual $\hat{\beta}s$ changes.
- **Any comparison among group means can be tested under any coding.** The coding changes which contrast weights are needed for that comparison, but it does not change the result (i.e., descriptive or inferential statistics).
- **Colinearity matters for regressors, not contrasts**. Regression coefficients (${\beta}s$) are estimated simultaneously, and colinearity among them affects their estimates and statistical inferences. Contrast matrices $C$ are applied to $\hat{\beta}s$ after estimation and colinearity among them (columns of $C$ in the notation here) does not alter their estimates or inferences. 

(coding-x)=
## Part 1: Coding the design matrix $X$

### The running example

We have 4 groups with 2 observations each, so $X$ has 8 rows. The vector $g$ holds the group number of each observation:

$$
g = \begin{bmatrix} 1 & 1 & 2 & 2 & 3 & 3 & 4 & 4 \end{bmatrix}^T
$$

A **coding scheme** gives each group one row of numeric codes. We collect these rows in a matrix $K$, with one row per group. $K$ is the design matrix with the repeated rows removed: it has one row for each group, where $X$ has one row for each observation. Each row of $X$ is the row of $K$ for that observation's group. In MATLAB this is one line: `X = K(g, :)`.

For example, here are $K$ and $X$ for dummy coding, which is described in more detail below. Group 1's codes (1, 1, 0, 0) are row 1 of $K$, and they appear in $X$ in every row where $g = 1$.

$$
K = \begin{array}{c|rrrr}
g & x_0 & x_1 & x_2 & x_3 \\
\hline
1 & 1 & 1 & 0 & 0 \\
2 & 1 & 0 & 1 & 0 \\
3 & 1 & 0 & 0 & 1 \\
4 & 1 & 0 & 0 & 0 \\
\end{array}
\qquad \Longrightarrow \qquad
X = \begin{array}{c|rrrr}
g & x_0 & x_1 & x_2 & x_3 \\
\hline
1 & 1 & 1 & 0 & 0 \\
1 & 1 & 1 & 0 & 0 \\
2 & 1 & 0 & 1 & 0 \\
2 & 1 & 0 & 1 & 0 \\
3 & 1 & 0 & 0 & 1 \\
3 & 1 & 0 & 0 & 1 \\
4 & 1 & 0 & 0 & 0 \\
4 & 1 & 0 & 0 & 0 \\
\end{array}
$$

In these matrices and the ones below, the group number $g$ is shown to the left of the vertical line. It is not part of $K$ or $X$. The columns to the right of the line are the columns of $X$: $x_0$ is the intercept and $x_1, x_2, x_3$ are the group codes.

### What does each $\hat{\beta}$ mean?

The model says that the mean of each group is its row of codes times $\beta$. Let $\mu_1$ to $\mu_4$ be the 4 group means. For the dummy-coded $K$ above, reading across its rows gives one equation per group:

$$
\begin{aligned}
\mu_1 &= \beta_0 + \beta_1 \\
\mu_2 &= \beta_0 + \beta_2 \\
\mu_3 &= \beta_0 + \beta_3 \\
\mu_4 &= \beta_0
\end{aligned}
$$

Solving these four equations for the $\beta s$ tells us what each one means. The last equation gives $\beta_0 = \mu_4$, and substituting it into the first gives $\beta_1 = \mu_1 - \mu_4$, and so on.

In matrix form, the four equations are $\mu = K\beta$, and solving them is the same as inverting $K$:

$$
\mu = K\beta \qquad \Longrightarrow \qquad \beta = K^{-1}\mu
$$

For the dummy-coded $K$, the inverse is:

$$
K^{-1} = \begin{array}{c|rrrr}
 & \mu_1 & \mu_2 & \mu_3 & \mu_4 \\
\hline
\beta_0 & 0 & 0 & 0 & 1 \\
\beta_1 & 1 & 0 & 0 & -1 \\
\beta_2 & 0 & 1 & 0 & -1 \\
\beta_3 & 0 & 0 & 1 & -1 \\
\end{array}
$$

Read across each row. The row for $\beta_0$ has a 1 under $\mu_4$, so $\beta_0 = \mu_4$, the mean of Group 4. The row for $\beta_1$ has 1 under $\mu_1$ and -1 under $\mu_4$, so $\beta_1 = \mu_1 - \mu_4$, the difference between Groups 1 and 4.

```matlab
K = [1 1 0 0; 1 0 1 0; 1 0 0 1; 1 0 0 0];   % dummy codes, one row per group
inv(K)                                      % one row per beta, one column per group mean
```

**Each row of $K^{-1}$ is the set of weights on the group means that one $\beta$ estimates.** This works for every coding scheme. For dummy coding the answer is easy to see without any algebra. For other codings it is not, and `inv(K)` is the reliable way to find out what a coding estimates.

Notice that the codes in $K$ and the weights in $K^{-1}$ are different numbers. Confusing the two is the main source of confusion between coding $X$ and writing contrasts.

### Simple example: two groups

With two groups we need the intercept and one column of codes. Here are two common choices, with 3 observations per group:

$$
\textbf{Effects codes} \quad
\begin{array}{c|rr}
g & x_0 & x_1 \\
\hline
1 & 1 & -1 \\
1 & 1 & -1 \\
1 & 1 & -1 \\
2 & 1 & 1 \\
2 & 1 & 1 \\
2 & 1 & 1 \\
\end{array}
\qquad \qquad
\textbf{Dummy codes} \quad
\begin{array}{c|rr}
g & x_0 & x_1 \\
\hline
1 & 1 & 0 \\
1 & 1 & 0 \\
1 & 1 & 0 \\
2 & 1 & 1 \\
2 & 1 & 1 \\
2 & 1 & 1 \\
\end{array}
$$

- **Effects codes (-1 and 1):** $\hat{\beta}_0$ is the midpoint of the two group means, and $\hat{\beta}_1$ is half the difference, (Group 2 - Group 1) / 2. With codes of -0.5 and 0.5, $\hat{\beta}_1$ is the full difference.
- **Dummy codes (0 and 1):** $\hat{\beta}_0$ is the mean of Group 1, and $\hat{\beta}_1$ is the full difference, Group 2 - Group 1.

Any two different numbers will work as codes. Changing them changes the **scale** of $\hat{\beta}_1$, but not its t-value or P-value, because the scale cancels in the t-test. What does change is the meaning of the intercept, and with it the intercept's t-value and P-value. With dummy codes, the intercept tests whether Group 1's mean differs from 0. With effects codes, it tests whether the average of the two group means differs from 0.

In brain imaging we often care whether the average participant's value (e.g., brain activity) differs from 0 after controlling for other predictors, so we care about the intercept. This makes effects codes very useful.

If $n_1$ and $n_2$ are not equal, the effects-coded intercept is still the midpoint of the two group means. It is not the mean of all observations, and its variance is larger than it would be with equal group sizes. The variance of $\hat{\beta}_1$ is larger too.

### More than two groups

One column of codes is enough for 2 groups. With $k$ groups we need $k - 1$ columns of codes plus the intercept (or $k$ columns and no intercept), because differences among $k$ means span a $(k-1)$-dimensional space. Using all $k$ indicator columns together with an intercept makes $X$ rank deficient, since the indicator columns sum to the intercept column.

### Cell-means coding

The simplest coding has one indicator column per group and no intercept:

$$
\begin{array}{c|rrrr}
g & x_1 & x_2 & x_3 & x_4 \\
\hline
1 & 1 & 0 & 0 & 0 \\
1 & 1 & 0 & 0 & 0 \\
2 & 0 & 1 & 0 & 0 \\
2 & 0 & 1 & 0 & 0 \\
3 & 0 & 0 & 1 & 0 \\
3 & 0 & 0 & 1 & 0 \\
4 & 0 & 0 & 0 & 1 \\
4 & 0 & 0 & 0 & 1 \\
\end{array}
$$

Here $K$ is the identity matrix, so each $\hat{\beta}$ is simply one group's mean. No $\hat{\beta}$ is a comparison between groups, so every comparison has to be made with a contrast. This is the coding that makes contrasts easiest to write and read, and Part 2 starts from it.

### Dummy coding and centered dummy coding

**Dummy coding** (also called treatment or reference coding) uses an intercept and an indicator column for every group but one. The group left out is the **reference group**. Here it is Group 4. **Centered dummy coding** (called simple coding on the UCLA page linked below) subtracts 1/4 from every code, so that each column of codes sums to zero across the 4 groups.

**Dummy coding (reference = Group 4):**

$$
\begin{array}{c|rrrr}
g & x_0 & x_1 & x_2 & x_3 \\
\hline
1 & 1 & 1 & 0 & 0 \\
1 & 1 & 1 & 0 & 0 \\
2 & 1 & 0 & 1 & 0 \\
2 & 1 & 0 & 1 & 0 \\
3 & 1 & 0 & 0 & 1 \\
3 & 1 & 0 & 0 & 1 \\
4 & 1 & 0 & 0 & 0 \\
4 & 1 & 0 & 0 & 0 \\
\end{array}
$$

**Centered dummy coding:**

$$
\begin{array}{c|rrrr}
g & x_0 & x_1 & x_2 & x_3 \\
\hline
1 & 1 & 3/4 & -1/4 & -1/4 \\
1 & 1 & 3/4 & -1/4 & -1/4 \\
2 & 1 & -1/4 & 3/4 & -1/4 \\
2 & 1 & -1/4 & 3/4 & -1/4 \\
3 & 1 & -1/4 & -1/4 & 3/4 \\
3 & 1 & -1/4 & -1/4 & 3/4 \\
4 & 1 & -1/4 & -1/4 & -1/4 \\
4 & 1 & -1/4 & -1/4 & -1/4 \\
\end{array}
$$

- **Both:** $\hat{\beta}_1, \hat{\beta}_2, \hat{\beta}_3$ are the differences Group 1 - Group 4, Group 2 - Group 4 and Group 3 - Group 4.
- **Dummy:** the intercept $\hat{\beta}_0$ is the mean of the reference group.
- **Centered dummy:** the intercept is the average of the 4 group means. Centering changes only the intercept.

With unequal group sizes, the codes 3/4 and -1/4 still make the intercept the unweighted average of the group means. If you center by subtracting each column's own mean instead, the intercept becomes the mean of all observations, which weights larger groups more.

### Effects coding

**Effects coding** (also called deviation coding or sum-to-zero coding) is the extension of the -1 and 1 codes to $k$ groups. The last group gets -1 in every column.

$$
\begin{array}{c|rrrr}
g & x_0 & x_1 & x_2 & x_3 \\
\hline
1 & 1 & 1 & 0 & 0 \\
1 & 1 & 1 & 0 & 0 \\
2 & 1 & 0 & 1 & 0 \\
2 & 1 & 0 & 1 & 0 \\
3 & 1 & 0 & 0 & 1 \\
3 & 1 & 0 & 0 & 1 \\
4 & 1 & -1 & -1 & -1 \\
4 & 1 & -1 & -1 & -1 \\
\end{array}
$$

- **Intercept:** the average of the 4 group means (the grand mean).
- **$\hat{\beta}_1, \hat{\beta}_2, \hat{\beta}_3$:** each is one group's mean minus the grand mean. These are comparisons with the average of all groups, not with a reference group.
- **Group 4:** it has no $\hat{\beta}$ of its own. Its deviation from the grand mean is $-(\hat{\beta}_1 + \hat{\beta}_2 + \hat{\beta}_3)$.

Effects coding and centered dummy coding are easy to confuse, because each one's codes are the other one's weights on the group means:

| | Codes for $x_1$ (Groups 1 to 4) | What $\hat{\beta}_1$ estimates | Weights on the group means (row of $K^{-1}$) |
|---|---|---|---|
| Centered dummy | 3/4, -1/4, -1/4, -1/4 | Group 1 - Group 4 | 1, 0, 0, -1 |
| Effects | 1, 0, 0, -1 | Group 1 - grand mean | 3/4, -1/4, -1/4, -1/4 |

### Helmert and reverse Helmert coding

These codings compare each group with the average of the groups after it (Helmert) or before it (reverse Helmert, also called difference coding). They are most useful when the groups have a natural order.

**Helmert coding:**

$$
\begin{array}{c|rrrr}
g & x_0 & x_1 & x_2 & x_3 \\
\hline
1 & 1 & 3/4 & 0 & 0 \\
1 & 1 & 3/4 & 0 & 0 \\
2 & 1 & -1/4 & 2/3 & 0 \\
2 & 1 & -1/4 & 2/3 & 0 \\
3 & 1 & -1/4 & -1/3 & 1/2 \\
3 & 1 & -1/4 & -1/3 & 1/2 \\
4 & 1 & -1/4 & -1/3 & -1/2 \\
4 & 1 & -1/4 & -1/3 & -1/2 \\
\end{array}
$$

**Reverse Helmert coding:**

$$
\begin{array}{c|rrrr}
g & x_0 & x_1 & x_2 & x_3 \\
\hline
1 & 1 & -1/2 & -1/3 & -1/4 \\
1 & 1 & -1/2 & -1/3 & -1/4 \\
2 & 1 & 1/2 & -1/3 & -1/4 \\
2 & 1 & 1/2 & -1/3 & -1/4 \\
3 & 1 & 0 & 2/3 & -1/4 \\
3 & 1 & 0 & 2/3 & -1/4 \\
4 & 1 & 0 & 0 & 3/4 \\
4 & 1 & 0 & 0 & 3/4 \\
\end{array}
$$

- **Helmert:** $\hat{\beta}_1$ = Group 1 - average of Groups 2, 3, 4. $\hat{\beta}_2$ = Group 2 - average of Groups 3, 4. $\hat{\beta}_3$ = Group 3 - Group 4.
- **Reverse Helmert:** $\hat{\beta}_1$ = Group 2 - Group 1. $\hat{\beta}_2$ = Group 3 - average of Groups 1, 2. $\hat{\beta}_3$ = Group 4 - average of Groups 1, 2, 3.
- **Intercept (both):** the average of the 4 group means.

These codes are **orthogonal**: every column of codes is uncorrelated with the others and with the intercept when group sizes are equal.

The fractions are chosen so that each $\hat{\beta}$ is a difference between means in the units of $y$. Integer versions are common. For example, R's `contr.helmert` uses the columns (-1, 1, 0, 0), (-1, -1, 2, 0) and (-1, -1, -1, 3), which is reverse Helmert coding in the terms used here. With those codes the $\hat{\beta}s$ are 1/2, 1/3 and 1/4 of the differences above. Their t-values and P-values are unchanged.

The CANlab function `create_orthogonal_contrast_set(4)` returns a set of this kind, with rows (1, -1, 0, 0), (1/2, 1/2, -1, 0) and (1/3, 1/3, 1/3, -1). Each row is a set of **contrast weights**: the average of the earlier groups minus the next group. They are meant to be used as contrasts on group means (Part 2). If the transposed matrix is used as codes in $X$ instead, the model fits equally well, but the $\hat{\beta}s$ are 1/2, 2/3 and 3/4 of those differences.

### Polynomial coding for ordered groups

When the groups are equally spaced levels of an ordered variable (e.g., dose), **orthogonal polynomial codes** test for linear, quadratic and cubic trends across the levels. The codes for 4 levels are (-3, -1, 1, 3) for linear, (1, -1, -1, 1) for quadratic and (-1, 3, -3, 1) for cubic. Here each column is scaled to unit length:

$$
\begin{array}{c|rrrr}
g & x_0 & \text{linear} & \text{quadratic} & \text{cubic} \\
\hline
1 & 1 & -0.671 & 0.5 & -0.224 \\
1 & 1 & -0.671 & 0.5 & -0.224 \\
2 & 1 & -0.224 & -0.5 & 0.671 \\
2 & 1 & -0.224 & -0.5 & 0.671 \\
3 & 1 & 0.224 & -0.5 & -0.671 \\
3 & 1 & 0.224 & -0.5 & -0.671 \\
4 & 1 & 0.671 & 0.5 & 0.224 \\
4 & 1 & 0.671 & 0.5 & 0.224 \\
\end{array}
$$

```matlab
c = [-3 -1 1 3; 1 -1 -1 1; -1 3 -3 1]';   % linear, quadratic, cubic
c = c ./ vecnorm(c);                      % scale each column to unit length
K = [ones(4, 1) c];
```

These codes are orthogonal, and the intercept is the average of the group means. Rescaling a column changes the size of its $\hat{\beta}$ and not its t-value.

### Do the codes need to be orthogonal?

No. Each $\hat{\beta}$ tests a well-defined comparison whether or not the codes are orthogonal. With dummy coding, $\hat{\beta}_1$ is the Group 1 - Group 4 difference, and its t-value is exactly the t-value of that comparison tested any other way (see the [worked example](#worked-example)). The correlation among dummy-coded regressors does not make this test wrong or less precise.

What orthogonal codes add, when group sizes are equal:

- **Uncorrelated estimates.** $(X^TX)^{-1}$ is diagonal, so the $\hat{\beta}s$ are uncorrelated. With dummy coding they are correlated (0.5 here), because every one of them uses the same reference group.
- **Sums of squares that add up.** The $k - 1$ orthogonal comparisons split the between-group sum of squares into separate, non-overlapping pieces.

With unequal group sizes, orthogonal codes no longer give uncorrelated columns of $X$, and these properties hold only approximately.

### Summary of codings for 4 groups

| Coding | Intercept $\hat{\beta}_0$ | $\hat{\beta}_1, \hat{\beta}_2, \hat{\beta}_3$ | Codes orthogonal? |
|---|---|---|---|
| Cell means | none | ($\hat{\beta}_1$ to $\hat{\beta}_4$) the 4 group means | yes |
| Dummy | mean of reference group | each group - reference group | no |
| Centered dummy | average of group means | each group - reference group | no |
| Effects | average of group means | each group - average of group means | no |
| Helmert | average of group means | each group - average of later groups | yes |
| Reverse Helmert | average of group means | each group - average of earlier groups | yes |
| Polynomial | average of group means | linear, quadratic, cubic trend | yes |

### ANCOVA: adding a continuous covariate

An Analysis of Covariance (ANCOVA) combines group codes and one or more continuous covariates in the same $X$. It estimates group differences while controlling for the covariate. We add a column to the effects-coded $X$ above with each participant's age, centered by subtracting the mean age (42.5):

$$
\begin{array}{cc|rrrrr}
g & \text{age} & x_0 & x_1 & x_2 & x_3 & \text{age}_c \\
\hline
1 & 30 & 1 & 1 & 0 & 0 & -12.5 \\
1 & 50 & 1 & 1 & 0 & 0 & 7.5 \\
2 & 25 & 1 & 0 & 1 & 0 & -17.5 \\
2 & 45 & 1 & 0 & 1 & 0 & 2.5 \\
3 & 40 & 1 & 0 & 0 & 1 & -2.5 \\
3 & 60 & 1 & 0 & 0 & 1 & 17.5 \\
4 & 35 & 1 & -1 & -1 & -1 & -7.5 \\
4 & 55 & 1 & -1 & -1 & -1 & 12.5 \\
\end{array}
$$

The model fits one line per group, and the lines are parallel.

- **Covariate slope:** the change in $y$ per year of age, within groups. It is the same for every group.
- **Group $\hat{\beta}s$:** the group effects **adjusted** for age. They compare the heights of the parallel lines, that is, the groups at the same age. Their meaning otherwise follows the coding (here, each group minus the average of the groups).
- **Intercept:** with a centered covariate, the average of the adjusted group means at the mean age. With an uncentered covariate, it is the predicted value at age 0, which is rarely meaningful.

In this model, centering the covariate changes only the intercept. The group $\hat{\beta}s$ and the slope stay the same.

### ANCOVA with interactions

To let the slope differ between groups, add the **products** of the group codes and the covariate as extra columns. With 2 groups (effects codes -1 and 1) and 4 observations per group:

$$
\begin{array}{cc|rrrr}
g & \text{age} & x_0 & \text{group} & \text{age}_c & \text{group} \times \text{age}_c \\
\hline
1 & 30 & 1 & -1 & -17.5 & 17.5 \\
1 & 40 & 1 & -1 & -7.5 & 7.5 \\
1 & 50 & 1 & -1 & 2.5 & -2.5 \\
1 & 60 & 1 & -1 & 12.5 & -12.5 \\
2 & 35 & 1 & 1 & -12.5 & -12.5 \\
2 & 45 & 1 & 1 & -2.5 & -2.5 \\
2 & 55 & 1 & 1 & 7.5 & 7.5 \\
2 & 65 & 1 & 1 & 17.5 & 17.5 \\
\end{array}
$$

- **Interaction $\hat{\beta}$:** half the difference between the two groups' slopes (half, because the codes are -1 and 1).
- **Covariate $\hat{\beta}$:** the average of the two groups' slopes.
- **Group $\hat{\beta}$:** half the difference between the two lines **where the covariate column equals 0**. The lines are not parallel, so the group difference depends on age.

Centering matters much more here than in the model without an interaction. With a centered covariate, the group $\hat{\beta}$ is the group difference at the mean age. With an uncentered covariate, it is the group difference at age 0. For example, with $y$ = (5, 6, 8, 9, 9, 12, 16, 19) in the table above, the group $\hat{\beta}$ is 2.9 with centered age and -1.85 with uncentered age. The sign reverses, because the two fitted lines cross between age 0 and the ages that were observed. The interaction $\hat{\beta}$ (0.10) is the same either way.

(contrasts-c)=
## Part 2: Contrasts with the contrast matrix $C$

### What $C$ is

A contrast is a weighted sum of the parameter estimates. Following the [previous page](glm2_param_inference.md), the contrast matrix $C$ has one **row for each column of $X$** and one **column for each contrast**. The contrast values are

$$
C^T\hat{\beta}
$$

with variance $\hat{\sigma}^2 C^T(X^TX)^{-1}C$, which gives a t-test for each contrast.

So $C$ is not a part of $X$, and it does not change the model that is fitted. It is applied afterwards, to the $\hat{\beta}s$. Its rows line up with the columns of $X$, which has an important consequence:

**A contrast vector has no meaning by itself. What it tests depends on how $X$ was coded.** Take the weights (1, -1, 0, 0). With cell-means coding they test Group 1 - Group 2. With dummy coding they give $\hat{\beta}_0 - \hat{\beta}_1$, which is the Group 4 mean minus the Group 1 - Group 4 difference. That is not a comparison anyone wants.

### Contrasts on group means

With cell-means coding, each $\hat{\beta}$ is a group mean, so contrast weights apply directly to the group means. Here is a contrast matrix with four contrasts, one per column:

$$
C = \begin{array}{c|rrrr}
 & c_1 & c_2 & c_3 & c_4 \\
\hline
\text{Group 1} & 1 & 1 & 1/2 & -3 \\
\text{Group 2} & -1 & -1/3 & 1/2 & -1 \\
\text{Group 3} & 0 & -1/3 & -1/2 & 1 \\
\text{Group 4} & 0 & -1/3 & -1/2 & 3 \\
\end{array}
$$

- **$c_1$:** Group 1 - Group 2, a pairwise comparison.
- **$c_2$:** Group 1 - the average of the other three groups.
- **$c_3$:** the average of Groups 1 and 2 - the average of Groups 3 and 4.
- **$c_4$:** a linear trend across the four groups.

With the example data used below (group means 5, 8, 10 and 14), the contrast values $C^T\hat{\beta}$ are -3, -5.67, -5.5 and 29, with t-values of -1.60, -3.71, -4.16 and 4.90 on 4 error df.

### Properties of contrasts

- **Weights that sum to zero compare groups.** Anything shared by all groups cancels. Weights that do not sum to zero are still valid linear combinations, and they test whether a weighted average differs from zero. For example, (1/4, 1/4, 1/4, 1/4) tests whether the average of the group means differs from zero.
- **Scale changes the value, not the test.** Multiplying a contrast by a constant multiplies its value and its standard error by the same constant, so the t-value is unchanged. If the positive weights sum to 1 and the negative weights sum to -1, as in $c_1$ to $c_3$, the contrast value is a difference between averages in the units of $y$.
- **Contrasts can be orthogonal, and do not have to be.** With equal group sizes, two contrasts on group means are orthogonal when the sum of the products of their weights is zero, and their estimates are then uncorrelated. In general the covariance of two contrasts is $\hat{\sigma}^2 c_1^T(X^TX)^{-1}c_2$. A set of $k - 1$ orthogonal contrasts splits the between-group sum of squares into separate pieces. Contrasts that are not orthogonal are still valid tests; they just ask overlapping questions.

Standard sets of contrasts have the same names as the codings in Part 1. Helmert contrasts and polynomial contrasts on 4 group means are:

$$
C_{\text{Helmert}} = \begin{bmatrix}
1 & 0 & 0 \\
-1/3 & 1 & 0 \\
-1/3 & -1/2 & 1 \\
-1/3 & -1/2 & -1 \\
\end{bmatrix}
\qquad
C_{\text{polynomial}} = \begin{bmatrix}
-3 & 1 & -1 \\
-1 & -1 & 3 \\
1 & -1 & -3 \\
3 & 1 & 1 \\
\end{bmatrix}
$$

### How coding and contrasts are connected

Coding $X$ and writing contrasts are two routes to the same tests.

**A coded $\hat{\beta}$ is a contrast that has been built into $X$.** From Part 1, $\beta = K^{-1}\mu$, so each $\hat{\beta}$ in a coded model is a contrast on the group means whose weights are a row of $K^{-1}$. Fitting $X$ with Helmert codes and reading off the three group coefficients gives the same values and the same t-tests as fitting $X$ with cell-means coding and applying $C_{\text{Helmert}}$. The columns of $C_{\text{Helmert}}$ are rows 2 to 4 of $K^{-1}$ for Helmert coding.

The Helmert **codes** in $X$ (3/4, -1/4, -1/4, -1/4 in the first column) and the Helmert **contrast weights** in $C$ (1, -1/3, -1/3, -1/3) are different numbers, but they are proportional. That is true only for orthogonal codings. For dummy and effects coding, the codes and the contrast weights are not proportional, as the table in Part 1 shows.

**Any contrast on the group means can be rewritten for any coding.** Let $L$ be a contrast on the group means. Because $\mu = K\beta$,

$$
L^T\mu = L^TK\beta = (K^TL)^T\beta \qquad \Longrightarrow \qquad C = K^TL
$$

For example, the comparison Group 1 - Group 4 has $L$ = (1, 0, 0, -1). The weights on the $\hat{\beta}s$ that test it are:

| Coding of $X$ | $C = K^TL$ |
|---|---|
| Cell means | (1, 0, 0, -1) |
| Dummy (reference = Group 4) | (0, 1, 0, 0) |
| Centered dummy | (0, 1, 0, 0) |
| Effects | (0, 2, 1, 1) |
| Helmert | (0, 1, 1/3, 1/2) |
| Reverse Helmert | (0, -1/2, -1/3, -1) |

Every row gives the same contrast value and the same t-value. Under effects coding the weights are (0, 2, 1, 1), which few people would guess. This is why it is essential to know how $X$ was coded before writing a contrast, and why cell-means coding is often the easiest choice when the tests of interest are contrasts.

### Testing several contrasts together: F-contrasts

A contrast matrix with $q$ columns can also be tested as a set, with an F-test on $q$ and $n - p$ degrees of freedom:

$$
F = \frac{(C^T\hat{\beta})^T \left[ C^T(X^TX)^{-1}C \right]^{-1} (C^T\hat{\beta})}{q \hat{\sigma}^2}
$$

The overall test for any difference among 4 groups uses any 3 linearly independent contrasts among the group means. It gives the same F whichever 3 are chosen and however $X$ is coded (F = 8.14, P = 0.035 for the example data). In a coded model with an intercept, it is the test that $\beta_1 = \beta_2 = \beta_3 = 0$.

### Contrasts in ANCOVA

In an ANCOVA, $C$ has a row for every column of $X$, including the covariate columns.

- **Adjusted group comparisons:** put the usual weights on the group columns and 0 on the covariate. With cell-means coding plus a centered covariate, (1, 0, 0, -1, 0) tests Group 1 - Group 4 adjusted for the covariate.
- **Slope differences:** in a model with group-by-covariate products, put the weights on the product columns.

(worked-example)=
## Worked example

This example builds $X$ from $g$ under six codings, fits each model, and tests the comparison Group 1 - Group 4 under each one, using $C = K^TL$.

::::{tab-set}
:::{tab-item} MATLAB
```matlab
g = [1 1 2 2 3 3 4 4]';                   % group of each observation
y = [4 6 7 9 8 12 13 15]';                % outcome; group means are 5, 8, 10, 14

% K has one row of codes per group. Column 1 is the intercept (except cell means).
I4 = eye(4);
K.cellmeans  = I4;
K.dummy      = [ones(4,1) I4(:, 1:3)];                       % reference = group 4
K.centered   = [ones(4,1) I4(:, 1:3) - 1/4];
K.effects    = [ones(4,1) [eye(3); -1 -1 -1]];
K.helmert    = [ones(4,1) [3/4 0 0; -1/4 2/3 0; -1/4 -1/3 1/2; -1/4 -1/3 -1/2]];
K.revhelmert = [ones(4,1) [-1/2 -1/3 -1/4; 1/2 -1/3 -1/4; 0 2/3 -1/4; 0 0 3/4]];

L = [1 0 0 -1]';                          % contrast on the group means: group 1 - group 4

names = fieldnames(K);
for i = 1:numel(names)
    Ki = K.(names{i});
    X  = Ki(g, :);                        % design matrix: look up each observation's row of codes
    b  = X \ y;                           % parameter estimates
    e  = y - X * b;
    s2 = (e' * e) / (size(X, 1) - size(X, 2));
    C  = Ki' * L;                         % the same contrast, written for this coding
    t  = (C' * b) / sqrt(s2 * C' * inv(X' * X) * C);
    fprintf('%-11s b = [%6.2f %6.2f %6.2f %6.2f]   C = [%2g %2g %2g %2g]   C''b = %5.2f   t = %5.2f   SSE = %g\n', ...
        names{i}, b, C, C' * b, t, e' * e);
end
```
:::
:::{tab-item} Python
```python
import numpy as np

g = np.array([1, 1, 2, 2, 3, 3, 4, 4])            # group of each observation
y = np.array([4, 6, 7, 9, 8, 12, 13, 15.])        # outcome; group means are 5, 8, 10, 14

# K has one row of codes per group. Column 1 is the intercept (except cell means).
I4, one = np.eye(4), np.ones((4, 1))
K = {
    "cellmeans":  I4,
    "dummy":      np.hstack([one, I4[:, :3]]),                       # reference = group 4
    "centered":   np.hstack([one, I4[:, :3] - 1/4]),
    "effects":    np.hstack([one, np.vstack([np.eye(3), -np.ones(3)])]),
    "helmert":    np.hstack([one, [[3/4, 0, 0], [-1/4, 2/3, 0], [-1/4, -1/3, 1/2], [-1/4, -1/3, -1/2]]]),
    "revhelmert": np.hstack([one, [[-1/2, -1/3, -1/4], [1/2, -1/3, -1/4], [0, 2/3, -1/4], [0, 0, 3/4]]]),
}

L = np.array([1, 0, 0, -1.])                      # contrast on the group means: group 1 - group 4

for name, Ki in K.items():
    X = Ki[g - 1, :]                              # design matrix: look up each observation's row of codes
    b = np.linalg.solve(X.T @ X, X.T @ y)         # parameter estimates
    e = y - X @ b
    s2 = e @ e / (X.shape[0] - X.shape[1])
    C = Ki.T @ L                                  # the same contrast, written for this coding
    t = (C @ b) / np.sqrt(s2 * C @ np.linalg.inv(X.T @ X) @ C)
    print(f"{name:11s} b = {np.round(b, 2)}   C = {np.round(C, 3)}   C'b = {C @ b:5.2f}   t = {t:5.2f}   SSE = {e @ e:g}")
```
:::
::::

Output (MATLAB):

```text
cellmeans   b = [  5.00   8.00  10.00  14.00]   C = [ 1  0  0 -1]   C'b = -9.00   t = -4.81   SSE = 14
dummy       b = [ 14.00  -9.00  -6.00  -4.00]   C = [ 0  1  0  0]   C'b = -9.00   t = -4.81   SSE = 14
centered    b = [  9.25  -9.00  -6.00  -4.00]   C = [ 0  1  0  0]   C'b = -9.00   t = -4.81   SSE = 14
effects     b = [  9.25  -4.25  -1.25   0.75]   C = [ 0  2  1  1]   C'b = -9.00   t = -4.81   SSE = 14
helmert     b = [  9.25  -5.67  -4.00  -4.00]   C = [ 0  1 0.333333 0.5]   C'b = -9.00   t = -4.81   SSE = 14
revhelmert  b = [  9.25   3.00   3.50   6.33]   C = [ 0 -0.5 -0.333333 -1]   C'b = -9.00   t = -4.81   SSE = 14
```

What to notice:

- **Same fit.** The residual sum of squares (SSE) is 14 under every coding.
- **Different $\hat{\beta}s$.** Each row of `b` matches the summary table in Part 1. For example, the dummy-coded intercept is 14, the mean of Group 4, and the other intercepts are 9.25, the average of the four group means.
- **Same contrast.** Group 1 - Group 4 is -9 with t = -4.81 under every coding, using a different $C$ each time.
- **A coded $\hat{\beta}$ is a contrast.** Under dummy coding, $C$ = (0, 1, 0, 0) just picks out $\hat{\beta}_1$. So the t-test on the dummy-coded $\hat{\beta}_1$ is the same test as the contrast (1, 0, 0, -1) on the cell means.

Code for this page: MATLAB script [glm4_codings_demo.m](matlab_code/glm4_codings_demo.m)

## Which should you choose?

- **If your questions are specific comparisons among groups,** cell-means coding plus contrasts is the most transparent choice. Each $\hat{\beta}$ is a group mean, and each contrast can be read directly.
- **If you want to read the tests straight from the $\hat{\beta}s$,** choose the coding whose $\hat{\beta}s$ are the comparisons you want: dummy coding for comparisons with a control group, effects coding for comparisons with the average, Helmert or polynomial coding for ordered groups.
- **If the intercept matters,** as it often does in brain imaging, use a coding whose intercept is the average of the group means (centered dummy, effects, Helmert or polynomial), and center any covariates.
- **If the model includes interactions,** center the covariates and use codes that sum to zero, so that each lower-order $\hat{\beta}$ is an average effect and not the effect at an arbitrary zero point.

The UCLA statistical consulting group has a useful [page on coding systems](https://stats.oarc.ucla.edu/spss/faq/coding-systems-for-categorical-variables-in-regression-analysis/). For each system it lists both the "regression coding" (the codes entered in $X$, our $K$) and the "contrast coding" (what each $\hat{\beta}$ estimates, our $K^{-1}$).
