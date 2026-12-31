# Linear maps, forward and backward: overview

This series follows one question through seven models:

> A matrix maps one space into another. **How do you run the map backward?**

Regression, encoding ("Haufe") maps, PCA reconstruction, ridge regression in its dual form, kernel methods, and the "logit lens" used to interpret large language models all contain an answer to that question. The answers are closely related, and seeing them side by side makes each one easier to understand.

The starting point is a fact from linear algebra. A rectangular matrix has no inverse. If $X$ is $n \times p$, there is no matrix that undoes it in both directions. What we have instead are three substitutes of increasing quality:

| Level | Backward map | What it uses | Exact when |
|---|---|---|---|
| 1 | Transpose, $X^T$ | Nothing but the matrix itself | Columns are orthonormal, $X^TX = I$ |
| 2 | Pseudoinverse, $X^+ = (X^TX)^{-1}X^T$ | The Gram matrix, to undo scaling and correlation | The inputs are uncorrelated with equal variance |
| 3 | Reverse regression | The covariance of the data being reconstructed | Always (it is the best linear predictor) |

Almost everything in the series is one of these three levels in a different setting:

- Ordinary least squares is level 2 applied to $X$.
- A tied-weights neural network layer, and the logit lens, are level 1.
- PCA is the special case where levels 1 and 2 coincide, because the basis is orthonormal.
- The Haufe transformation is level 3.
- Ridge regression slides continuously from level 1 (heavy regularization) to level 2 (none).

## Sequence

1. [Regression as projection](linmaps1_projection.md). Two spaces, two Gram matrices, the hat matrix, and why the transpose is not the inverse.
2. [Running the map backward: reconstruction](linmaps2_reconstruction.md). The three levels, derived and compared.
3. [Encoding maps from decoding models](linmaps3_haufe.md). The Haufe transformation and structure coefficients.
4. [PCA reconstruction](linmaps4_pca.md). Orthonormal bases, tied weights, and the linear autoencoder.
5. [Ridge regression and the dual form](linmaps5_ridge_dual.md). More predictors than observations, minimum-norm solutions, and the row space.
6. [The kernel trick](linmaps6_kernel_trick.md). Kernel ridge regression and its relation to support vector machines.
7. [The logit lens and the tuned lens](linmaps7_logit_lens.md). The same ideas inside a transformer language model.

Each page has the equations and a short example on simulated data, shown side by side in MATLAB and in Python. The MATLAB code is also a downloadable script. The Python code is also a lab notebook that runs in your browser: open the lab listed under the page in the sidebar and click the power icon at the top right. Every identity stated in the text is checked numerically with an `assert` in the code, so the scripts double as tests.

## Notation

The notation follows the [GLM pages](glm1.md) where possible.

| Symbol | Size | Meaning |
|---|---|---|
| $n$, $p$, $q$ | scalars | Number of observations, predictors, outcomes |
| $X$ | $n \times p$ | Predictors (design matrix). Here, columns are mean-centered unless stated |
| $y$, $Y$ | $n \times 1$, $n \times q$ | One outcome, or several outcomes |
| $\hat{\beta}$, $\hat{B}$ | $p \times 1$, $p \times q$ | Estimated coefficients (decoding weights) |
| $\hat{y}$, $\hat{Y}$ | $n \times 1$, $n \times q$ | Fitted values |
| $X^T$ | $p \times n$ | Transpose (written `X'` in MATLAB) |
| $X^+$ | $p \times n$ | Moore–Penrose pseudoinverse (`pinv(X)`) |
| $H$ | $n \times n$ | Hat matrix, the projector onto the column space of $X$ |
| $\text{cov}(X)$ | $p \times p$ | Sample covariance, $X^TX/(n-1)$ for centered $X$ |
| $A$ | $p \times q$ | Encoding patterns (Haufe transformation) |
| $U$, $S$, $V$ | | Singular value decomposition, $X = USV^T$ |
| $\lambda$ | scalar | Ridge penalty |
| $K$ | $n \times n$ | Kernel (Gram) matrix between observations, $XX^T$ for a linear kernel |
| $\alpha$ | $n \times 1$ | Dual coefficients, one per observation |
| $W$ | $n_v \times d$ | Token embedding matrix of a language model |

Two conventions differ from the GLM pages, and both are for convenience:

- **Centering instead of an intercept column.** Subtracting the mean from each column of $X$ and from $y$ gives the same slopes as including a column of ones. It keeps the formulas for covariance simple. Pages 3 and 5 discuss where centering matters.
- **$S$ for singular values**, as in MATLAB's `[U, S, V] = svd(X)` and the [SVD page](svd.ipynb). Covariance is always written $\text{cov}(X)$, never $\Sigma$, to avoid a clash.

## Terms that are easy to confuse

- **Column space and row space.** The column space of $X$ is the set of all combinations of its columns. The columns are vectors with $n$ entries, so the column space is a $p$-dimensional subspace of $\mathbb{R}^n$. Its projector is therefore $n \times n$. The row space lives in $\mathbb{R}^p$ and its projector is $p \times p$.
- **Gram matrix.** Both $X^TX$ and $XX^T$ are Gram matrices. The first holds inner products between predictors, the second between observations.
- **Dual form.** In this series it means the solution of ridge regression written with one coefficient per observation. It is unrelated to "dual regression" in the ICA literature for fMRI.
- **Kernel ridge regression.** Ridge regression written in the dual form, with any kernel. With a linear kernel it is identical to ordinary ridge regression. "Kernel regression" by itself often means Nadaraya–Watson smoothing, which is a different method.
- **Weights and patterns.** Decoding weights ($\hat{B}$, "filters") say how to combine predictors to read out an outcome. Encoding patterns ($A$) say how each predictor changes with the outcome. They are different objects and can look nothing alike.
- **Tied weights.** A model in which the backward map is constrained to be the transpose of the forward map.

## References for the series

- Baldi, P., & Hornik, K. (1989). Neural networks and principal component analysis: Learning from examples without local minima. *Neural Networks, 2*(1), 53–58.
- Belrose, N., Ostrovsky, I., McKinney, L., Furman, Z., Smith, L., Halawi, D., Biderman, S., & Steinhardt, J. (2023). Eliciting latent predictions from transformers with the tuned lens. *arXiv:2303.08112*.
- Chu, C., Ni, Y., Tan, G., Saunders, C. J., & Ashburner, J. (2011). Kernel regression for fMRI pattern prediction. *NeuroImage, 56*(2), 662–673.
- Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine Learning, 20*(3), 273–297.
- Courville, T., & Thompson, B. (2001). Use of structure coefficients in published multiple regression articles: β is not enough. *Educational and Psychological Measurement, 61*(2), 229–248.
- Eckart, C., & Young, G. (1936). The approximation of one matrix by another of lower rank. *Psychometrika, 1*(3), 211–218.
- Hastie, T., Montanari, A., Rosset, S., & Tibshirani, R. J. (2022). Surprises in high-dimensional ridgeless least squares interpolation. *Annals of Statistics, 50*(2), 949–986.
- Hastie, T., & Tibshirani, R. (2004). Efficient quadratic regularization for expression arrays. *Biostatistics, 5*(3), 329–340.
- Haufe, S., Meinecke, F., Görgen, K., Dähne, S., Haynes, J.-D., Blankertz, B., & Bießmann, F. (2014). On the interpretation of weight vectors of linear models in multivariate neuroimaging. *NeuroImage, 87*, 96–110.
- Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. *Technometrics, 12*(1), 55–67.
- Kimeldorf, G., & Wahba, G. (1971). Some results on Tchebycheffian spline functions. *Journal of Mathematical Analysis and Applications, 33*(1), 82–95.
- Kriegeskorte, N., & Douglas, P. K. (2019). Interpreting encoding and decoding models. *Current Opinion in Neurobiology, 55*, 167–179.
- nostalgebraist (2020). Interpreting GPT: the logit lens. *LessWrong*, 31 August 2020. https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens
- Penrose, R. (1955). A generalized inverse for matrices. *Mathematical Proceedings of the Cambridge Philosophical Society, 51*(3), 406–413.
- Press, O., & Wolf, L. (2017). Using the output embedding to improve language models. *Proceedings of EACL 2017, Volume 2: Short Papers*, 157–163.
- Saunders, C., Gammerman, A., & Vovk, V. (1998). Ridge regression learning algorithm in dual variables. *Proceedings of the 15th International Conference on Machine Learning (ICML '98)*, 515–521.
- Schölkopf, B., Herbrich, R., & Smola, A. J. (2001). A generalized representer theorem. *Computational Learning Theory (COLT 2001)*, 416–426.
- Sudre, G., Pomerleau, D., Palatucci, M., Wehbe, L., Fyshe, A., Salmelin, R., & Mitchell, T. (2012). Tracking neural coding of perceptual and semantic features of concrete nouns. *NeuroImage, 62*(1), 451–463.
