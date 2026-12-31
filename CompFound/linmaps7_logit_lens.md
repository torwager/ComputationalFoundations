# The logit lens and the tuned lens

Large language models turn words into vectors, transform those vectors through many layers, and turn the final vector back into a word. The first and last steps are linear maps of exactly the kind studied in this series. This page uses the earlier results to explain a popular interpretability method, the *logit lens*, and its refinement, the *tuned lens*.

The correspondence with regression drawn here is a teaching analogy. It is not how the original sources present these methods.

:::{admonition} Ways to run this page's code
:class: seealso
- **In your browser, nothing to install:** open the [Python lab for this page](labs/linmaps7_logit_lens_python.ipynb) and click the **⏻ power icon** at the top right. Run the cells from top to bottom.
- **In the cloud:** [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/torwager/ComputationalFoundations/blob/main/CompFound/labs/linmaps7_logit_lens_python.ipynb) · [![Open in MATLAB Online](https://www.mathworks.com/images/responsive/global/open-in-matlab-online.svg)](https://matlab.mathworks.com/open/github/v1?repo=torwager/ComputationalFoundations&file=CompFound/matlab_code/linmaps7_logit_lens.m) (MATLAB Online needs a MathWorks account)
- The **MATLAB** and **Python** tabs below show the same steps. They are static previews: the code runs in the lab or in MATLAB. The two languages draw different random numbers, so their printed values differ a little.
:::

## Embedding and unembedding

A model such as GPT-2 has a vocabulary of $n_v$ tokens (about 50,000) and represents each one as a vector of $d$ numbers ($d = 768$ in the smallest GPT-2 and 1,600 in the largest). The **embedding matrix** $W$ is $n_v \times d$. Row $i$ is the vector for token $i$.

**Embedding (tokens to vectors).** Write a token as a one-hot vector $x$ of length $n_v$. Its embedding is

$$h_0 = W^Tx \qquad (d \times 1)$$

which simply picks out one row of $W$. (The model also adds a vector encoding the token's position.)

**Layers.** The model passes this vector through $L$ layers, each of which adds something to it. The running vector $h_\ell$ after layer $\ell$ is often called the *residual stream*.

**Unembedding (vectors to tokens).** At the end, the final vector is mapped to one score, or *logit*, per token:

$$\text{logits} = W\,h_L \qquad (n_v \times 1)$$

A softmax turns the logits into probabilities for the next token, $P(i) = e^{\text{logit}_i} / \sum_j e^{\text{logit}_j}$. (GPT-2 applies a final normalization step to $h_L$ before unembedding.)

GPT-2 uses the **same matrix** $W$ for both steps. The unembedding is the transpose of the embedding. This is called **weight tying** (Press & Wolf, 2017). It is a design choice that saves parameters and tends to improve performance. It is not a claim that one map inverts the other.

The logit for token $i$ is the inner product of $h_L$ with row $i$ of $W$. Unembedding scores each token by how well its embedding aligns with the hidden state.

## The correspondence with regression

| Language model | Regression | Size |
|---|---|---|
| Tokens | Observations | $n_v \leftrightarrow n$ |
| Embedding dimensions | Predictors | $d \leftrightarrow p$ |
| $W$ | $X$ | tall: $n_v \gg d$ |
| Embedding, $W^Tx$ | $X^Ty$: observation space to coefficient space | |
| Unembedding, $Wh$ | $X\beta$: coefficient space to observation space | |
| Round trip, $WW^T$ | $XX^T$: the hat matrix without $(X^TX)^{-1}$ | $n_v \times n_v$, rank $d$ |
| $W^TW$ | $X^TX$: the Gram matrix of the predictors | $d \times d$ |

In the terms of this series, the model's backward map is **level 1**: the plain transpose. Two things follow from the [projection page](linmaps1_projection.md).

- **$W$ has no inverse.** It is $n_v \times d$ with $n_v \gg d$. The round trip $WW^T$ has rank $d$ and can never be the identity. Fifty thousand dimensions cannot pass through 768 and all be recovered.
- **The transpose would be the pseudoinverse only if $W^TW = I$.** Nothing in training enforces that, and learned embeddings do not satisfy it.

## Why the transpose works anyway

The output step does not need to recover a one-hot vector. It needs the *largest* logit to belong to the right token. For embedding followed immediately by unembedding to return the original token, it is enough that each row of $W$ has a larger inner product with itself than with any other row:

$$w_i^Tw_i > w_j^Tw_i \quad \text{for all } j \neq i$$

This is far weaker than orthogonality. It holds when the embeddings have similar lengths and no two point in nearly the same direction. In high dimensions that is easy to arrange. Random vectors in $d$ dimensions have cosine similarity of order $1/\sqrt{d}$, so many more than $d$ vectors can be nearly orthogonal to one another, even though at most $d$ can be exactly orthogonal.

When the embeddings have very unequal lengths or share a strong common direction, transpose decoding degrades, and the level 2 and level 3 corrections from the [reconstruction page](linmaps2_reconstruction.md) help. The simulation below shows this.

## The logit lens

The model applies the unembedding only to the final layer. The **logit lens** (nostalgebraist, 2020) applies it to every layer:

$$\text{logits}_\ell = W\,h_\ell \qquad \ell = 0, 1, \dots, L$$

This asks, at each layer: *if the model stopped here and went straight to the output, what would it predict?*

The observation in the original post was that these intermediate predictions are sensible and converge gradually toward the final output, often well before the last layer. The post also found that after even the first layer, the decoded distribution no longer resembles the input token. The picture it suggests is that the model forms an early guess about the *next* token and refines it layer by layer.

The logit lens is not trying to invert the embedding. It reuses the model's own output map at places where the model never applies it. That is a level 1 operation, and it inherits the weakness of level 1: it assumes every layer represents information in the same basis as the final layer.

## The tuned lens

That assumption can fail. A layer may carry the information needed to predict the output, but in a rotated, shifted, or rescaled form relative to the final layer. The logit lens then reads out noise even though the information is present. Belrose et al. (2023) describe the logit lens as useful but often brittle for this reason.

The **tuned lens** adds a learned correction. For each layer it trains an affine map, called a *translator*, that converts that layer's hidden state into the final layer's basis before unembedding:

$$\text{logits}_\ell = W\,(A_\ell h_\ell + b_\ell)$$

The language model itself is frozen. Only $A_\ell$ ($d \times d$) and $b_\ell$ ($d \times 1$) are trained, so that the lens output at layer $\ell$ matches the model's actual final output distribution as closely as possible. The logit lens is the special case $A_\ell = I$, $b_\ell = 0$.

In the terms of this series, the tuned lens moves up the hierarchy. The logit lens uses a fixed backward map and assumes it fits everywhere. The tuned lens estimates a correction from data, in the same spirit as the Gram and covariance corrections that turn the transpose into the pseudoinverse and then into reverse regression.

## Worked example 1: transpose decoding without orthogonality

A toy vocabulary of 500 tokens embedded in 32 dimensions.

::::{tab-set}
:::{tab-item} MATLAB
:sync: matlab
```matlab
rng(8);
nv = 500;  d = 32;                           % 500 tokens, 32 embedding dimensions
W  = randn(nv, d) / sqrt(d);                 % row i is the embedding of token i

softmax = @(Z) exp(Z - max(Z, [], 2)) ./ sum(exp(Z - max(Z, [], 2)), 2);

% Embed one token and unembed it with the transpose
token = 42;
x = zeros(nv, 1);  x(token) = 1;             % one-hot vector
h = W' * x;                                  % embed: picks out row 42 of W
logits = W * h;                              % unembed: one score per token
[~, decoded] = max(logits);
prob = softmax(logits');                     % probabilities over the vocabulary
fprintf('Token %d decodes to token %d (probability %.3f; chance is %.3f)\n', ...
    token, decoded, prob(decoded), 1 / nv);

% The round trip is nowhere near the identity...
RT = W * W';                                 % nv x nv
fprintf('Round trip W*W'' is %d x %d with rank %d\n', nv, nv, rank(RT));
fprintf('Its largest eigenvalue is %.1f (a projector would have 1)\n', max(eig(RT)));

% ...yet every token decodes to itself
[~, dec] = max(RT, [], 2);
fprintf('Proportion of tokens that decode to themselves: %.3f\n', mean(dec == (1:nv)'));
assert(all(dec == (1:nv)'))
```

Output:

```text
Token 42 decodes to token 42 (probability 0.005; chance is 0.002)
Round trip W*W' is 500 x 500 with rank 32
Its largest eigenvalue is 22.5 (a projector would have 1)
Proportion of tokens that decode to themselves: 1.000
```
:::
:::{tab-item} Python
:sync: python
```python
import numpy as np
import matplotlib.pyplot as plt
from numpy.linalg import pinv, lstsq, eigvalsh, matrix_rank
from scipy.linalg import expm

rng = np.random.default_rng(18)
nv, d = 500, 32                              # 500 tokens, 32 embedding dimensions
W  = rng.standard_normal((nv, d)) / np.sqrt(d)   # row i is the embedding of token i

def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    return np.exp(z) / np.exp(z).sum(axis=-1, keepdims=True)

# Embed one token and unembed it with the transpose
token = 42
x = np.zeros(nv)
x[token] = 1                                 # one-hot vector
h = W.T @ x                                  # embed: picks out row 42 of W
logits = W @ h                               # unembed: one score per token
decoded = np.argmax(logits)
prob = softmax(logits)                       # probabilities over the vocabulary
print(f"Token {token} decodes to token {decoded} (probability {prob[decoded]:.3f}; chance is {1 / nv:.3f})")

# The round trip is nowhere near the identity...
RT = W @ W.T                                 # nv x nv
print(f"Round trip W@W' is {nv} x {nv} with rank {matrix_rank(RT)}")
print(f"Its largest eigenvalue is {eigvalsh(RT).max():.1f} (a projector would have 1)")

# ...yet every token decodes to itself
dec = np.argmax(RT, axis=1)
print(f"Proportion of tokens that decode to themselves: {np.mean(dec == np.arange(nv)):.3f}")
assert np.all(dec == np.arange(nv))
```

Output:

```text
Token 42 decodes to token 42 (probability 0.005; chance is 0.002)
Round trip W@W' is 500 x 500 with rank 32
Its largest eigenvalue is 24.8 (a projector would have 1)
Proportion of tokens that decode to themselves: 1.000
```
:::
::::

All 500 tokens survive a trip through 32 dimensions, because decoding needs only the largest logit to be correct. (This is typical but not guaranteed: with some random draws, one or two tokens whose embeddings happen to be unusually short lose to a longer neighbor.) The winning probability is small here because these toy embeddings are short, so the logits differ only slightly. The ranking is what matters. Multiplying the hidden state by a constant would sharpen the probabilities without changing the winner.

## Worked example 2: the three levels of unembedding

Now make the embeddings less well behaved, with unequal scales across dimensions and a shared common component, and decode noisy hidden states.

::::{tab-set}
:::{tab-item} MATLAB
:sync: matlab
```matlab
scales = linspace(3, 0.3, d);                            % unequal variance across dimensions
common = 1.5 * randn(1, d) / sqrt(d);                    % a direction shared by all tokens
Wa = randn(nv, d) .* scales / sqrt(d) + common;

fprintf('\n  noise   transpose   pseudoinverse   regression\n');
for noise = [0 0.3 0.6 1.0]
    Hn = Wa + noise * randn(nv, d) / sqrt(d);            % one noisy hidden state per token

    % Level 1: transpose (what the model and the logit lens do)
    [~, d1] = max(Hn * Wa', [], 2);

    % Level 2: pseudoinverse of the embedding map
    [~, d2] = max(Hn * pinv(Wa), [], 2);

    % Level 3: regress one-hot token identity on hidden states from training data
    reps = 20;
    Htr  = repmat(Wa, reps, 1) + noise * randn(reps * nv, d) / sqrt(d);
    Ytr  = repmat(eye(nv), reps, 1);
    Bdec = [ones(reps * nv, 1) Htr] \ Ytr;               % (d+1) x nv decoder
    [~, d3] = max([ones(nv, 1) Hn] * Bdec, [], 2);

    acc = @(dd) mean(dd == (1:nv)');
    fprintf('  %4.1f    %6.3f      %6.3f          %6.3f\n', noise, acc(d1), acc(d2), acc(d3));
end
```

Output:

```text
  noise   transpose   pseudoinverse   regression
   0.0     0.778       1.000           1.000
   0.3     0.778       0.996           0.998
   0.6     0.750       0.970           0.994
   1.0     0.676       0.766           0.950
```
:::
:::{tab-item} Python
:sync: python
```python
scales = np.linspace(3, 0.3, d)                          # unequal variance across dimensions
common = 1.5 * rng.standard_normal(d) / np.sqrt(d)       # a direction shared by all tokens
Wa = rng.standard_normal((nv, d)) * scales / np.sqrt(d) + common

def acc(dd):
    return np.mean(dd == np.arange(nv))

print("\n  noise   transpose   pseudoinverse   regression")
for noise in [0, 0.3, 0.6, 1.0]:
    Hn = Wa + noise * rng.standard_normal((nv, d)) / np.sqrt(d)   # one noisy hidden state per token

    # Level 1: transpose (what the model and the logit lens do)
    d1 = np.argmax(Hn @ Wa.T, axis=1)

    # Level 2: pseudoinverse of the embedding map
    d2 = np.argmax(Hn @ pinv(Wa), axis=1)

    # Level 3: regress one-hot token identity on hidden states from training data
    reps = 20
    Htr  = np.tile(Wa, (reps, 1)) + noise * rng.standard_normal((reps * nv, d)) / np.sqrt(d)
    Ytr  = np.tile(np.eye(nv), (reps, 1))
    Bdec = lstsq(np.column_stack([np.ones(reps * nv), Htr]), Ytr, rcond=None)[0]   # (d+1) x nv decoder
    d3   = np.argmax(np.column_stack([np.ones(nv), Hn]) @ Bdec, axis=1)

    print(f"  {noise:4.1f}    {acc(d1):6.3f}      {acc(d2):6.3f}          {acc(d3):6.3f}")
```

Output:

```text
  noise   transpose   pseudoinverse   regression
   0.0     0.866       1.000           1.000
   0.3     0.842       0.998           1.000
   0.6     0.828       0.968           0.992
   1.0     0.782       0.786           0.948
```
:::
::::

With poorly conditioned embeddings the transpose makes errors even without noise, because tokens with long embedding vectors win too often. The pseudoinverse removes that bias. The data-driven decoder is the most robust to noise, because it uses the statistics of the hidden states.

## Worked example 3: a toy logit lens and tuned lens

This simulation builds a stand-in for a network's hidden states. It is not a language model. At each of six layers, the hidden state is a mixture of the input token's embedding and the output token's embedding, with the output gaining weight in later layers. Earlier layers are also rotated and shifted relative to the final layer, to imitate a change of basis.

::::{tab-set}
:::{tab-item} MATLAB
:sync: matlab
```matlab
rng(9);
nv = 200;  d = 24;  L = 6;  ns = 2000;       % ns = number of simulated sequences
W  = randn(nv, d) / sqrt(d);

t_in  = randi(nv, ns, 1);                    % input token for each sequence
t_out = randi(nv, ns, 1);                    % token the "model" will output

G = randn(d);  G = (G - G') / 2;             % generator for a rotation
mix = linspace(0.15, 1, L);                  % how much of the output is present by layer

H = cell(L, 1);
for l = 1:L
    R    = expm(1.2 * (1 - l / L) * G);      % rotation; the identity at the final layer
    Hl   = 4 * (mix(l) * W(t_out, :) + (1 - mix(l)) * W(t_in, :));
    H{l} = Hl * R' + 0.3 * randn(ns, d) / sqrt(d) + 0.5 * (1 - l / L);
end

[~, final_pred] = max(H{L} * W', [], 2);     % the model's actual output
```
:::
:::{tab-item} Python
:sync: python
```python
rng = np.random.default_rng(9)
nv, d, L, ns = 200, 24, 6, 2000              # ns = number of simulated sequences
W  = rng.standard_normal((nv, d)) / np.sqrt(d)

t_in  = rng.integers(nv, size=ns)            # input token for each sequence
t_out = rng.integers(nv, size=ns)            # token the "model" will output

G = rng.standard_normal((d, d))
G = (G - G.T) / 2                            # generator for a rotation
mix = np.linspace(0.15, 1, L)                # how much of the output is present by layer

H = []
for l in range(1, L + 1):
    R  = expm(1.2 * (1 - l / L) * G)         # rotation; the identity at the final layer
    Hl = 4 * (mix[l - 1] * W[t_out] + (1 - mix[l - 1]) * W[t_in])
    H.append(Hl @ R.T + 0.3 * rng.standard_normal((ns, d)) / np.sqrt(d) + 0.5 * (1 - l / L))

final_pred = np.argmax(H[-1] @ W.T, axis=1)  # the model's actual output
```
:::
::::

The logit lens unembeds each layer directly. The tuned lens first applies an affine translator. Here the translator is fit by least squares to predict the final-layer hidden state. This is a simplification: the real tuned lens trains its translators to match the final output distribution.

::::{tab-set}
:::{tab-item} MATLAB
:sync: matlab
```matlab
train = 1:1000;  test = 1001:2000;
acc_logit = zeros(L, 1);  acc_tuned = zeros(L, 1);

for l = 1:L
    % Logit lens: unembed layer l directly
    [~, pred_logit] = max(H{l}(test, :) * W', [], 2);

    % Tuned lens: affine translator into the final layer's basis, then unembed
    T  = [ones(numel(train), 1) H{l}(train, :)] \ H{L}(train, :);    % (d+1) x d
    Ht = [ones(numel(test), 1) H{l}(test, :)] * T;
    [~, pred_tuned] = max(Ht * W', [], 2);

    acc_logit(l) = mean(pred_logit == final_pred(test));
    acc_tuned(l) = mean(pred_tuned == final_pred(test));
end

disp(table((1:L)', acc_logit, acc_tuned, 'VariableNames', {'Layer', 'LogitLens', 'TunedLens'}))

figure('Color', 'w');
plot(1:L, acc_logit, 'o-', 1:L, acc_tuned, 's-', 'LineWidth', 2);
xlabel('Layer');  ylabel('Agreement with final output');
legend({'Logit lens', 'Tuned lens (least-squares translator)'}, 'Location', 'northwest');
title('Toy example: decoding intermediate layers');

assert(acc_logit(L) == 1)                        % at the final layer the lens is the model
assert(all(acc_tuned(1:L-1) >= acc_logit(1:L-1)))
disp('All checks on this page passed.')
```

Output:

```text
    Layer    LogitLens    TunedLens
    _____    _________    _________

      1        0.003        0.011
      2        0.001        0.059
      3        0.004        0.434
      4        0.051        0.924
      5        0.901        0.996
      6            1            1

All checks on this page passed.
```
:::
:::{tab-item} Python
:sync: python
```python
train = np.arange(1000)
test  = np.arange(1000, 2000)
acc_logit = np.zeros(L)
acc_tuned = np.zeros(L)

for l in range(L):
    # Logit lens: unembed layer l directly
    pred_logit = np.argmax(H[l][test] @ W.T, axis=1)

    # Tuned lens: affine translator into the final layer's basis, then unembed
    T  = lstsq(np.column_stack([np.ones(len(train)), H[l][train]]), H[-1][train], rcond=None)[0]   # (d+1) x d
    Ht = np.column_stack([np.ones(len(test)), H[l][test]]) @ T
    pred_tuned = np.argmax(Ht @ W.T, axis=1)

    acc_logit[l] = np.mean(pred_logit == final_pred[test])
    acc_tuned[l] = np.mean(pred_tuned == final_pred[test])

print("Layer   LogitLens   TunedLens")
for l in range(L):
    print(f"{l + 1:5d}   {acc_logit[l]:9.3f}   {acc_tuned[l]:9.3f}")

layers = np.arange(1, L + 1)
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(layers, acc_logit, "o-", lw=2, label="Logit lens")
ax.plot(layers, acc_tuned, "s-", lw=2, label="Tuned lens (least-squares translator)")
ax.set_xlabel("Layer")
ax.set_ylabel("Agreement with final output")
ax.set_title("Toy example: decoding intermediate layers")
ax.legend(loc="upper left")
plt.tight_layout()
plt.show()

assert acc_logit[-1] == 1                        # at the final layer the lens is the model
assert np.all(acc_tuned[:-1] >= acc_logit[:-1])
print("All checks on this page passed.")
```

Output:

```text
Layer   LogitLens   TunedLens
    1       0.004       0.008
    2       0.001       0.032
    3       0.003       0.428
    4       0.057       0.916
    5       0.933       0.998
    6       1.000       1.000
All checks on this page passed.
```
:::
::::

![Toy logit lens and tuned lens: agreement with the final output by layer](images/linmaps7_fig1.png)

In the middle layers the output token is already partly present, but in a rotated basis. The logit lens misses it. The translator finds it. In the first layer there is little to find, and neither method does well. A lens can only reveal information that is linearly present.

## Cautions

- **The model predicts the next token.** It is not trained to reproduce its input, so even the full network is not attempting a round trip.
- **Real models have extra steps.** GPT-2 adds position vectors at the input and normalizes the final hidden state before unembedding. Lenses applied to real models include that normalization.
- **Agreement with the output is not understanding.** A lens shows what can be decoded linearly at a layer. It does not show that the model uses that information in the way the lens suggests. This is the same distinction as between a decoding weight map and an encoding pattern on the [Haufe page](linmaps3_haufe.md).
- **The simulation is a cartoon.** It illustrates why a change of basis defeats the logit lens. It makes no claim about what real networks compute.

## Summary

- A language model embeds with $W^T$ and unembeds with $W$. This is weight tying, and it is level 1 of the hierarchy: the transpose in place of an inverse.
- It works because the output needs only the largest logit to be right, and nearly orthogonal embeddings are enough for that.
- The logit lens applies the unembedding to intermediate layers. The tuned lens adds a learned affine correction per layer, which accounts for changes of basis between layers.

## Activity

1. In example 1, reduce `d` until tokens start to decode incorrectly. How does the critical dimension depend on `nv`?
2. In example 3, set the rotation strength (the `1.2`) to zero. What happens to the gap between the two lenses, and why?
3. In example 3, replace the transpose unembedding `W'` with `pinv(W)` for both lenses. Does it change the results? Explain using $W^TW$.

Code for this page: MATLAB script [linmaps7_logit_lens.m](matlab_code/linmaps7_logit_lens.m) · Python lab [linmaps7_logit_lens_python.ipynb](labs/linmaps7_logit_lens_python.ipynb)

## References

- Belrose, N., Ostrovsky, I., McKinney, L., Furman, Z., Smith, L., Halawi, D., Biderman, S., & Steinhardt, J. (2023). Eliciting latent predictions from transformers with the tuned lens. *arXiv:2303.08112*.
- nostalgebraist (2020). Interpreting GPT: the logit lens. *LessWrong*, 31 August 2020. https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens
- Press, O., & Wolf, L. (2017). Using the output embedding to improve language models. *Proceedings of EACL 2017, Volume 2: Short Papers*, 157–163.
