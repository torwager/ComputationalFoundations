%% The logit lens and the tuned lens
% Code for the page linmaps7_logit_lens.md in Computational Foundations.
% Each section below is one code block from the page, in order.
% Every assert checks an identity stated in the text.

%% Block 1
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

%% Block 2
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

%% Block 3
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

%% Block 4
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
