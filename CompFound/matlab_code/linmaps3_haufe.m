%% Encoding maps from decoding models: the Haufe transformation
% Code for the page linmaps3_haufe.md in Computational Foundations.
% Each section below is one code block from the page, in order.
% Every assert checks an identity stated in the text.

%% Block 1
rng(3);
n = 500;
s = randn(n, 1);                            % signal we want to decode
d = randn(n, 1);                            % distractor, unrelated to the signal

X = [s + d,  d] + 0.05 * randn(n, 2);       % channel 1: signal + distractor
                                            % channel 2: distractor only
y = s + 0.1 * randn(n, 1);

X = X + [10 20];                            % give the data nonzero means,
y = y + 5;                                  % as real data would have

% Decoding model with an intercept
b    = [ones(n, 1) X] \ y;
bhat = b(2:end);
yhat = [ones(n, 1) X] * b;
fprintf('Decoding weights:  channel 1 = %5.2f, channel 2 = %5.2f\n', bhat);

%% Block 2
% Haufe pattern: regress each channel on the centered fitted values
yc = yhat - mean(yhat);
A  = (X' * yc) / (yc' * yc);
fprintf('Encoding pattern:  channel 1 = %5.2f, channel 2 = %5.2f\n', A);

%% Block 3
figure('Color', 'w');
bar([bhat A]);
set(gca, 'XTickLabel', {'Channel 1 (signal + distractor)', 'Channel 2 (distractor only)'});
legend({'Decoding weight', 'Encoding pattern (Haufe)'}, 'Location', 'southwest');
ylabel('Value');  title('Weights are not patterns');

%% Block 4
% Covariance form (Haufe et al., 2014)
C = cov(X);
assert(norm(A - C * bhat / (bhat' * C * bhat)) < 1e-8)

% One predictor at a time: slope of x_j regressed on yhat
A_uni = zeros(2, 1);
for j = 1:2
    c = cov(X(:, j), yhat);
    A_uni(j) = c(1, 2) / c(2, 2);
end
assert(norm(A - A_uni) < 1e-8)

% Pseudoinverse form
assert(norm(A - (pinv(yc) * X)') < 1e-8)

% Forgetting to center gives a different (wrong) answer
A_origin = (X' * yhat) / (yhat' * yhat);
fprintf('Without centering: channel 1 = %5.2f, channel 2 = %5.2f\n', A_origin);

% Reconstruction: add the means of X back
Xhat = mean(X) + yc * A';
fprintf('Variance in X explained by the reconstruction: %.2f\n', ...
    1 - norm(X - Xhat, 'fro')^2 / norm(X - mean(X), 'fro')^2);

%% Block 5
Xc = X - mean(X);

% For OLS, X'yhat = X'y (after centering), so the pattern is proportional
% to the univariate covariance between each channel and y
assert(norm(Xc' * yc - Xc' * (y - mean(y))) < 1e-6)

% Structure coefficients: corr(x_j, yhat)
R   = corrcoef([X yhat y]);
r_s = R(1:2, 3);
assert(norm(r_s - A .* std(yhat) ./ std(X)') < 1e-8)   % pattern in standardized units
assert(norm(r_s - R(1:2, 4) / R(3, 4)) < 1e-8)         % = corr(x_j, y) / multiple R
fprintf('Structure coefficients: channel 1 = %5.2f, channel 2 = %5.2f\n', r_s);

%% Block 6
Y2 = [s, d] + 0.1 * randn(n, 2);            % two outcomes: decode signal and distractor
Y2 = Y2 - mean(Y2);
B2 = Xc \ Y2;                               % p x q decoding weights
Yh = Xc * B2;
A2 = (Xc' * Yh) / (Yh' * Yh);               % p x q patterns
assert(norm(A2 - C * B2 / (B2' * C * B2)) < 1e-8)
disp('Weights (rows = channels, columns = outcomes):');   disp(B2)
disp('Patterns:');                                        disp(A2)
disp('All identities on this page verified.')
