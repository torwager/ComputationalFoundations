%% Ridge regression and the dual form
% Code for the page linmaps5_ridge_dual.md in Computational Foundations.
% Each section below is one code block from the page, in order.
% Every assert checks an identity stated in the text.

%% Block 1
rng(5);
n = 20;  p = 100;                            % more predictors than observations

X = randn(n, p);
beta_true = zeros(p, 1);
beta_true(1:5) = [3 -2 2 1 -1];
y = X * beta_true + 0.5 * randn(n, 1);

fprintf('rank(X''X) = %d of %d;  rank(XX'') = %d of %d\n', rank(X' * X), p, rank(X * X'), n);

%% Block 2
lambda = 5;

b_primal = (X' * X + lambda * eye(p)) \ (X' * y);      % solve a p x p system

K        = X * X';                                     % n x n Gram matrix
alpha    = (K + lambda * eye(n)) \ y;                  % solve an n x n system
b_dual   = X' * alpha;

assert(norm(b_primal - b_dual) < 1e-8)
fprintf('Largest difference between primal and dual coefficients: %.1e\n', max(abs(b_primal - b_dual)));

%% Block 3
b_mn = X' * ((X * X') \ y);                  % lambda = 0, wide case
assert(norm(b_mn - pinv(X) * y) < 1e-8)      % it is the pseudoinverse solution
assert(norm(X * b_mn - y) < 1e-8)            % it fits the training data exactly

% Another exact solution: add anything from the null space of X
N       = null(X);                           % p x (p - n) basis for the null space
b_other = b_mn + N * randn(p - n, 1);
assert(norm(X * b_other - y) < 1e-8)         % fits just as well...
fprintf('norm of minimum-norm solution: %.2f;  of the other solution: %.2f\n', norm(b_mn), norm(b_other));

%% Block 4
P_col = X * pinv(X);                         % n x n
P_row = X' * ((X * X') \ X);                 % p x p

assert(norm(P_col - eye(n)) < 1e-8)          % column-space projector is the identity
assert(norm(P_row * P_row - P_row) < 1e-8)   % row-space projector is a real projector
fprintf('Row-space projector: %d x %d, rank %d\n', size(P_row, 1), size(P_row, 2), rank(P_row));

assert(norm(P_row * b_mn - b_mn) < 1e-8)     % b_mn lies entirely in the row space
fprintf('Part of b_other outside the row space: norm %.2f\n', norm(b_other - P_row * b_other));

% For comparison, a tall matrix: the roles swap
Xt = randn(100, 20);
assert(norm(pinv(Xt) * Xt - eye(20)) < 1e-8)                  % row-space projector = I
fprintf('Tall case: hat matrix is %d x %d with rank %d\n', 100, 100, rank(Xt * pinv(Xt)));

%% Block 5
[U, S, V] = svd(X, 'econ');
s = diag(S);
b_svd = V * ((s ./ (s.^2 + lambda)) .* (U' * y));
assert(norm(b_svd - b_primal) < 1e-8)

cosine = @(a, b) (a' * b) / (norm(a) * norm(b));
ridge  = @(lam) X' * ((K + lam * eye(n)) \ y);

fprintf('\n  lambda     cos(ridge, pinv)   cos(ridge, transpose)\n');
for lam = [1e-6 1 10 100 1e4 1e8]
    fprintf('  %-9.0e  %8.4f           %8.4f\n', lam, cosine(ridge(lam), b_mn), cosine(ridge(lam), X' * y));
end
disp('All identities on this page verified.')
