%% Regression as projection
% Code for the page linmaps1_projection.md in Computational Foundations.
% Each section below is one code block from the page, in order.
% Every assert checks an identity stated in the text.

%% Block 1
rng(1);
n = 50;  p = 3;

% Three correlated predictors, mean-centered
X = randn(n, p) * [1 0.6 0; 0 1 0.4; 0 0 1];
X = X - mean(X);
y = X * [2; -1; 0.5] + randn(n, 1);
y = y - mean(y);

G_small = X' * X;      % p x p: inner products between predictors
G_big   = X * X';      % n x n: inner products between observations

fprintf('rank(X''X) = %d of %d\n', rank(G_small), p);
fprintf('rank(XX'') = %d of %d\n', rank(G_big), n);

% Same nonzero eigenvalues
ev_small = sort(eig(G_small), 'descend');
ev_big   = sort(eig(G_big), 'descend');
assert(norm(ev_small - ev_big(1:p)) < 1e-8)

%% Block 2
bhat = (X' * X) \ (X' * y);       % same result as inv(X'*X) * X' * y
H    = X * ((X' * X) \ X');       % hat matrix
yhat = H * y;
e    = y - yhat;

assert(norm(yhat - X * bhat) < 1e-10)   % two routes to the fitted values
assert(norm(H * H - H) < 1e-10)         % idempotent
assert(norm(H - H') < 1e-10)            % symmetric
assert(norm(X' * e) < 1e-10)            % residuals orthogonal to predictors

fprintf('H is %d x %d, rank %d, trace %.2f\n', size(H, 1), size(H, 2), rank(H), trace(H));

%% Block 3
b_transpose = X' * y;             % "level 1": transpose in place of the inverse
disp(table(bhat, b_transpose, 'VariableNames', {'OLS', 'Transpose'}))

T = X * X';                       % candidate projector built from the transpose
fprintf('norm(T*T - T) = %.1f  (zero for a true projector)\n', norm(T * T - T));
assert(norm((eye(n) - H) * T * y) < 1e-8)    % T*y does land in the column space

% Orthonormalize the predictors: now the transpose IS the (pseudo)inverse
[Q, ~] = qr(X, 0);                % Q has the same column space as X, and Q'Q = I
assert(norm(Q' * Q - eye(p)) < 1e-10)
assert(norm(Q * Q' - H) < 1e-10)                         % QQ' is the hat matrix
assert(norm(Q' * y - (Q' * Q) \ (Q' * y)) < 1e-10)       % OLS on Q is just Q'y

%% Block 4
Xplus = pinv(X);
assert(norm(Xplus - (X' * X) \ X') < 1e-10)
assert(norm(Xplus * X - eye(p)) < 1e-10)     % left inverse
assert(norm(X * Xplus - H) < 1e-10)          % but X * pinv(X) is H, not I

[U, S, V] = svd(X, 'econ');
assert(norm(X' - V * S * U') < 1e-10)        % transpose: multiply by s
assert(norm(Xplus - V * (S \ U')) < 1e-10)   % pseudoinverse: divide by s
assert(norm(H - U * U') < 1e-10)             % hat matrix: singular values all 1
disp('All identities on this page verified.')
