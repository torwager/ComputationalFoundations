%% Running the map backward: reconstruction
% Code for the page linmaps2_reconstruction.md in Computational Foundations.
% Each section below is one code block from the page, in order.
% Every assert checks an identity stated in the text.

%% Block 1
rng(2);
n = 200;  p = 6;  q = 2;

% Correlated predictors with unequal variances
X = randn(n, p) * randn(p);
X = X - mean(X);

B    = randn(p, q);          % arbitrary decoding weights (not orthonormal)
Yhat = X * B;                % model output

% Level 1: transpose
X1 = Yhat * B';

% Level 2: pseudoinverse of the forward map
X2 = Yhat * pinv(B);         % = Yhat * inv(B'*B) * B'

% Level 3: reverse regression (Haufe patterns)
A  = (X' * Yhat) / (Yhat' * Yhat);
X3 = Yhat * A';

relerr = @(Xr) norm(X - Xr, 'fro')^2 / norm(X, 'fro')^2;
fprintf('Reconstruction error (proportion of variance in X not recovered)\n');
fprintf('  Level 1, transpose:          %8.3f\n', relerr(X1));
fprintf('  Level 2, pseudoinverse:      %8.3f\n', relerr(X2));
fprintf('  Level 3, reverse regression: %8.3f\n', relerr(X3));

%% Block 2
% Levels 2 and 3 are consistent with the forward model; level 1 is not
assert(norm(X2 * B - Yhat) < 1e-8)
assert(norm(X3 * B - Yhat) < 1e-8)
fprintf('Level 1 fed back through the model misses Yhat by %.1f\n', norm(X1 * B - Yhat));

% B'A = I
assert(norm(B' * A - eye(q)) < 1e-10)

% The covariance form of A
C = cov(X);
assert(norm(A - C * B / (B' * C * B)) < 1e-8)

% Level 2 has the smaller norm, level 3 the smaller error
assert(norm(X2, 'fro') <= norm(X3, 'fro'))
assert(relerr(X3) <= relerr(X2))

%% Block 3
% (a) Orthonormal weights: level 1 = level 2
Bo = orth(B);                               % same column space, Bo'*Bo = I
Yo = X * Bo;
assert(norm(Yo * Bo' - Yo * pinv(Bo)) < 1e-10)

% (b) Whitened predictors: level 2 = level 3
Xw = X / sqrtm(C);                          % now cov(Xw) = I
assert(norm(cov(Xw) - eye(p)) < 1e-8)
Yw = Xw * B;
Aw = (Xw' * Yw) / (Yw' * Yw);
assert(norm(Aw - B / (B' * B)) < 1e-8)      % Haufe pattern = pseudoinverse map
disp('All identities on this page verified.')
