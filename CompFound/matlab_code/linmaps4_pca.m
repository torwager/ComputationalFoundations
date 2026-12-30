%% PCA reconstruction
% Code for the page linmaps4_pca.md in Computational Foundations.
% Each section below is one code block from the page, in order.
% Every assert checks an identity stated in the text.

%% Block 1
rng(4);
n = 300;  p = 8;  k = 2;

% Data with two strong latent dimensions plus noise
Z_true = randn(n, k) .* [3 2];
X = Z_true * randn(k, p) + 0.3 * randn(n, p);
X = X - mean(X);

[U, S, V] = svd(X, 'econ');
Vk = V(:, 1:k);

scores = X * Vk;              % encode: n x k
Xhat   = scores * Vk';        % decode with the transpose
P      = Vk * Vk';            % p x p projector onto the principal subspace

assert(norm(Vk' * Vk - eye(k)) < 1e-10)      % orthonormal columns
assert(norm(pinv(Vk) - Vk') < 1e-10)         % transpose = pseudoinverse
assert(norm(P * P - P) < 1e-10)              % idempotent
fprintf('norm(Vk*Vk'' - I) = %.2f  (not the identity: rank %d of %d)\n', ...
    norm(P - eye(p)), rank(P), p);

%% Block 2
s = diag(S);
err_pca = norm(X - Xhat, 'fro')^2;
assert(abs(err_pca - sum(s(k+1:end).^2)) < 1e-6)
fprintf('Variance explained by %d components: %.3f\n', k, 1 - err_pca / norm(X, 'fro')^2);

% Principal directions are eigenvectors of cov(X); eigenvalues are s^2/(n-1)
[Vc, D] = eig(cov(X));
[evals, order] = sort(diag(D), 'descend');
assert(norm(evals - s.^2 / (n - 1)) < 1e-8)
assert(subspace(Vc(:, order(1:k)), Vk) < 1e-6)

% Any other orthonormal basis is a valid projector but reconstructs worse
Qr = orth(randn(p, k));
err_rand = norm(X - X * (Qr * Qr'), 'fro')^2;
fprintf('Reconstruction error: PCA basis %.1f, random orthonormal basis %.1f\n', err_pca, err_rand);

%% Block 3
Bn = Vk * [2 1; 0 0.5];                      % same subspace, columns not orthonormal
P1 = Bn * Bn';                               % level 1: transpose
P2 = Bn * ((Bn' * Bn) \ Bn');                % level 2: with the Gram correction

fprintf('Level 1: norm(P1*P1 - P1) = %.2f  (not a projector)\n', norm(P1 * P1 - P1));
assert(norm(P2 - P) < 1e-10)                 % level 2 recovers the PCA projector

%% Block 4
W  = 0.1 * randn(p, k);                      % small random starting weights
lr = 1e-4;
for it = 1:5000
    E    = X - X * (W * W');                 % reconstruction error
    grad = -2 * (X' * E * W + E' * X * W);   % gradient of norm(E,'fro')^2 w.r.t. W
    W    = W - lr * grad / n;
end

fprintf('Angle between autoencoder and PCA subspaces: %.4f radians\n', subspace(W, Vk));
fprintf('norm(W''W - I) = %.4f  (the learned weights are orthonormal)\n', norm(W' * W - eye(k)));
assert(subspace(W, Vk) < 1e-3)
assert(abs(norm(X - X * (W * W'), 'fro')^2 - err_pca) < 1e-3 * err_pca)
disp('All identities on this page verified.')
