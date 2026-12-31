%% The kernel trick
% Code for the page linmaps6_kernel_trick.md in Computational Foundations.
% Each section below is one code block from the page, in order.
% Every assert checks an identity stated in the text.

%% Block 1
rng(6);
n = 30;  p = 200;  m = 10;                   % m = number of new (test) observations

X  = randn(n, p);                            % training data
Xs = randn(m, p);                            % test data ("X star")
y  = X(:, 1) - X(:, 2) + 0.3 * randn(n, 1);
lambda = 2;

K  = X  * X';                                % n x n: training vs training
Ks = Xs * X';                                % m x n: test vs training

alpha  = (K + lambda * eye(n)) \ y;          % fit
yhat   = K  * alpha;                         % fitted values, training data
yhat_s = Ks * alpha;                         % predictions, test data

% Same predictions as primal ridge regression
b = (X' * X + lambda * eye(p)) \ (X' * y);
assert(norm(yhat_s - Xs * b) < 1e-8)
assert(norm(yhat - X * b) < 1e-8)
fprintf('K is %d x %d, K* is %d x %d\n', size(K, 1), size(K, 2), size(Ks, 1), size(Ks, 2));

%% Block 2
x = [1; 2];  z = [3; 1];
phi = @(v) [v(1)^2; sqrt(2) * v(1) * v(2); v(2)^2];    % explicit quadratic features
assert(abs((x' * z)^2 - phi(x)' * phi(z)) < 1e-12)
fprintf('k(x,z) = (x''z)^2 = %g;  <phi(x), phi(z)> = %g\n', (x' * z)^2, phi(x)' * phi(z));

%% Block 3
n  = 60;
x  = sort(6 * rand(n, 1) - 3);               % one predictor
y  = sin(2 * x) + 0.2 * randn(n, 1);         % nonlinear relationship
xs = linspace(-3, 3, 200)';                  % test points

rbf = @(a, b, sigma) exp(-(a - b').^2 / (2 * sigma^2));
sigma = 0.5;  lambda = 0.1;

K      = rbf(x, x, sigma);                   % n x n
Ks     = rbf(xs, x, sigma);                  % m x n
alpha  = (K + lambda * eye(n)) \ y;
f_kern = Ks * alpha;

f_lin  = xs * (x \ y);                       % linear fit, for comparison
truth  = sin(2 * xs);
fprintf('Test MSE against the true function: linear %.3f, Gaussian kernel %.3f\n', ...
    mean((f_lin - truth).^2), mean((f_kern - truth).^2));

figure('Color', 'w');  hold on;
plot(x, y, 'k.', 'MarkerSize', 12);
plot(xs, truth, 'k--', 'LineWidth', 1);
plot(xs, f_lin, 'LineWidth', 2);
plot(xs, f_kern, 'LineWidth', 2);
legend({'Data', 'True function', 'Linear ridge', 'Gaussian kernel ridge'}, ...
    'Location', 'southoutside', 'Orientation', 'horizontal');
xlabel('x');  ylabel('y');  title('Kernel ridge regression');

%% Block 4
rng(7);
n = 100;
Xsvm = [randn(n/2, 2) + 1.5; randn(n/2, 2) - 1.5];     % two classes
lab  = [ones(n/2, 1); -ones(n/2, 1)];

mdl = fitcsvm(Xsvm, lab, 'KernelFunction', 'linear');
sv  = mdl.IsSupportVector;

% The weight vector is a combination of the support vectors only
w = Xsvm(sv, :)' * (mdl.Alpha .* lab(sv));
assert(norm(w - mdl.Beta) < 1e-8)
fprintf('%d of %d observations are support vectors\n', sum(sv), n);
disp('All identities on this page verified.')
