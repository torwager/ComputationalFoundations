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
