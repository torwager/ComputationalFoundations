function T = sim_power_surface_mixedfx_vs_twostage(iter, outfile, Rs, rhos, m)
% Power of a mixed model compared with two-stage summary statistics, as a function of
% (1) how much participants differ in the precision of their within-person estimates, and
% (2) the between-person variance relative to the within-person sampling variance.
%
% T = sim_power_surface_mixedfx_vs_twostage(iter, outfile, Rs, rhos, m)
%
% Model: y_ij = (b0 + u0_i) + (b1 + u1_i) * x_ij + e_ij, with x a two-condition predictor
% coded -0.5 / +0.5. The slope estimated for participant i has variance tau2 + v_i, where
% tau2 is the between-person slope variance and v_i = 4 * s2_i / n_i is the within-person
% sampling variance.
%
% Inputs (all optional):
%   iter     datasets per cell, for each of the null and the alternative (default 2000)
%   outfile  name of a .png file for the figure ('' for no figure)
%   Rs       ratios of the largest to the smallest v_i (default [1 2 4 8 16 32])
%   rhos     values of tau2 / mean(v_i) (default [0 1/8 1/4 1/2 1 2 4])
%   m        number of participants (default 20)
%
% The effect size is fixed: b1 / sqrt(tau2 + mean(v_i)) is the value that gives the
% two-stage test 80% power (0.66 with 20 participants).
%
% Methods compared on the same datasets:
%   ols  two-stage summary statistics (one-sample t-test on the per-person slopes)
%   lme  mixed model, fitlme with REML and Satterthwaite degrees of freedom
%   cur  two-stage with precision weights, as in CANlab glmfit_multilevel(..., 'weighted')
%   nk   the same weights, with n - k error degrees of freedom
% Precision is made unequal in two ways: unequal numbers of observations ('n'), and
% unequal residual variances ('s2').
%
% Output T has one [R x rho x 2] array per quantity (third dimension: 'n', 's2'):
%   lme, cur, nk   power minus two-stage power, in percentage points
%   bound          the same for optimal weights with known variances (analytic)
%   fpr_*, pow_ols false positive rates and two-stage power
%
% Requires the Statistics and Machine Learning Toolbox, and CANlab Core Tools on the
% path (for RB_empirical_bayes_params). Uses parfor if the Parallel Computing Toolbox
% is available. With the defaults it fits about 300,000 mixed models (20 minutes on
% 12 workers).
%
% Example (a quick, noisy run):
%   T = sim_power_surface_mixedfx_vs_twostage(200, 'power_surface.png', [1 8 32], [0 0.5 2]);

if nargin < 1 || isempty(iter), iter = 2000; end
if nargin < 2, outfile = ''; end
if nargin < 3 || isempty(Rs), Rs = [1 2 4 8 16 32]; end
if nargin < 4 || isempty(rhos), rhos = [0 0.125 0.25 0.5 1 2 4]; end
if nargin < 5 || isempty(m), m = 20; end

types = {'n', 's2'}; nR = numel(Rs); nr = numel(rhos);
cells = {}; idx = [];
for t = 1:2
    for a = 1:nR
        for b = 1:nr
            if Rs(a) == 1 && t == 2, continue, end        % identical to the 'n' design
            cells{end + 1} = surface_design(types{t}, Rs(a), rhos(b), m); %#ok<AGROW>
            idx(end + 1, :) = [a b t]; %#ok<AGROW>
        end
    end
end
res = cell(size(cells));
parfor c = 1:numel(cells)
    res{c} = surface_cell(cells{c}, iter, 1000 + c);
end

[bound, lme, cur, nk, fpr_ols, fpr_lme, fpr_cur, fpr_nk, pow_ols, se_lme] = deal(nan(nR, nr, 2));
for c = 1:numel(res)
    R = res{c}; a = idx(c, 1); b = idx(c, 2); tt = idx(c, 3);
    if Rs(a) == 1, tt = [1 2]; end
    bound(a, b, tt) = 100 * (R.pow_opt_theory - R.pow_equal_theory);
    lme(a, b, tt) = 100 * (R.power(2) - R.power(1)); cur(a, b, tt) = 100 * (R.power(3) - R.power(1)); nk(a, b, tt) = 100 * (R.power(4) - R.power(1));
    fpr_ols(a, b, tt) = R.fpr(1); fpr_lme(a, b, tt) = R.fpr(2); fpr_cur(a, b, tt) = R.fpr(3); fpr_nk(a, b, tt) = R.fpr(4);
    pow_ols(a, b, tt) = R.power(1); se_lme(a, b, tt) = 100 * R.dpow_lme_se;
end
T = struct('Rs', Rs, 'rhos', rhos, 'm', m, 'iter', iter, 'bound', bound, 'lme', lme, 'cur', cur, 'nk', nk, ...
    'fpr_ols', fpr_ols, 'fpr_lme', fpr_lme, 'fpr_cur', fpr_cur, 'fpr_nk', fpr_nk, 'pow_ols', pow_ols, 'se_lme', se_lme);
if ~isempty(outfile), plot_surface(T, outfile); end
end

function D = surface_design(htype, R, rho, m, power_target)
% Design for one cell of the power surface.
%   htype  'n'  : precision differs because people have different numbers of observations
%          's2' : precision differs because people have different residual variances
%   R      ratio of the largest to the smallest within-person sampling variance of the slope
%   rho    between-person slope variance / mean within-person sampling variance
%   m      number of participants
% x is a two-condition predictor coded -0.5 / +0.5, so v_i = 4 * s2_i / n_i.
if nargin < 5, power_target = 0.80; end
vbar0 = 0.2;                                   % target mean sampling variance (n = 20, s2 = 1)
v = exp(linspace(0, log(R), m));  v = v ./ mean(v) .* vbar0;
switch htype
    case 'n'
        n = max(4, 2 * round(2 ./ v));         % n_i = 4 / v_i, rounded to an even number
        s2 = ones(1, m);
    case 's2'
        n = 20 * ones(1, m);
        s2 = v .* n ./ 4;
end
v = 4 .* s2 ./ n;                              % actual sampling variances
D.htype = htype; D.R_nominal = R; D.rho = rho; D.m = m;
D.n = n; D.s2 = s2; D.v = v; D.vbar = mean(v); D.R_actual = max(v) / min(v);
D.cv = std(v, 1) / mean(v);
D.tau2 = rho * D.vbar;                         % between-person slope variance
D.tau2_int = 1;                                % between-person intercept variance
% Effect: fixed standardized size on the person-level slope estimates,
% d = beta / sqrt(tau2 + vbar), chosen to give power_target for a one-sample t-test.
ncp = fzero(@(d) (1 - nctcdf(tinv(.975, m - 1), m - 1, d)) + nctcdf(-tinv(.975, m - 1), m - 1, d) - power_target, 3);
D.d = ncp / sqrt(m);
D.beta = D.d * sqrt(D.tau2 + D.vbar);
% Analytic variances of the population slope estimate
D.var_equal = (D.tau2 + D.vbar) / m;                 % equal weights (summary statistics)
D.var_opt = 1 / sum(1 ./ (D.tau2 + v));              % optimal weights, variances known
D.ncp_equal = D.beta / sqrt(D.var_equal);
D.ncp_opt = D.beta / sqrt(D.var_opt);
pw = @(ncp, df) (1 - nctcdf(tinv(.975, df), df, ncp)) + nctcdf(-tinv(.975, df), df, ncp);
D.pow_equal_theory = pw(D.ncp_equal, m - 1);
D.pow_opt_theory = pw(D.ncp_opt, m - 1);             % upper bound, with m - 1 df
end

function R = surface_cell(D, iter, seed)
% Simulate one cell: iter datasets under the null and iter under the alternative.
% Methods: two-stage OLS summary statistics; mixed model (REML, Satterthwaite df);
% two-stage precision-weighted (CANlab weights, current dfe and n - k dfe).
rng(seed, 'twister'); warning('off', 'all');
m = D.m; n = D.n; N = sum(n);
G = repelem((1:m)', n(:));                     % participant index
x = zeros(N, 1); pos = 0; xc = cell(1, m);
for i = 1:m
    xi = repmat([-0.5; 0.5], n(i) / 2, 1); xc{i} = xi;
    x(pos + (1:n(i))) = xi; pos = pos + n(i);
end
X = [ones(N, 1) x]; sd_e = repelem(sqrt(D.s2(:)), n(:));
names = {'ols', 'lme', 'cur', 'nk'};
P = nan(iter, 4, 2); B = P; DF = P; nfail = [0 0];
betas = [0 D.beta];
for h = 1:2
    for it = 1:iter
        u0 = sqrt(D.tau2_int) * randn(m, 1); u1 = sqrt(D.tau2) * randn(m, 1);
        y = u0(G) + (betas(h) + u1(G)) .* x + sd_e .* randn(N, 1);
        yc = mat2cell(y, n(:), 1)';
        o = two_stage(yc, xc);
        P(it, 1, h) = o.ols.p(2); B(it, 1, h) = o.ols.beta(2); DF(it, 1, h) = o.ols.dfe(2);
        P(it, 3, h) = o.cur.p(2); B(it, 3, h) = o.cur.beta(2); DF(it, 3, h) = o.cur.dfe(2);
        P(it, 4, h) = o.nk.p(2);  B(it, 4, h) = o.nk.beta(2);  DF(it, 4, h) = o.nk.dfe(2);
        try
            lme = fitlmematrix(X, y, X, G, 'FitMethod', 'REML');
            [b, ~, st] = fixedEffects(lme, 'DFMethod', 'satterthwaite');
            P(it, 2, h) = st.pValue(2); B(it, 2, h) = b(2); DF(it, 2, h) = st.DF(2);
        catch
            nfail(h) = nfail(h) + 1;
        end
    end
end
R = D; R.iter = iter; R.names = names; R.nfail = nfail;
ok0 = ~isnan(P(:, :, 1)); ok1 = ~isnan(P(:, :, 2));
R.fpr = sum(P(:, :, 1) < .05 & ok0) ./ sum(ok0);
R.power = sum(P(:, :, 2) < .05 & B(:, :, 2) > 0 & ok1) ./ sum(ok1);
R.sd = std(B(:, :, 1), 0, 1, 'omitnan');
R.df_mean = mean(DF(:, :, 1), 1, 'omitnan'); R.df_median = median(DF(:, :, 1), 1, 'omitnan');
% paired difference in power, mixed model minus two-stage, with its standard error
d = double(P(:, 2, 2) < .05 & B(:, 2, 2) > 0) - double(P(:, 1, 2) < .05 & B(:, 1, 2) > 0);
R.dpow_lme = mean(d, 'omitnan'); R.dpow_lme_se = std(d, 'omitnan') / sqrt(sum(~isnan(d)));
d = double(P(:, 3, 2) < .05 & B(:, 3, 2) > 0) - double(P(:, 1, 2) < .05 & B(:, 1, 2) > 0);
R.dpow_cur = mean(d); R.dpow_cur_se = std(d) / sqrt(numel(d));
end

function out = two_stage(y, x)
% Two-stage estimates for an intercept-only second level. Reproduces the unweighted
% and weighted results of CANlab's glmfit_multilevel, and adds variants.
% y, x: cell arrays, one cell per subject (x has one predictor column).
N = numel(y); k = 2;
b = zeros(k, N); V = cell(1, N); v = zeros(k, N);
for i = 1:N
    X = [ones(numel(y{i}), 1) x{i}];
    XtXi = inv(X' * X);
    b(:, i) = XtXi * X' * y{i};
    e = y{i} - X * b(:, i);
    s2 = (e' * e) / (numel(y{i}) - k);
    V{i} = XtXi * s2;  v(:, i) = diag(V{i});
end
out.b = b; out.v = v;
X2 = ones(N, 1);

% --- unweighted (OLS on first-level estimates)
m = mean(b, 2); s = std(b, 0, 2);
out.ols.beta = m; out.ols.se = s ./ sqrt(N); out.ols.dfe = (N - 1) * ones(k, 1);
out.ols.p = 2 * tcdf(-abs(m ./ out.ols.se), N - 1);
out.ols.var = s .^ 2;

% --- CANlab weights (RB_empirical_bayes_params), then GLScalc logic
[~, ~, ~, ~, s2b, W] = RB_empirical_bayes_params(b, V);   % W is N x k, columns sum to 1
out.rb.s2b = s2b;
out.cur = wls(b, W, X2, 'current');     % as in scn_stats_helper_functions GLScalc
out.nk  = wls(b, W, X2, 'n-k');         % same weights; s2 and df use n - k

% --- method-of-moments between-subject variance, same single pass
tau2 = max(0, var(b, 0, 2) - mean(v, 2));
out.mom.tau2 = tau2;
Wm = 1 ./ (tau2 + v)';  Wm = Wm ./ sum(Wm);
out.mom = mergestruct(out.mom, wls(b, Wm, X2, 'n-k'));
end

function r = wls(b, W, X, variant)
[N, k] = size(W); r.beta = zeros(k, 1); r.se = r.beta; r.dfe = r.beta; r.p = r.beta;
for j = 1:k
    w = W(:, j); Wi = diag(w);
    invxvx = inv(X' * Wi * X); bform = invxvx * X' * Wi;
    bh = bform * b(j, :)';
    R = Wi .^ .5 * (eye(N) - X * bform);
    e = R * b(j, :)';
    switch variant
        case 'current'
            Q = R * inv(Wi); dfe = trace(Q) .^ 2 ./ trace(Q * Q);
        case 'n-k'
            dfe = N - size(X, 2);
    end
    s2 = (e' * e) ./ dfe;
    r.beta(j) = bh; r.se(j) = sqrt(invxvx * s2); r.dfe(j) = dfe;
    r.p(j) = 2 * tcdf(-abs(bh ./ r.se(j)), dfe);
end
end

function a = mergestruct(a, b)
f = fieldnames(b); for i = 1:numel(f), a.(f{i}) = b.(f{i}); end
end

function plot_surface(T, outfile)
% Annotated heat maps of the power difference relative to two-stage summary statistics.
Rs = T.Rs; rhos = T.rhos; nR = numel(Rs); nr = numel(rhos); bound = T.bound; lme = T.lme; cur = T.cur;


% Diverging colour scale: blue (gain) - neutral grey - red (loss), kept light so the numbers stay legible
blue = [37 125 224] / 255; red = [220 60 61] / 255; mid = [239 239 239] / 255; ink = [25 25 25] / 255; ink2 = [102 102 102] / 255;
lim = 20; k = 128; s = linspace(0, 0.85, k)';
cm = [flipud(mid + s .* (red - mid)); mid + s(2:end) .* (blue - mid)];

panels = {bound, lme, cur};
coltitles = {'Upper bound: optimal weights', 'Mixed model (REML, Satterthwaite)', 'Precision-weighted two-stage'};
rowtitles = {'Unequal numbers of observations', 'Unequal residual variances'};
fig = figure('Color', 'w', 'Position', [50 50 1500 880], 'Visible', 'off');
tl = tiledlayout(fig, 2, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
xl = arrayfun(@(r) strtrim(rats(r)), rhos, 'UniformOutput', false);
for t = 1:2
    for c = 1:3
        ax = nexttile(tl); M = panels{c}(:, :, t);
        imagesc(ax, M, 'AlphaData', ~isnan(M)); set(ax, 'YDir', 'normal'); colormap(ax, cm); clim(ax, [-lim lim]);
        hold(ax, 'on');
        for a = 1:nR
            for b = 1:nr
                if isnan(M(a, b)), continue, end
                big = round(M(a, b)) >= 10;
                lab = sprintf('%+.0f', M(a, b)); if abs(M(a, b)) < 0.5, lab = '0'; end
                text(ax, b, a, lab, 'HorizontalAlignment', 'center', 'FontSize', 13, 'Color', ink, ...
                    'FontWeight', ternary(big, 'bold', 'normal'));
                if big, rectangle(ax, 'Position', [b - .46, a - .46, .92, .92], 'EdgeColor', ink, 'LineWidth', 2); end
            end
        end
        % white gaps between cells
        for a = 0.5:1:nR + .5, line(ax, [.5 nr + .5], [a a], 'Color', 'w', 'LineWidth', 2); end
        for b = 0.5:1:nr + .5, line(ax, [b b], [.5 nR + .5], 'Color', 'w', 'LineWidth', 2); end
        set(ax, 'XTick', 1:nr, 'XTickLabel', xl, 'YTick', 1:nR, 'YTickLabel', string(Rs), 'TickLength', [0 0], ...
            'FontSize', 12, 'XColor', ink2, 'YColor', ink2, 'Box', 'off'); axis(ax, 'tight');
        if t == 1, title(ax, coltitles{c}, 'FontSize', 14, 'FontWeight', 'bold', 'Color', ink); end
        if c == 1, ylabel(ax, {rowtitles{t}, 'largest / smallest sampling variance'}, 'FontSize', 12, 'Color', ink); end
    end
end
cb = colorbar(ax); cb.Layout.Tile = 'east'; cb.Label.String = 'Power minus two-stage power (percentage points)'; cb.FontSize = 11; cb.Label.FontSize = 12;
xlabel(tl, 'Between-person slope variance / mean within-person sampling variance', 'FontSize', 13, 'Color', ink);
title(tl, 'Power gained over two-stage summary statistics (simulated)', 'FontSize', 17, 'FontWeight', 'bold', 'Color', ink);
subtitle(tl, sprintf('%d participants; effect size fixed so that two-stage power is 80%%; outlined cells differ by 10 points or more', T.m), 'FontSize', 12, 'Color', ink2);
exportgraphics(fig, outfile, 'Resolution', 150); close(fig);
end

function v = ternary(c, a, b), if c, v = a; else, v = b; end, end
