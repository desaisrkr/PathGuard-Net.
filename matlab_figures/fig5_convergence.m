% Fig. 5: validation MSR during training (mean, shaded band = +-1 SD over 2 training runs)
here = fileparts(mfilename('fullpath'));
T = readtable(fullfile(here, 'data', 'fig5_convergence.csv'));
methods = unique(T.Method, 'stable');
C = [lines(7); 0 0 0];                      % PathGuard-Net (last) in black
fig = figure('Color', 'w', 'Units', 'centimeters', 'Position', [2 2 26 14]);
hold on
h = gobjects(numel(methods), 1);
for i = 1:numel(methods)
    s = T(strcmp(T.Method, methods{i}), :);
    x = s.Steps / 1e6; mu = s.ValMSR_mean; sd = s.ValMSR_sd;
    fill([x; flipud(x)], [mu - sd; flipud(mu + sd)], C(i, :), 'FaceAlpha', 0.15, 'EdgeColor', 'none');
    h(i) = plot(x, mu, '-o', 'Color', C(i, :), 'LineWidth', 2, 'MarkerSize', 5, 'MarkerFaceColor', C(i, :));
end
xlabel('Environment steps (millions)'); ylabel('Validation MSR (%)'); ylim([0 105]);
lgd = legend(h, methods, 'Location', 'southeast', 'NumColumns', 2, 'Interpreter', 'none');
pg_style(gca, lgd); pg_save(fig, 'fig5_convergence');
