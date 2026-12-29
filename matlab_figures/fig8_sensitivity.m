% Fig. 8: MSR range (pp) over the tested values of each hyperparameter (one training run per value)
here = fileparts(mfilename('fullpath'));
T = readtable(fullfile(here, 'data', 'fig8_sensitivity.csv'));
T = sortrows(T, 'Range_pp');
n = height(T);
fig = figure('Color', 'w', 'Units', 'centimeters', 'Position', [2 2 22 12]);
b = barh(1:n, T.Range_pp, 0.5, 'EdgeColor', 'k');
for i = 1:n
    text(T.Range_pp(i) + 0.03, i, sprintf('%.1f', T.Range_pp(i)), 'FontSize', 14, 'FontName', 'Arial', 'Color', 'k');
end
set(gca, 'YTick', 1:n, 'YTickLabel', T.Hyperparameter, 'TickLabelInterpreter', 'tex');
xlabel('MSR range (percentage points)'); xlim([0 1.2 * max(T.Range_pp)]); ylim([0.4 n + 0.6]);
lgd = legend(b, {'MSR range'}, 'Location', 'southeast');
pg_style(gca, lgd); pg_save(fig, 'fig8_sensitivity');
