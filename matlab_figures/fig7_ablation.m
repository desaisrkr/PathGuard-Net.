% Fig. 7: MSR of the full model and six ablation variants (one training run, seed 0)
here = fileparts(mfilename('fullpath'));
T = readtable(fullfile(here, 'data', 'fig7_ablation.csv'));
n = height(T);
fig = figure('Color', 'w', 'Units', 'centimeters', 'Position', [2 2 26 14]);
b = bar(1:n, T.MSR, 0.6, 'FaceColor', 'flat', 'EdgeColor', 'k');
b.CData = lines(n);
for i = 1:n
    text(i, T.MSR(i) + 2, sprintf('%.1f', T.MSR(i)), 'HorizontalAlignment', 'center', ...
        'FontSize', 14, 'FontName', 'Arial', 'Color', 'k');
end
set(gca, 'XTick', 1:n, 'XTickLabel', T.Configuration, 'XTickLabelRotation', 20, 'TickLabelInterpreter', 'none');
ylabel('MSR (%)'); ylim([0 125]); xlim([0.4 n + 0.6]);
lgd = legend(b, {'MSR (one training run)'}, 'Location', 'northeast');
pg_style(gca, lgd); pg_save(fig, 'fig7_ablation');
