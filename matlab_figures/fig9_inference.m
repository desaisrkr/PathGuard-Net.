% Fig. 9: amortised inference time per control step on one CPU core (N = 4, K = 4)
here = fileparts(mfilename('fullpath'));
T = readtable(fullfile(here, 'data', 'fig9_inference.csv'));
n = height(T);
fig = figure('Color', 'w', 'Units', 'centimeters', 'Position', [2 2 26 12]);
b = barh(1:n, T.Amortised_ms, 0.6, 'EdgeColor', 'k');
for i = 1:n
    text(T.Amortised_ms(i) + 0.01, i, sprintf('%.2f', T.Amortised_ms(i)), 'FontSize', 14, 'FontName', 'Arial', 'Color', 'k');
end
set(gca, 'YTick', 1:n, 'YTickLabel', T.Component, 'TickLabelInterpreter', 'none', 'YDir', 'reverse');
xlabel('Amortised latency (ms per control step)'); xlim([0 1.2 * max(T.Amortised_ms)]); ylim([0.4 n + 0.6]);
lgd = legend(b, {'Amortised ms/step (one CPU core)'}, 'Location', 'northeast');
pg_style(gca, lgd); pg_save(fig, 'fig9_inference');
