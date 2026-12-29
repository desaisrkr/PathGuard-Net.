% Fig. 6: MSR (bars, +-1 SD) and communication load (line) for N = 1, 4 and 8 UAVs
here = fileparts(mfilename('fullpath'));
T = readtable(fullfile(here, 'data', 'fig6_scalability.csv'));
fig = figure('Color', 'w', 'Units', 'centimeters', 'Position', [2 2 20 14]);
x = 1:height(T);
yyaxis left
b = bar(x, T.MSR_mean, 0.5, 'EdgeColor', 'k'); hold on
errorbar(x, T.MSR_mean, T.MSR_sd, 'k', 'LineStyle', 'none', 'LineWidth', 1, 'CapSize', 8);
ylabel('MSR (%)'); ylim([0 125]);
yyaxis right
p = plot(x, T.CommLoad_mean, 'k-o', 'LineWidth', 2, 'MarkerFaceColor', 'k', 'MarkerSize', 7);
ylabel('Messages per step'); ylim([0 25]);
ax = gca; ax.YAxis(1).Color = 'k'; ax.YAxis(2).Color = 'k';
set(ax, 'XTick', x, 'XTickLabel', compose('%d', T.N)); xlabel('Number of UAVs (N)'); xlim([0.4 numel(x) + 0.6]);
lgd = legend([b p], {'MSR', 'Communication load'}, 'Location', 'northwest', 'Orientation', 'horizontal');
pg_style(ax, lgd); pg_save(fig, 'fig6_scalability');
