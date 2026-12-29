% Fig. 3: MSR, CAR and CLMR of all methods (SimNav-Base, N = 4; mean +- SD over 2 training runs)
here = fileparts(mfilename('fullpath'));
T = readtable(fullfile(here, 'data', 'fig3_main_rates.csv'));
Y = [T.MSR_mean, T.CAR_mean, T.CLMR_mean];
E = [T.MSR_sd, T.CAR_sd, T.CLMR_sd];
fig = figure('Color', 'w', 'Units', 'centimeters', 'Position', [2 2 30 13]);
b = bar(Y, 'grouped'); hold on
[ng, nb] = size(Y); gw = min(0.8, nb / (nb + 1.5));
for i = 1:nb
    b(i).EdgeColor = 'k';
    x = (1:ng) - gw / 2 + (2 * i - 1) * gw / (2 * nb);
    errorbar(x, Y(:, i), E(:, i), 'k', 'LineStyle', 'none', 'LineWidth', 1, 'CapSize', 6);
end
set(gca, 'XTick', 1:ng, 'XTickLabel', T.Method, 'XTickLabelRotation', 20, 'TickLabelInterpreter', 'none');
ylabel('Rate (%)'); ylim([0 115]); xlim([0.4 ng + 0.6]);
lgd = legend(b, {'MSR', 'CAR', 'CLMR'}, 'Location', 'northwest', 'Orientation', 'horizontal');
pg_style(gca, lgd); pg_save(fig, 'fig3_main_rates');
