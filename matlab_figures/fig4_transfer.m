% Fig. 4: MSR in SimNav-Base and, without retraining, in SimNav-Ext and SimNav-Comm (N = 4; mean of 2 runs)
here = fileparts(mfilename('fullpath'));
T = readtable(fullfile(here, 'data', 'fig4_transfer.csv'));
Y = [T.SimNav_Base, T.SimNav_Ext, T.SimNav_Comm];
fig = figure('Color', 'w', 'Units', 'centimeters', 'Position', [2 2 30 13]);
b = bar(Y, 'grouped');
for i = 1:numel(b); b(i).EdgeColor = 'k'; end
ng = size(Y, 1);
set(gca, 'XTick', 1:ng, 'XTickLabel', T.Method, 'XTickLabelRotation', 20, 'TickLabelInterpreter', 'none');
ylabel('MSR (%)'); ylim([0 115]); xlim([0.4 ng + 0.6]);
lgd = legend(b, {'SimNav-Base', 'SimNav-Ext', 'SimNav-Comm'}, 'Location', 'northwest', 'Orientation', 'horizontal');
pg_style(gca, lgd); pg_save(fig, 'fig4_transfer');
