function pg_style(ax, lgd)
%PG_STYLE  Paper style: large text, every text pure black, one font weight.
set(ax, 'FontName', 'Arial', 'FontSize', 16, 'FontWeight', 'normal', ...
    'XColor', 'k', 'YColor', 'k', 'LineWidth', 1, 'Box', 'on', 'TickDir', 'in');
set(get(ax, 'XLabel'), 'Color', 'k', 'FontWeight', 'normal');
set(get(ax, 'YLabel'), 'Color', 'k', 'FontWeight', 'normal');
set(get(ax, 'Title'),  'Color', 'k', 'FontWeight', 'normal');
if nargin > 1 && ~isempty(lgd)
    set(lgd, 'TextColor', 'k', 'FontSize', 14, 'FontName', 'Arial', ...
        'EdgeColor', 'k', 'Color', 'w', 'Box', 'on');
end
end
