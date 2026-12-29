function pg_save(fig, name)
%PG_SAVE  Saves a figure as .fig (editable in MATLAB), .png (600 dpi) and .eps (vector).
out = fullfile(fileparts(mfilename('fullpath')), 'output');
if ~exist(out, 'dir'); mkdir(out); end
set(fig, 'PaperPositionMode', 'auto', 'InvertHardcopy', 'off');
savefig(fig, fullfile(out, [name '.fig']));
print(fig, fullfile(out, [name '.png']), '-dpng', '-r600');
print(fig, fullfile(out, [name '.eps']), '-depsc', '-r600');
fprintf('saved %s (.fig, .png, .eps)\n', fullfile(out, name));
end
