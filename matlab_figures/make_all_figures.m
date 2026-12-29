% Draws Figs. 3-9 of the PathGuard-Net V3 paper from the measured data in ./data
% and saves each as .fig, .png (600 dpi) and .eps in ./output.
% Needs MATLAB R2018a or newer (legend NumColumns, readtable).
here = fileparts(mfilename('fullpath'));
addpath(here);
names = {'fig3_main_rates', 'fig4_transfer', 'fig5_convergence', 'fig6_scalability', ...
         'fig7_ablation', 'fig8_sensitivity', 'fig9_inference'};
for k = 1:numel(names)
    run(fullfile(here, [names{k} '.m']));
end
