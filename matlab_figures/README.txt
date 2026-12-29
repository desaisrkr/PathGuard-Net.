MATLAB figures for PathGuard-Net V3 (Figs. 3-9)

1. Open MATLAB (R2018a or newer) in this folder.
2. Run:  make_all_figures
3. Each figure is saved in ./output as .fig (editable in MATLAB), .png (600 dpi) and .eps (vector).

data/        measured numbers behind each figure (from results_cpu/results.csv, curves.csv and tables/)
fig*.m       one script per figure; run any one alone to redo just that figure
pg_style.m   paper style: Arial 16 pt, all text pure black, normal weight, legend inside the plot
pg_save.m    saves .fig, .png and .eps
preview_png/ MATLAB-style previews drawn by make_previews_python.py with the same data and layout (MATLAB is not installed
             on the machine that made them); these are the images in the revised Word file.

After a FULL Colab run, rebuild data/ from the new results to update every figure.
