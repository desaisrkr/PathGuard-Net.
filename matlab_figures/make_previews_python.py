"""MATLAB-look previews of Figs. 3-9 (same data and layout as the .m scripts), drawn with matplotlib
because MATLAB is not installed here."""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

M = sys.argv[1]
D, O = os.path.join(M, 'data'), os.path.join(M, 'preview_png')
os.makedirs(O, exist_ok=True)
LINES = np.array([[0, 0.4470, 0.7410], [0.8500, 0.3250, 0.0980], [0.9290, 0.6940, 0.1250],
                  [0.4940, 0.1840, 0.5560], [0.4660, 0.6740, 0.1880], [0.3010, 0.7450, 0.9330],
                  [0.6350, 0.0780, 0.1840]])
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 16, 'font.weight': 'normal',
                     'axes.linewidth': 1, 'xtick.direction': 'in', 'ytick.direction': 'in',
                     'xtick.top': True, 'ytick.right': True, 'text.color': 'k', 'axes.labelcolor': 'k',
                     'xtick.color': 'k', 'ytick.color': 'k', 'axes.edgecolor': 'k', 'legend.fontsize': 14,
                     'legend.edgecolor': 'k', 'legend.fancybox': False, 'legend.framealpha': 1,
                     'savefig.dpi': 300, 'savefig.bbox': 'tight', 'mathtext.default': 'regular'})
CM = 1 / 2.54


def save(fig, name):
    fig.savefig(os.path.join(O, name + '.png'), facecolor='white'); plt.close(fig)


def grouped(Y, E, labels, series, name, ylab, size):
    fig, ax = plt.subplots(figsize=size)
    ng, nb = Y.shape; gw = min(0.8, nb / (nb + 1.5)); w = gw / nb
    hs = []
    for i in range(nb):
        x = np.arange(1, ng + 1) - gw / 2 + (2 * i + 1) * gw / (2 * nb)
        hs.append(ax.bar(x, Y[:, i], w, color=LINES[i], edgecolor='k', linewidth=0.8, label=series[i]))
        if E is not None:
            ax.errorbar(x, Y[:, i], E[:, i], fmt='none', ecolor='k', elinewidth=1, capsize=4)
    ax.set_xticks(range(1, ng + 1)); ax.set_xticklabels(labels, rotation=20, ha='right')
    ax.set_ylabel(ylab); ax.set_ylim(0, 115); ax.set_xlim(0.4, ng + 0.6)
    ax.legend(handles=hs, loc='upper left', ncol=nb)
    save(fig, name)


t = pd.read_csv(f'{D}/fig3_main_rates.csv')
grouped(t[['MSR_mean', 'CAR_mean', 'CLMR_mean']].values, t[['MSR_sd', 'CAR_sd', 'CLMR_sd']].values,
        t.Method, ['MSR', 'CAR', 'CLMR'], 'fig3_main_rates', 'Rate (%)', (30 * CM, 13 * CM))
t = pd.read_csv(f'{D}/fig4_transfer.csv')
grouped(t[['SimNav_Base', 'SimNav_Ext', 'SimNav_Comm']].values, None, t.Method,
        ['SimNav-Base', 'SimNav-Ext', 'SimNav-Comm'], 'fig4_transfer', 'MSR (%)', (30 * CM, 13 * CM))

t = pd.read_csv(f'{D}/fig5_convergence.csv')
fig, ax = plt.subplots(figsize=(26 * CM, 14 * CM))
C = np.vstack([LINES, [0, 0, 0]])
for i, m in enumerate(dict.fromkeys(t.Method)):
    s = t[t.Method == m]; x = s.Steps / 1e6
    ax.fill_between(x, s.ValMSR_mean - s.ValMSR_sd, s.ValMSR_mean + s.ValMSR_sd, color=C[i], alpha=0.15, lw=0)
    ax.plot(x, s.ValMSR_mean, '-o', color=C[i], lw=2, ms=5, mfc=C[i], label=m)
ax.set_xlabel('Environment steps (millions)'); ax.set_ylabel('Validation MSR (%)'); ax.set_ylim(0, 105)
ax.legend(loc='lower right', ncol=2)
save(fig, 'fig5_convergence')

t = pd.read_csv(f'{D}/fig6_scalability.csv')
fig, ax = plt.subplots(figsize=(20 * CM, 14 * CM))
x = np.arange(1, len(t) + 1)
b = ax.bar(x, t.MSR_mean, 0.5, color=LINES[0], edgecolor='k', linewidth=0.8, label='MSR')
ax.errorbar(x, t.MSR_mean, t.MSR_sd, fmt='none', ecolor='k', elinewidth=1, capsize=5)
ax.set_ylabel('MSR (%)'); ax.set_ylim(0, 125); ax.set_xlim(0.4, len(t) + 0.6)
ax.set_xticks(x); ax.set_xticklabels([str(n) for n in t.N]); ax.set_xlabel('Number of UAVs (N)')
ax.tick_params(right=False)
ax2 = ax.twinx(); ax2.tick_params(direction='in')
p, = ax2.plot(x, t.CommLoad_mean, 'k-o', lw=2, mfc='k', ms=7, label='Communication load')
ax2.set_ylabel('Messages per step'); ax2.set_ylim(0, 25)
ax.legend(handles=[b, p], loc='upper left', ncol=2)
save(fig, 'fig6_scalability')

t = pd.read_csv(f'{D}/fig7_ablation.csv')
fig, ax = plt.subplots(figsize=(26 * CM, 14 * CM))
x = np.arange(1, len(t) + 1)
b = ax.bar(x, t.MSR, 0.6, color=LINES[:len(t)], edgecolor='k', linewidth=0.8, label='MSR (one training run)')
for xi, v in zip(x, t.MSR):
    ax.text(xi, v + 2, f'{v:.1f}', ha='center', fontsize=14)
ax.set_xticks(x); ax.set_xticklabels(t.Configuration, rotation=20, ha='right')
ax.set_ylabel('MSR (%)'); ax.set_ylim(0, 125); ax.set_xlim(0.4, len(t) + 0.6)
ax.legend(handles=[b], loc='upper right')
save(fig, 'fig7_ablation')


def hbars(t, col, labcol, name, xlab, leg, size, fmt, reverse=False, loc='lower right'):
    fig, ax = plt.subplots(figsize=size)
    y = np.arange(1, len(t) + 1)
    b = ax.barh(y, t[col], 0.5 if len(t) < 4 else 0.6, color=LINES[0], edgecolor='k', linewidth=0.8, label=leg)
    for yi, v in zip(y, t[col]):
        ax.text(v + 0.02 * t[col].max(), yi, fmt % v, va='center', fontsize=14)
    ax.set_yticks(y); ax.set_yticklabels(t[labcol])
    ax.set_xlabel(xlab); ax.set_xlim(0, 1.2 * t[col].max()); ax.set_ylim(0.4, len(t) + 0.6)
    if reverse:
        ax.invert_yaxis()
    ax.legend(handles=[b], loc=loc)
    save(fig, name)


t = pd.read_csv(f'{D}/fig8_sensitivity.csv').sort_values('Range_pp')
t['Hyperparameter'] = t.Hyperparameter.str.replace('T_g', '$T_g$', regex=False)
hbars(t, 'Range_pp', 'Hyperparameter', 'fig8_sensitivity', 'MSR range (percentage points)', 'MSR range',
      (22 * CM, 12 * CM), '%.1f')
t = pd.read_csv(f'{D}/fig9_inference.csv')
hbars(t, 'Amortised_ms', 'Component', 'fig9_inference', 'Amortised latency (ms per control step)',
      'Amortised ms/step (one CPU core)', (26 * CM, 12 * CM), '%.2f', reverse=True, loc='upper right')
print('previews in', O, sorted(os.listdir(O)))
