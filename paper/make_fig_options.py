"""Figure 1 and layer figure options. Run inside paper/ after make_tables.py."""
import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D

T = '../results/tables/final2_'
OUT = 'figures'
BLUE, ORANGE, GREY, INK = '#2a78d6', '#eb6834', '#9a9a96', '#3a3a38'
EARLY, FINAL, SHADE = '#1b8a7a', '#8a3f9e', '#eef3f8'
plt.rcParams.update({'pdf.fonttype': 42, 'font.size': 8, 'font.family': 'serif', 'axes.edgecolor': INK, 'axes.linewidth': 0.6,
                     'xtick.color': INK, 'ytick.color': INK, 'axes.labelcolor': INK, 'text.color': INK})
CORPORA = [('miami', 'Miami'), ('siarad', 'Siarad'), ('patagonia', 'Patagonia'), ('lince', 'LinCE')]
PAIR = {'miami': 'eng-spa', 'siarad': 'cym-eng', 'patagonia': 'cym-spa', 'lince': 'eng-hin'}
DIST = ['switched-into word', '1 after', '2 after', '3+ after']
XT = ['≤−2', '−1', '0', '+1', '+2', '≥+3']
os.makedirs(OUT, exist_ok=True)

a = pd.read_csv(T + 'table_A_switch_cost.csv')
r = pd.read_csv(T + 'table_A_robustness.csv')
big = pd.read_csv('gen/large_distance.csv')
L = pd.read_csv(T + 'table_E_layers.csv', keep_default_na=False)
for col in ('change', 'lo', 'hi'):
    L[col] = L[col].astype(float)

F1 = [('gemma2b', BLUE, '-', 'o', BLUE, True), ('gemma9b', BLUE, '--', 's', 'white', False),
      ('qwen15b', ORANGE, '-', 'o', ORANGE, True), ('qwen7b', ORANGE, '--', 's', 'white', False),
      ('gemma2b_rand', GREY, ':', 'o', GREY, True), ('qwen15b_rand', GREY, ':', 'o', 'white', True)]
H1 = [Line2D([], [], color=BLUE, ls='-', marker='o', ms=3.6, lw=1.3, label='Gemma 2B'),
      Line2D([], [], color=BLUE, ls='--', marker='s', ms=3.6, mfc='white', lw=1.3, label='Gemma 9B'),
      Line2D([], [], color=ORANGE, ls='-', marker='o', ms=3.6, lw=1.3, label='Qwen 1.5B'),
      Line2D([], [], color=ORANGE, ls='--', marker='s', ms=3.6, mfc='white', lw=1.3, label='Qwen 7B'),
      Line2D([], [], color=GREY, ls=':', marker='o', ms=3.6, lw=1.3, label='random init')]


def series(m, c, before):
    src = big if m in ('gemma9b', 'qwen7b') else a
    d = src[(src.model == m) & (src.corpus == c)].set_index('distance').reindex(DIST)
    x, y, lo, hi = [2, 3, 4, 5], list(d.cost_bits), list(d.lo), list(d.hi)
    if before:
        b = r[(r.model == m) & (r.corpus == c)].iloc[0]
        x, y, lo, hi = [0, 1] + x, [0.0, b.one_before] + y, [0.0, b.one_before_lo] + lo, [0.0, b.one_before_hi] + hi
    return x, y, lo, hi


def style(ax):
    ax.grid(axis='y', color='#e4e4e0', lw=0.5)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


def cost_panel(ax, c, title, tick=7.5):
    ax.axvspan(1.5, 2.5, color=SHADE, zorder=0)
    ax.axhline(0, color=INK, lw=0.5, zorder=1)
    for m, col, ls, mk, mfc, before in F1:
        x, y, lo, hi = series(m, c, before)
        ax.errorbar(x, y, yerr=[[v - l for v, l in zip(y, lo)], [h - v for v, h in zip(y, hi)]], color=col, ls=ls, lw=1.3,
                    marker=mk, ms=3.6, mfc=mfc, mec=col, mew=0.9, capsize=1.5, elinewidth=0.7, zorder=3)
    ax.set_title(title, fontsize=8)
    ax.set_xticks(range(6))
    ax.set_xticklabels(XT, fontsize=tick)
    ax.set_xlim(-0.4, 5.4)
    style(ax)


def save(fig, name):
    fig.savefig(f'{OUT}/{name}.pdf')
    fig.savefig(f'{OUT}/{name}.png', dpi=220)
    plt.close(fig)


XLAB = 'Words from the switch (0 = switched-into word)'

fig, axes = plt.subplots(1, 4, figsize=(6.3, 1.85), sharey=True)
for ax, (c, t) in zip(axes, CORPORA):
    cost_panel(ax, c, f'{t} ({PAIR[c]})')
axes[0].set_ylabel('Extra surprisal (bits)')
fig.legend(handles=H1, loc='upper center', ncol=5, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 1.0), handlelength=2.6, columnspacing=1.4)
fig.tight_layout(rect=(0, 0.08, 1, 0.89), w_pad=0.6)
fig.text(0.5, 0.025, XLAB, ha='center', fontsize=8)
save(fig, 'fig1_A_wide')

fig, axes = plt.subplots(2, 2, figsize=(3.03, 2.75), sharex=True, sharey=True)
for ax, (c, t) in zip(axes.ravel(), CORPORA):
    cost_panel(ax, c, f'{t} ({PAIR[c]})', tick=6)
fig.supylabel('Extra surprisal (bits)', fontsize=8, x=0.03)
fig.legend(handles=H1, loc='upper center', ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.0), handlelength=2.4, columnspacing=1.0)
fig.tight_layout(rect=(0.02, 0.05, 1, 0.87), w_pad=0.5, h_pad=0.6)
fig.text(0.53, 0.015, XLAB, ha='center', fontsize=7.5)
save(fig, 'fig1_B_column')

fig = plt.figure(figsize=(6.3, 2.7))
gs = fig.add_gridspec(2, 4, height_ratios=[0.3, 1], left=0.075, right=0.995, top=0.9, bottom=0.16, hspace=0.42, wspace=0.12)
ex = fig.add_subplot(gs[0, :]); ex.axis('off'); ex.set_xlim(0, 1); ex.set_ylim(0, 1)
words = [('he', 'eng', 'left out'), ('calls', 'eng', '\u2264\u22122'), ('it', 'eng', '\u22121'), ('la', 'spa', '0'), ('pasta', 'spa', '+1'), ('esa', 'spa', '+2')]
x0, dx = 0.31, 0.1
for y, lab in ((0.85, 'Miami utterance'), (0.45, 'language tag'), (0.05, 'position')):
    ex.text(x0 - 0.08, y, lab, ha='right', va='center', fontsize=7.5)
ex.add_patch(plt.Rectangle((x0 + 3 * dx - 0.04, -0.12), 0.08, 1.2, fc=SHADE, ec='none', clip_on=False, zorder=0))
for i, (w, lg, pos) in enumerate(words):
    ex.text(x0 + i * dx, 0.85, w, ha='center', va='center', fontsize=9, style='italic', weight='bold' if pos == '0' else 'normal')
    ex.text(x0 + i * dx, 0.45, lg, ha='center', va='center', fontsize=7.5, color='#6a6a66')
    ex.text(x0 + i * dx, 0.05, pos, ha='center', va='center', fontsize=7.5 if i else 6.5, color=INK if i else GREY)
axs = [fig.add_subplot(gs[1, i]) for i in range(4)]
for i, (ax, (c, t)) in enumerate(zip(axs, CORPORA)):
    cost_panel(ax, c, f'{t} ({PAIR[c]})')
    ax.set_ylim(axs[0].get_ylim() if i else None)
    if i:
        ax.tick_params(labelleft=False)
axs[0].set_ylabel('Extra surprisal (bits)')
fig.legend(handles=H1, loc='upper center', ncol=5, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 1.01), handlelength=2.6, columnspacing=1.4)
fig.text(0.53, 0.025, XLAB, ha='center', fontsize=8)
save(fig, 'fig1_C_example')

CC = {'miami': '#2a78d6', 'siarad': '#1b8a7a', 'patagonia': '#8a3f9e', 'lince': '#eb6834'}
fig, ax = plt.subplots(figsize=(3.03, 2.45))
ax.axvspan(1.5, 2.5, color=SHADE, zorder=0)
ax.axhline(0, color=INK, lw=0.5)
for c, t in CORPORA:
    for m, ls in (('gemma2b', '-'), ('qwen15b', '--')):
        x, y, _, _ = series(m, c, True)
        ax.plot(x, [100 * v / y[2] for v in y], color=CC[c], ls=ls, lw=1.3, marker='o', ms=3, mfc=CC[c] if ls == '-' else 'white', mec=CC[c])
ax.set_xticks(range(6)); ax.set_xticklabels(XT); ax.set_xlim(-0.4, 5.4)
ax.set_ylabel('Share of the switch cost (%)'); ax.set_xlabel('Words from the switch', fontsize=8)
style(ax)
H = [Line2D([], [], color=CC[c], lw=1.6, label=t) for c, t in CORPORA] + \
    [Line2D([], [], color=INK, ls='-', marker='o', ms=3, lw=1.2, label='Gemma 2B'), Line2D([], [], color=INK, ls='--', marker='o', ms=3, mfc='white', lw=1.2, label='Qwen 1.5B')]
fig.legend(handles=H, frameon=False, fontsize=6.8, loc='upper center', ncol=3, handlelength=2.0, columnspacing=1.0, bbox_to_anchor=(0.55, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.86))
save(fig, 'fig1_D_share')

MODELS = [('gemma2b', '-', 'o', True), ('qwen15b', '--', 's', False)]
HD = [Line2D([], [], color=EARLY, lw=2, label='flip earlier positions'), Line2D([], [], color=FINAL, lw=2, label='flip final position'),
      Line2D([], [], color=GREY, lw=1, label='null direction'),
      Line2D([], [], color=INK, ls='-', marker='o', ms=3.3, lw=1.2, label='Gemma 2B'), Line2D([], [], color=INK, ls='--', marker='s', ms=3.3, mfc='white', lw=1.2, label='Qwen 1.5B')]
HALL = Line2D([], [], color=INK, lw=2, label='flip all positions')


def depth_panel(ax, c, title, with_all=False, models=MODELS):
    ax.axhline(0, color=INK, lw=0.5)
    for m, ls, mk, filled in models:
        n = L[(L.corpus == c) & (L.model == m) & (L.scope == 'all') & (L.direction == 'null')].sort_values('depth')
        ax.plot(n.depth, n.change, color=GREY, ls=ls, lw=0.9, zorder=2)
        for sc, col in ([('all', INK)] if with_all else []) + [('earlier', EARLY), ('last', FINAL)]:
            d = L[(L.corpus == c) & (L.model == m) & (L.scope == sc) & (L.direction == 'real')].sort_values('depth')
            ax.errorbar(d.depth, d.change, yerr=[d.change - d.lo, d.hi - d.change], color=col, ls=ls, lw=1.3, marker=mk, ms=3.3,
                        mfc=col if filled else 'white', mec=col, mew=0.9, capsize=1.3, elinewidth=0.6, zorder=3)
    ax.set_title(title, fontsize=8)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=4, integer=True))
    style(ax)


DX = 'Layer of the intervention (% of depth)'
for name, with_all in (('fig_depth_A_two_sets', False), ('fig_depth_B_with_all', True)):
    fig, axes = plt.subplots(1, 4, figsize=(6.3, 2.1 if with_all else 1.75))
    for ax, (c, t) in zip(axes, CORPORA):
        depth_panel(ax, c, t, with_all)
    axes[0].set_ylabel('\u0394 surprisal (bits)')
    h = ([HALL] if with_all else []) + HD
    fig.legend(handles=h, loc='upper center', ncol=3 if with_all else 5, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 1.0), handlelength=2.4, columnspacing=1.3)
    fig.tight_layout(rect=(0, 0.08, 1, 0.83 if with_all else 0.89), w_pad=0.8)
    fig.text(0.5, 0.025, DX, ha='center', fontsize=8)
    save(fig, name)

fig, axes = plt.subplots(2, 2, figsize=(3.03, 2.9), sharex=True)
for ax, (c, t) in zip(axes.ravel(), CORPORA):
    depth_panel(ax, c, t)
fig.supylabel('Change in surprisal (bits)', fontsize=8, x=0.03)
fig.legend(handles=HD, loc='upper center', ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.0), handlelength=2.2, columnspacing=1.0)
fig.tight_layout(rect=(0.02, 0.05, 1, 0.84), w_pad=0.6, h_pad=0.6)
fig.text(0.53, 0.015, DX, ha='center', fontsize=7.5)
save(fig, 'fig_depth_C_column')

fig, ax = plt.subplots(figsize=(3.03, 2.5))
depth_panel(ax, 'miami', '', with_all=True)
ax.set_title('')
ax.set_ylabel('Change in surprisal (bits)'); ax.set_xlabel(DX, fontsize=8)
fig.legend(handles=[HALL] + HD, frameon=False, fontsize=6.8, loc='upper center', ncol=2, bbox_to_anchor=(0.55, 1.0), handlelength=2.0, columnspacing=1.0)
fig.tight_layout(rect=(0, 0, 1, 0.8))
save(fig, 'fig_depth_D_miami')
print('done')
