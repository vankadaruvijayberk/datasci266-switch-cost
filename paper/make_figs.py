"""Paper figures. Usage: python make_figs.py ../results/tables final2_"""
import sys, os
os.makedirs('figures', exist_ok=True)
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker

tables, prefix = sys.argv[1], sys.argv[2]
BLUE, ORANGE, GREY, INK = '#2a78d6', '#eb6834', '#8a8a86', '#3a3a38'
STYLE = {
    'gemma2b':      dict(color=BLUE,   ls='-',  mfc=BLUE,    label='Gemma 2B'),
    'gemma2b_it':   dict(color=BLUE,   ls='--', mfc='white', label='Gemma 2B inst.'),
    'qwen15b':      dict(color=ORANGE, ls='-',  mfc=ORANGE,  label='Qwen 1.5B'),
    'qwen15b_it':   dict(color=ORANGE, ls='--', mfc='white', label='Qwen 1.5B inst.'),
    'gemma2b_rand': dict(color=GREY,   ls=':',  mfc=GREY,    label='Gemma 2B, random init'),
    'qwen15b_rand': dict(color=GREY,   ls=':',  mfc='white', label='Qwen 1.5B, random init'),
}
CORPORA = [('miami', 'Miami'), ('siarad', 'Siarad'), ('patagonia', 'Patagonia'), ('lince', 'LinCE')]
plt.rcParams.update({'pdf.fonttype': 42, 'font.size': 7.5, 'font.family': 'serif', 'axes.edgecolor': INK, 'axes.linewidth': 0.6,
                     'xtick.color': INK, 'ytick.color': INK, 'axes.labelcolor': INK, 'text.color': INK})


def panel(ax, title):
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_title(title, fontsize=7.5)
    ax.grid(axis='y', color='#e4e4e0', lw=0.5)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)


def draw(ax, x, d, ycol, model):
    s = STYLE[model]
    ax.errorbar(x, d[ycol], yerr=[d[ycol] - d['lo'], d['hi'] - d[ycol]], color=s['color'], ls=s['ls'], lw=1.3,
                marker='o', ms=3.5, mfc=s['mfc'], mec=s['color'], mew=1.0, capsize=1.5, elinewidth=0.7, label=s['label'])


def finish(fig, axes, name, ncol, top, xlabel):
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=ncol, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.0), handlelength=3, columnspacing=1.2)
    fig.supxlabel(xlabel, fontsize=7.5, y=0.02)
    fig.tight_layout(rect=(0, 0.03, 1, top))
    fig.savefig(f'figures/{name}.pdf')
    plt.close(fig)


a = pd.read_csv(f'{tables}/{prefix}table_A_switch_cost.csv')
order = ['switched-into word', '1 after', '2 after', '3+ after']
F1 = [('gemma2b', dict(color=BLUE, ls='-', mfc=BLUE, marker='o', label='Gemma 2B')),
      ('gemma9b', dict(color=BLUE, ls='--', mfc='white', marker='s', label='Gemma 9B')),
      ('qwen15b', dict(color=ORANGE, ls='-', mfc=ORANGE, marker='o', label='Qwen 1.5B')),
      ('qwen7b', dict(color=ORANGE, ls='--', mfc='white', marker='s', label='Qwen 7B')),
      ('gemma2b_rand', dict(color=GREY, ls=':', mfc=GREY, marker='o', label='Gemma 2B, random init')),
      ('qwen15b_rand', dict(color=GREY, ls=':', mfc='white', marker='o', label='Qwen 1.5B, random init'))]
big = pd.read_csv('gen/large_distance.csv') if os.path.exists('gen/large_distance.csv') else None
fig, axes = plt.subplots(2, 2, figsize=(3.03, 1.95), sharex=True, sharey=True)
axes = axes.ravel()
for ax, (c, title) in zip(axes, CORPORA):
    panel(ax, title)
    for m, s in F1:
        src = (big[big.model == m] if big is not None else None) if m in ('qwen7b', 'gemma9b') else a[a.model == m]
        if src is None:
            continue
        d = src[src.corpus == c].set_index('distance').reindex(order)
        ax.errorbar(range(4), d.cost_bits, yerr=[d.cost_bits - d.lo, d.hi - d.cost_bits], color=s['color'], ls=s['ls'], lw=1.2,
                    marker=s['marker'], ms=3.2, mfc=s['mfc'], mec=s['color'], mew=0.9, capsize=1.5, elinewidth=0.7, label=s['label'])
    ax.set_xticks(range(4))
    ax.set_xticklabels(['0', '1', '2', '3+'])
fig.supylabel('Switch cost (bits)', fontsize=7.5, x=0.03)
finish(fig, axes, 'fig1_cost_by_distance', 2, 0.80, 'Words after the switch')

t = pd.read_csv(f'{tables}/{prefix}table_D_context.csv')
fig, axes = plt.subplots(1, 3, figsize=(3.03, 1.6), sharey=True)
for ax, (c, title) in zip(axes, CORPORA[:3]):
    panel(ax, title.split(' ')[0])
    for m in STYLE:
        d = t[(t.corpus == c) & (t.model == m)].sort_values('k').rename(columns={'extra_at_switch': 'v'})
        if len(d) and not m.endswith('_rand'):
            draw(ax, range(len(d)), d, 'v', m)
            ax.set_xticks(range(len(d)))
            ax.set_xticklabels(d.k.astype(int).astype(str))
axes[0].set_ylabel('Extra benefit at the\nswitched-into word (bits)')
finish(fig, axes, 'fig3_context', 2, 0.78, 'Earlier turns of the conversation shown')


lp = f'{tables}/{prefix}table_E_layers.csv'
if not os.path.exists(lp):
    lp = f'{tables}/e3_layers_from_logs.csv'
if os.path.exists(lp):
    L = pd.read_csv(lp, keep_default_na=False)
    for col in ('change', 'lo', 'hi'):
        L[col] = L[col].astype(float)
    NUL = L[L.direction == 'null'] if 'direction' in L.columns else L.iloc[:0]
    if 'direction' in L.columns:
        L = L[L.direction == 'real']
    SC = {'all': ('-', 'o', 'all context tokens'), 'earlier': ('--', 's', 'all but the final position'), 'last': (':', '^', 'final position only')}
    fig, axes = plt.subplots(1, 4, figsize=(6.3, 1.55))
    for ax, (c, title) in zip(axes, CORPORA):
        panel(ax, title)
        for m, col, fam in (('gemma2b', BLUE, 'Gemma base'), ('qwen15b', ORANGE, 'Qwen base')):
            nd = NUL[(NUL.corpus == c) & (NUL.model == m) & (NUL.scope == 'all')].sort_values('depth')
            if len(nd):
                ax.plot(nd.depth, nd.change, color=GREY, ls='-', lw=0.9)
            for sc, (ls, mk, lab) in SC.items():
                d = L[(L.corpus == c) & (L.model == m) & (L.scope == sc)].sort_values('depth')
                ax.errorbar(d.depth, d.change, yerr=[d.change - d.lo, d.hi - d.change], color=col, ls=ls, lw=1.2, marker=mk, ms=3,
                            mfc=col if sc == 'all' else 'white', mec=col, mew=0.9, capsize=1.2, elinewidth=0.6, label=f'{fam}, {lab}')
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=3, integer=True))
    axes[0].set_ylabel('Change in surprisal of the\nswitched-into word (bits)')
    from matplotlib.lines import Line2D
    H = [Line2D([], [], color=BLUE, lw=1.6, label='Gemma 2B'),
         Line2D([], [], color=ORANGE, lw=1.6, label='Qwen 1.5B'),
         Line2D([], [], color=INK, ls='-', marker='o', ms=3, mfc=INK, lw=1.2, label='all context tokens'),
         Line2D([], [], color=INK, ls='--', marker='s', ms=3, mfc='white', lw=1.2, label='all but the final position'),
         Line2D([], [], color=INK, ls=':', marker='^', ms=3, mfc='white', lw=1.2, label='final position only'),
         Line2D([], [], color=GREY, lw=0.9, label='null direction, all tokens')]
    fig.legend(handles=H, loc='upper center', ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.0), handlelength=3.2, columnspacing=1.4)
    fig.supxlabel('Layer of the intervention (% of depth)', fontsize=7.5, y=0.02)
    fig.tight_layout(rect=(0, 0.03, 1, 0.84))
    fig.savefig('figures/fig2_depth.pdf'); plt.close(fig)
    print('wrote fig2_depth')
