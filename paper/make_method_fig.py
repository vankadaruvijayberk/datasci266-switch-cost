"""Method schematic."""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

INK, GREY, LIGHT, ACC = '#2f2f2d', '#8a8a86', '#e6e6e2', '#1b8a7a'
plt.rcParams.update({'pdf.fonttype': 42, 'font.size': 7.5, 'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'text.color': INK})
W, H = 6.3, 1.78
fig = plt.figure(figsize=(W, H))
axA = fig.add_axes([0.000, 0.0, 0.330, 1.0]); axB = fig.add_axes([0.345, 0.0, 0.385, 1.0]); axC = fig.add_axes([0.745, 0.0, 0.255, 1.0])
for ax in (axA, axB, axC):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')

def box(ax, x, y, w, h, text, fc='white', ec=INK, lw=0.8, bold=False, size=7.5, color=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.003,rounding_size=0.012', fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=size, fontweight='bold' if bold else 'normal', color=color)

def arrow(ax, a, b, color=INK, lw=0.9, style='->', rad=0.0, ls='-', ms=7):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, linestyle=ls,
                                 connectionstyle=f'arc3,rad={rad}', shrinkA=0, shrinkB=0))

def title(ax, t):
    ax.text(0.0, 0.985, t, fontsize=8, fontweight='bold', va='top')

title(axA, '(a) Switch cost, Eqs. (1) and (2)')
words = ['he', 'calls', 'it', 'la', 'pasta', 'esa']
tags = ['eng', 'eng', 'eng', 'spa', 'spa', 'spa']
ks = ['excl.', '–', '–', '0', '1', '2']
ind = ['', 'ref.', 'ref.', '$D^0$', '$D^1$', '$D^2$']
x0, w, gap = 0.14, 0.128, 0.015
rows = [('word', 0.74), ('$y_i$', 0.585), ('$k_i$', 0.465), ('term', 0.345)]
for lab, y in rows:
    axA.text(0.0, y, lab, fontsize=8, va='center')
for i, (wd, tg, k, d) in enumerate(zip(words, tags, ks, ind)):
    x = x0 + i * (w + gap); sw = k == '0'; ex = k == 'excl.'
    box(axA, x, 0.69, w, 0.10, wd, fc=LIGHT if tg == 'spa' else 'white', lw=1.6 if sw else 0.7, bold=sw, size=7.5)
    if ex:
        axA.add_patch(FancyBboxPatch((x, 0.69), w, 0.10, boxstyle='round,pad=0.003,rounding_size=0.012', fc='none', ec='white', lw=0.9, ls=(0, (1.5, 1.5))))
    axA.text(x + w / 2, 0.585, tg, ha='center', va='center', fontsize=7.5)
    axA.text(x + w / 2, 0.465, k, ha='center', va='center', fontsize=8, fontweight='bold' if sw else 'normal', style='italic' if ex else 'normal')
    axA.text(x + w / 2, 0.345, d, ha='center', va='center', fontsize=8.5 if d.startswith('$') else 7.5)
yb = 0.17
box(axA, 0.0, yb - 0.055, 0.25, 0.11, 'surprisal $s_i$', size=7.5)
box(axA, 0.36, yb - 0.055, 0.29, 0.11, 'regression', size=7)
box(axA, 0.76, yb - 0.055, 0.24, 0.11, 'cost $\\beta_0$', size=7.5, lw=1.4)
arrow(axA, (0.25, yb), (0.36, yb)); arrow(axA, (0.65, yb), (0.76, yb))
axA.text(0.125, yb - 0.085, 'Eq. (1)', ha='center', va='top', fontsize=7, color=GREY)
axA.text(0.505, yb - 0.085, 'Eq. (2)', ha='center', va='top', fontsize=7, color=GREY)
axA.text(0.88, yb - 0.085, 'coef. of $D^0$', ha='center', va='top', fontsize=7, color=GREY)

title(axB, '(b) Intervention inside the model, Eq. (4)')
cols = [0.05, 0.19, 0.33, 0.47, 0.61, 0.75]
labs = ['first', '$x$', '$x$', '$\\cdots$', '$x$', '$x$']
yb0, ytop, yl = 0.29, 0.82, 0.52
for i, (x, lab) in enumerate(zip(cols, labs)):
    axB.plot([x, x], [yb0 + 0.05, ytop], color=LIGHT if i else '#f0f0ee', lw=4.2, solid_capstyle='butt', zorder=0)
    box(axB, x - 0.055, yb0 - 0.05, 0.11, 0.09, lab, fc='white', ec=INK, size=7.5)
    if i == 0:
        axB.add_patch(FancyBboxPatch((x - 0.055, yb0 - 0.05), 0.11, 0.09, boxstyle='round,pad=0.003,rounding_size=0.012', fc='none', ec='white', lw=0.9, ls=(0, (1.5, 1.5))))
axB.plot([0.0, 0.83], [yl, yl], color=INK, lw=0.6, ls=(0, (3, 2)))
axB.text(0.0, yl + 0.025, 'layer $\\ell$', fontsize=8, va='bottom')
axB.text(0.0, ytop + 0.02, 'layer $L$', fontsize=8, va='bottom')
for i, x in enumerate(cols):
    if i == 0:
        axB.plot([x], [yl], 's', ms=5, mfc='white', mec=INK, mew=0.7)
    else:
        axB.plot([x], [yl], 's', ms=5.5, mfc=ACC, mec=ACC)
axB.text(0.415, yl - 0.035, '$\\mathbf{h}\\leftarrow\\mathbf{h}-(1-m)\\,c\\,\\mathbf{u}_\\ell$', ha='center', va='top', fontsize=8.5, color=ACC)
for x in (cols[2], cols[4]):
    arrow(axB, (x, yl + 0.09), (cols[5] - 0.012, yl + 0.21), color=INK, lw=0.7, rad=-0.25, ms=6)
axB.text(0.30, yl + 0.19, 'attention', ha='center', va='bottom', fontsize=7)
box(axB, 0.80, ytop - 0.03, 0.13, 0.11, '$w_t$', lw=1.6, size=8)
arrow(axB, (cols[5], ytop), (0.80, ytop + 0.025), rad=-0.35)
axB.text(0.865, ytop - 0.055, '$s_t^{\\mathrm{int}}$ vs. $s_t$', ha='center', va='top', fontsize=8)
def br(xa, xb, y, text, color=INK):
    axB.plot([xa, xa, xb, xb], [y + 0.025, y, y, y + 0.025], color=color, lw=0.8)
    axB.text((xa + xb) / 2, y - 0.02, text, ha='center', va='top', fontsize=7, color=color)
br(cols[1] - 0.05, cols[4] + 0.05, 0.175, 'earlier positions')
br(cols[5] - 0.05, cols[5] + 0.05, 0.175, 'final')
axB.text(0.0, 0.0, 'Moved: all of $C$, earlier only, or final only.', fontsize=7, va='bottom')

title(axC, '(c) One token at layer $\\ell$')
y0, hx = 0.42, 0.63
axC.annotate('', xy=(0.99, y0), xytext=(0.01, y0), arrowprops=dict(arrowstyle='->', color=INK, lw=0.8))
axC.text(0.99, y0 + 0.035, '$\\mathbf{u}_\\ell$', ha='right', va='bottom', fontsize=9)
for x, lab, fc in ((0.12, '$\\boldsymbol{\\mu}^A_\\ell$', 'white'), (0.88, '$\\boldsymbol{\\mu}^B_\\ell$', LIGHT)):
    axC.plot([x], [y0], 'o', ms=5, mfc=fc, mec=INK, mew=0.9)
    axC.text(x, y0 - 0.05, lab, ha='center', va='top', fontsize=9)
axC.plot([0.5, 0.5], [y0 - 0.04, y0 + 0.04], color=INK, lw=0.9)
axC.text(0.5, y0 - 0.05, '$\\mathbf{o}_\\ell$', ha='center', va='top', fontsize=9)
axC.plot([hx], [y0], 's', ms=5.5, mfc=ACC, mec=ACC, zorder=3)
arrow(axC, (hx, y0 + 0.02), (1 - hx, y0 + 0.02), color=ACC, rad=0.6)
axC.plot([1 - hx], [y0], 's', ms=5.5, mfc='white', mec=ACC, mew=1.0, zorder=3)
arrow(axC, (hx - 0.01, y0 - 0.02), (0.505, y0 - 0.02), color=INK, ls=(0, (2, 1.5)))
axC.annotate('', xy=(hx, y0 - 0.19), xytext=(0.5, y0 - 0.19), arrowprops=dict(arrowstyle='<->', color=INK, lw=0.6, shrinkA=0, shrinkB=0))
axC.text((hx + 0.5) / 2, y0 - 0.21, '$c$', ha='center', va='top', fontsize=8)
pos = axC.get_position(); ratio = (pos.width * W) / (pos.height * H)
ny = 2 * (hx - 0.5) * ratio
arrow(axC, (hx, y0), (hx, y0 + ny), color=GREY)
axC.plot([hx], [y0 + ny], 's', ms=5, mfc='white', mec=GREY, mew=0.9)
axC.text(hx + 0.05, y0 + ny - 0.01, 'null flip\nalong $\\mathbf{u}^0_\\ell$', ha='left', va='center', fontsize=8, color=GREY)
axC.text(0.0, 0.86, 'flip $m=-1$: $c\\to-c$', fontsize=8, va='center', color=ACC)
axC.text(0.0, 0.77, 'midpoint $m=0$: $c\\to0$ (dashed)', fontsize=7.5, va='center', color=INK)
axC.text(0.0, 0.0, 'Null flip: same length $2c$.', fontsize=7, va='bottom')
os.makedirs('figures', exist_ok=True)
fig.savefig('figures/fig_method.pdf')
print('wrote fig_method')
