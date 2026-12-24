"""Flowchart parts in the style of the authors' original workflow figure: filled boxes, white Arial text, thin black connectors."""
import os, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
plt.rcParams.update({'font.family': 'Arial', 'pdf.fonttype': 42}); CM = 1/2.54
FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figures')
NAVY, DGREEN, GREEN, OLIVE, SLATE, BLUE, PURPLE, TEAL, MAROON = '#003366', '#03301A', '#006633', '#525200', '#283D36', '#1C466B', '#5A4A78', '#00403F', '#6B2C2C'
def canvas(w, h):
    f = plt.figure(figsize=(w*CM, h*CM)); a = f.add_axes([0, 0, 1, 1]); a.set_xlim(0, w); a.set_ylim(h, 0); a.axis('off'); return f, a
def box(a, x, y, w, h, t, c, fs=8):
    a.add_patch(Rectangle((x, y), w, h, fc=c, ec='k', lw=0.8, zorder=3)); tx = a.text(x+w/2, y+h/2, t, color='w', fontsize=fs, ha='center', va='center', linespacing=1.15, zorder=4)
    b = tx.get_window_extent(a.figure.canvas.get_renderer()); W = b.width/a.figure.dpi/CM; Hh = b.height/a.figure.dpi/CM
    if W > w-0.12 or Hh > h-0.06: print('TIGHT', repr(t), round(W, 2), w, round(Hh, 2), h)
def line(a, *p): a.plot([q[0] for q in p], [q[1] for q in p], color='k', lw=0.8, solid_capstyle='butt', solid_joinstyle='miter', zorder=2)
def arrow(a, p, q): a.annotate('', q, p, arrowprops=dict(arrowstyle='-|>,head_width=0.16,head_length=0.36', lw=0.8, color='k', shrinkA=0, shrinkB=0, mutation_scale=10), zorder=2)
def save(f, n, dpi=600):
    from PIL import Image
    p = os.path.join(FIG, n+'.png'); f.savefig(p, dpi=dpi); im = Image.open(p).convert('RGB'); im.save(p, dpi=(dpi, dpi), optimize=True); print(n, im.size)
