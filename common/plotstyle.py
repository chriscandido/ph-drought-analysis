"""One look for every figure: font sizes, colours and the small helpers all notebooks use.

Call :func:`apply` once per notebook.  Figures then take their text sizes from matplotlib's rcParams; the few
places that need an explicit size (annotations, map labels) use the tiers in :data:`FS`, never a raw number.
Colours come from the constants below so a factor, a class or a detection outcome has the same colour in
every figure.
"""
import os

import matplotlib as mpl
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from common import factors

#: font-size tiers (points)
FS = {'small': 12, 'tick': 13, 'label': 15, 'title': 16, 'suptitle': 20, 'annot': 12}

#: one colour per drought factor (colour-blind safe, distinguishable in grey scale)
FACTOR_COLORS = {
    'Meteorological': '#4A7FC1',
    'Hydrological':   '#7EC3E8',
    'Soil Moisture':  '#F0C33C',
    'Evaporative':    '#2FA39A',
    'Thermal':        '#D9534F',
    'Vegetation':     '#6FA550',
    'Unclassified':   '#9B9B9B',
}

DROUGHT, NORMAL = '#D55E00', '#4A7FC1'                    # reported class
TP, FN, FP, TN = '#2E7D32', '#D55E00', '#F0C33C', '#4A7FC1'   # detection outcomes
SELECTED, FILTERED = '#2E7D32', '#B0B0B0'                 # passed / did not pass the selection
NEUTRAL, GRID, NO_DATA, INK = '#7F7F7F', '#BBBBBB', '#E8E8E8', '#222222'
EXCLUDED, NOT_SCORED = '#C9C9C9', '#F2E6B3'       # province below the damage cut-off; labelled but CADI not computed
TAG_COLORS = {'TP — Detected': TP, 'FN — Missed Drought': FN, 'FP — False Alarm': FP, 'TN — Correct Normal': TN}

#: model -> (colour, linewidth, linestyle) in every comparison figure
MODEL_STYLE = {'CADI': (DROUGHT, 2.4, '-'), 'province_frequency': (NEUTRAL, 1.6, '--'),
               'equal_weight': (FACTOR_COLORS['Vegetation'], 1.6, '-.'), 'SPI_3': (NORMAL, 1.6, ':'),
               # stand-alone benchmark indices (validation.BENCHMARK_INDICES)
               'SPEI_3': ('#1F3F73', 1.6, ':'), 'EDDI_3': (FACTOR_COLORS['Evaporative'], 1.6, ':'),
               'VHI': ('#3B6E2A', 1.6, ':'), 'PDSI': ('#8C6D1F', 1.6, ':'), 'SVTR': ('#7A3E9D', 1.6, ':')}

CMAP_SEQ, CMAP_DIV, CMAP_AUC, CMAP_COUNT = 'Reds', 'RdBu_r', 'RdYlGn', 'Blues'

REPORT_DIR = None        # set by the notebook; `save` writes there


def apply():
    """Set the global matplotlib style (large, sans-serif, white background, vector-friendly fonts)."""
    mpl.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'font.size': FS['tick'], 'axes.titlesize': FS['title'], 'axes.labelsize': FS['label'],
        'xtick.labelsize': FS['tick'], 'ytick.labelsize': FS['tick'], 'legend.fontsize': FS['small'],
        'figure.titlesize': FS['suptitle'], 'figure.titleweight': 'bold', 'figure.facecolor': 'white',
        'axes.facecolor': 'white', 'axes.linewidth': 0.9, 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'legend.frameon': False,
        'lines.linewidth': 2.0, 'figure.dpi': 110, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
        'savefig.facecolor': 'white', 'pdf.fonttype': 42, 'ps.fonttype': 42,
    })


def factor_color(name):
    """Colour of a factor, or of the factor an indicator belongs to."""
    return FACTOR_COLORS.get(name, FACTOR_COLORS.get(factors.factor_of(name), NEUTRAL))


def clean_axes(ax):
    ax.set_facecolor('white')
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    return ax


def panel_label(ax, text):
    ax.set_title(text, loc='left', fontweight='bold', fontsize=FS['title'])


def factor_legend(target, names, **kw):
    """Legend of factor colour swatches on an axes or a figure."""
    handles = [Patch(facecolor=factor_color(n), edgecolor='black', linewidth=0.4, label=n)
               for n in dict.fromkeys(names)]
    kw.setdefault('fontsize', FS['small'])
    return target.legend(handles=handles, **kw)


def class_legend(target, **kw):
    handles = [Line2D([0], [0], color=DROUGHT, lw=3, label='Drought'), Line2D([0], [0], color=NORMAL, lw=3, label='Normal')]
    return target.legend(handles=handles, **kw)


def label_bars(ax, y, names):
    """Indicator names on the y axis, each preceded by a swatch in its factor colour."""
    from matplotlib.transforms import ScaledTranslation
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.tick_params(axis='y', pad=22)
    shift = ax.get_yaxis_transform() + ScaledTranslation(-0.13, 0, ax.figure.dpi_scale_trans)
    for yy, name in zip(y, names):
        ax.plot(0, yy, marker='s', markersize=10, color=factor_color(name), transform=shift, clip_on=False,
                markeredgecolor='black', markeredgewidth=0.4)


def map_axes(ax):
    """Blank axes for maps: no spines, ticks or frame, equal aspect."""
    ax.set_facecolor('white')
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect('equal')
    return ax


def save(fig, name, directory=None):
    """Write ``name`` as PNG (and PDF) into the report directory; returns the PNG path."""
    directory = directory or REPORT_DIR
    if directory is None:
        return None
    os.makedirs(directory, exist_ok=True)
    stem = os.path.join(directory, name)
    fig.savefig(f'{stem}.png')
    fig.savefig(f'{stem}.pdf')
    return f'{stem}.png'
