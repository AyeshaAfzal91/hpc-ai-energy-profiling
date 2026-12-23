"""Move panel sub-captions '(a) ...' from the top (axes title) to below the x-axis label."""
def bottom_subcaptions(fig):
    for ax in fig.axes:
        for loc in ('center', 'left', 'right'):
            t = ax.get_title(loc=loc)
            if t.strip().startswith('('):
                ax.set_title('', loc=loc)
                xl = ax.get_xlabel()
                ax.set_xlabel((xl + '\n' if xl else '') + t)
                break
    return fig


def save_panels(fig, base, pad=0.03):
    """Save each lettered panel '(x) ...' as base_x.pdf (title removed, kept for the LaTeX subcaption),
    and the whole figure as base.pdf. Returns {letter: subcaption}."""
    import json, os, re
    caps = {}
    for ax in fig.axes:
        for loc in ('center', 'left', 'right'):
            t = ax.get_title(loc=loc).strip()
            m = re.match(r'^\((\w)\)\s*(.*)$', t)
            if m:
                ax.set_title('', loc=loc); caps[m.group(1)] = (ax, m.group(2)); break
    fig.savefig(base + '.pdf')
    if not caps:
        return {}
    out = {}
    axes = list(fig.axes)
    for k, (ax, txt) in sorted(caps.items()):
        vis = [o.get_visible() for o in axes]
        for o in axes:
            o.set_visible(o is ax)
        fig.savefig(f'{base}_{k}.pdf', bbox_inches='tight', pad_inches=pad)
        for o, v in zip(axes, vis):
            o.set_visible(v)
        out[k] = txt
    js = os.path.join(os.path.dirname(base), 'subcaptions.json')
    try: d = json.load(open(js))
    except Exception: d = {}
    d[os.path.basename(base)] = out; json.dump(d, open(js, 'w'), indent=1)
    return out


def save_panels_fixed(fig, base, pad=0.03, left=0.16, right=0.97):
    """Like save_panels, but every panel PDF spans the full figure width with the same axes margins,
    so panels of different figures share scale and align when stacked at equal width."""
    import re
    from matplotlib.transforms import Bbox
    fig.subplots_adjust(left=left, right=right)
    caps = {}
    for ax in fig.axes:
        for loc in ('center', 'left', 'right'):
            t = ax.get_title(loc=loc).strip(); m = re.match(r'^\((\w)\)\s*(.*)$', t)
            if m: ax.set_title('', loc=loc); caps[m.group(1)] = ax; break
    fig.canvas.draw(); r = fig.canvas.get_renderer(); W = fig.get_figwidth(); out = {}
    for k, ax in sorted(caps.items()):
        tb = ax.get_tightbbox(r).transformed(fig.dpi_scale_trans.inverted())
        for o in fig.axes: o.set_visible(o is ax)
        if tb.x0 < 0 or tb.x1 > W: print('WARNING panel', k, 'exceeds width', round(tb.x0, 2), round(tb.x1, 2), W)
        fig.savefig(f'{base}_{k}.pdf', bbox_inches=Bbox([[0, tb.y0 - pad], [W, tb.y1 + pad]]))
        fig.savefig(f'/tmp/{base.split("/")[-1]}_{k}.png', dpi=250, bbox_inches=Bbox([[0, tb.y0 - pad], [W, tb.y1 + pad]]))
        for o in fig.axes: o.set_visible(True)
        out[k] = (round(tb.x0, 2), round(tb.x1, 2))
    return out
