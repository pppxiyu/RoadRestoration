"""Render the approved paired mechanism maps from unchanged cached daily data."""
from pathlib import Path
import csv
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SECTION = ROOT / 'outputs/experiments/behavior_evidence/paper_analysis'
T0 = {tuple(sorted((int(r['u']), int(r['v'])))): float(r['free_flow_time'])
      for r in csv.DictReader((ROOT/'data/siouxfalls_toy/network/edges.csv').open())}
INK = '#263238'
EMPTY = '#a3aab1'
FLOW = LinearSegmentedColormap.from_list('flow', ['#c2d8eb', '#6da4ce', '#2469a1', '#083b70'])
SPEED = LinearSegmentedColormap.from_list('speed', [
    (0, '#962f46'), (.25, '#ce5d31'), (.45, '#ecae60'),
    (.55, '#f2e8c5'), (.75, '#62aaa1'), (1, '#006b73')])
# Nonlinear colors with an original-unit, linear coordinate on the colorbar.
# The same transformed colormap is used by both maps and their colorbar.
SPEED_BASE = SPEED

def speed_color_coordinate(x):
    x = np.asarray(x)
    lo = 1 / (1 + np.exp(3.0))
    hi = 1 - lo
    return (1 / (1 + np.exp(-6.0 * (x - .5))) - lo) / (hi - lo)

SPEED = LinearSegmentedColormap.from_list(
    'speed_nonlinear_colors',
    SPEED_BASE(speed_color_coordinate(np.linspace(0, 1, 4097))), N=4097)

FLOW_MAX = 32000
FLOW_POWER = 1.6
def flow_fraction(q):
    return (q / FLOW_MAX) ** FLOW_POWER

def mean_time(frame):
    return sum(q*t for _, _, q, t in frame['links']) / sum(q for _, _, q, _ in frame['links'])

def width(q):
    return .6 + 17 * flow_fraction(q)

def select(name, mode, source):
    data = json.loads((source / (name+'.json')).read_text())
    action = data['actions']['a']
    candidates = []
    for i, (left, right) in enumerate(zip(action['fixed'], action['response'])):
        if left['day'] < action['completion']:
            continue
        metric = (right['total_demand'] - left['total_demand'] if mode == 'flow'
                  else mean_time(right) - mean_time(left))
        candidates.append((metric, i))
    _, i = max(candidates)
    return data, action, (action['fixed'][i], action['response'][i])

def arrow(ax, end, start, size=18):
    ax.annotate('', xy=end, xytext=start, arrowprops=dict(
        arrowstyle='simple,head_length=0.8,head_width=0.65,tail_width=0.18',
        facecolor=INK, edgecolor='none', mutation_scale=size,
        shrinkA=0, shrinkB=0), zorder=8)

def render(output_dir=ROOT / '.codex/reproductions/behavior_cases', input_dir=None):
    output_dir = Path(output_dir)
    source = Path(input_dir) if input_dir else SECTION / 'support/static_networks'
    output_dir.mkdir(parents=True, exist_ok=True)
    support = output_dir / 'support/static_networks'
    support.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'Arial', 'font.size': 22,
                         'figure.facecolor': 'white', 'savefig.facecolor': 'white'})
    fig = plt.figure(figsize=(24, 11.3))
    audit = []
    for group, (name, mode) in enumerate([('additional_flow', 'flow'), ('additional_congestion', 'speed')]):
        data, action, frames = select(name, mode, source)
        coordinates = np.array([n[1:] for n in data['nodes']])
        span = np.ptp(coordinates, axis=0)
        xy = (coordinates-coordinates.min(0)) / span[1]
        pos = {n[0]: xy[i] for i, n in enumerate(data['nodes'])}
        for side, frame in enumerate(frames):
            x = [.018, .258, .522, .762][2*group+side]
            ax = fig.add_axes([x, .272, .22, .548])
            values = []
            for eid, u, v in data['edges']:
                items = [(q, t) for a, b, q, t in frame['links'] if {a, b} == {u, v}]
                q = sum(q for q, _ in items)
                a, b = pos[u], pos[v]
                if not items:
                    color, lw = EMPTY, .8
                elif mode == 'flow':
                    assert q <= FLOW_MAX
                    color, lw = FLOW(flow_fraction(q)), width(q)
                else:
                    speed = sum(qi*T0[tuple(sorted((u,v)))]/ti for qi, ti in items)/q if q else 0
                    color, lw = SPEED(speed), 5.0
                ax.plot([a[0],b[0]], [a[1],b[1]], color=color, lw=lw,
                        solid_capstyle='round', zorder=2)
                values.append({'road':eid, 'flow':q})
            _, u, v = next(e for e in data['edges'] if e[0] == action['road'])
            direction = pos[v]-pos[u]
            normal = np.array([-direction[1], direction[0]])/np.linalg.norm(direction)
            mid = (pos[u]+pos[v])/2
            arrow(ax, mid+normal*.014, mid+normal*.077)
            ax.scatter(xy[:,0], xy[:,1], s=36, c='#596871', edgecolors='white', linewidths=.35, zorder=6)
            ax.set_aspect('equal')
            ax.set(xlim=(-.035, span[0]/span[1]+.035), ylim=(-.035, 1.035))
            ax.axis('off')
            cx = x+.11
            title = ('Exogenous' if side == 0 else 'Endogenous')+' travel demand\nenvironment'
            fig.text(cx, .928, title, ha='center', va='center', fontsize=27, linespacing=1.08)
            if mode == 'flow':
                summary = f"{frame['total_demand']:,.0f} trips/day"
            else:
                speed = 100*sum(q*T0[tuple(sorted((u,v)))]/t for u,v,q,t in frame['links'])/sum(q for _,_,q,_ in frame['links'])
                summary = f'{speed:.1f}% of free-flow speed'
            fig.text(cx, .857, '('+summary+')', ha='center', fontsize=27)
            audit.append({'case':name, 'setting':side, 'state':data['state_id'], 'road':action['road'], 'day':frame['day'], 'summary':summary, 'values':values})

        base = 0 if group == 0 else .504
        key = fig.add_axes([base+.257, .136, .226, .075])
        key.set(xlim=(0,1),ylim=(0,1));key.axis('off')
        arrow(key, (.10,.74), (.01,.74), 18)
        key.text(.15,.74, 'Selected road', va='center', fontsize=22)
        key.plot([.01,.10], [.23,.23], color=EMPTY, lw=.8)
        key.text(.15,.23, 'Roads without recorded flow', va='center', fontsize=22)
        if mode == 'flow':
            scale = fig.add_axes([base+.025,.136,.219,.075])
            scale.set(xlim=(0,1),ylim=(0,1));scale.axis('off')
            scale.text(.5,.88,'Road flow (trips/day)',ha='center',fontsize=22)
            for x, q in zip([.01,.35,.69],[10000,20000,30000]):
                scale.plot([x,x+.14],[.3,.3],color=FLOW(flow_fraction(q)),lw=width(q),solid_capstyle='butt')
                scale.text(x+.17,.3,f'{q//1000}k',va='center',fontsize=22)
        else:
            cax = fig.add_axes([base+.032,.158,.205,.023])
            cb = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0,100),cmap=SPEED), cax=cax, orientation='horizontal')
            cb.set_ticks([0,20,40,60,80,100]);cb.ax.tick_params(labelsize=19,length=4)
            cb.set_label('Road speed (% of free-flow speed)',fontsize=22,labelpad=9)
            cb.ax.xaxis.set_label_position('top');cb.outline.set_visible(False)
        heading = '(a) Lower congestion scenario' if group == 0 else '(b) Higher congestion scenario'
        metric = '115.1%' if group == 0 else '147.1%'
        fig.text(base+.245,.066,heading,ha='center',fontsize=28,fontweight='bold')
        fig.text(base+.245,.023,f'({metric} of normal travel time)',ha='center',fontsize=27)

    fig.savefig(output_dir/'paired_mechanism_cases.png', dpi=300)
    from matplotlib.transforms import Bbox
    # Export each pair without the composite's bottom scenario labels.
    for i, name in enumerate(('additional_flow', 'additional_congestion')):
        fig.savefig(output_dir/(name+'_static.png'), dpi=300,
                    bbox_inches=Bbox.from_bounds(i*12, .11*11.3, 12, .89*11.3))
    plt.close(fig)
    (support/'visual_encoding_audit.json').write_text(json.dumps({'panels':audit,
        'flow_encoding':'Shared power1.6 mapping; width=0.6+17*(q/32000)^1.6 pt and blue color coordinate=(q/32000)^1.6; legend uses original trips/day',
        'speed_encoding':'Endpoint-normalized logistic color-coordinate map, center50% slope6, embedded in the colormap; linear Normalize(0,100) keeps original-unit ticks evenly spaced; both maps use the same colormap',
        'data_unchanged':True,
        'source_sha256':{n:hashlib.sha256((source/(n+'.json')).read_bytes()).hexdigest() for n in ['additional_flow','additional_congestion']}},indent=2))

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--section', type=Path, default=SECTION)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    render(args.output or ROOT/'.codex/reproductions/behavior_cases', args.section/'support/static_networks')
