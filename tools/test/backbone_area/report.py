"""One ResNet+FPN figure. Fit a continuous floor-linear curve to all measurements' shape medians."""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


def read_shapes(run):
    manifest = json.loads((run/'manifest.json').read_text())
    complete = json.loads((run/'complete.json').read_text())
    expected = {(s['h'], s['w']) for s in manifest['shapes']}
    groups = defaultdict(list)
    seen = set()
    with (run/'raw.csv').open() as handle:
        for r in csv.DictReader(handle):
            h, w = int(r['h']), int(r['w'])
            sample = (h, w, r['scene'], r['frame'], r['repeat'], int(r['camera']))
            if sample in seen:
                raise ValueError(f"Duplicate camera sample: {sample}")
            seen.add(sample)
            value = float(r['resnet_fpn_ms'])
            if not (math.isfinite(value) and value > 0 and int(r['pixels']) == h*w):
                raise ValueError(f"Invalid measurement for {sample}")
            groups[h, w].append(value)
    if len(seen) != complete['camera_rows'] or set(groups) != expected:
        raise ValueError("Run is incomplete or shape manifest and raw.csv disagree")
    rows = []
    for h, w in sorted(groups, key=lambda hw: (hw[0]*hw[1], hw)):
        d = math.gcd(h, w)
        values = groups[h, w]
        rows.append(dict(h=h, w=w, area_px=h*w, width_to_height=w/h,
                         ratio=f'{w//d}:{h//d}', samples=len(values),
                         resnet_fpn_median_ms=float(np.median(values))))
    return rows


def fit_floor_linear(x, y):
    # x in megapixels. Evaluate the continuous least-squares optimum on each
    # possible interval. Between training areas, an interior optimum joins the
    # left-hand mean to the independently fitted right-hand line.
    unique = np.unique(x)
    if len(unique) < 4:
        raise ValueError('At least four distinct areas required')
    knots = list(unique[1:-1])
    for lo, hi in zip(unique[1:-2], unique[2:-1]):
        mask = x > lo
        slope, intercept = np.polyfit(x[mask], y[mask], 1)
        if abs(slope) > 1e-12:
            cross = (np.mean(y[~mask]) - intercept) / slope
            if lo < cross < hi:
                knots.append(float(cross))
    best = None
    for knee in knots:
        z = np.maximum(0, x-knee)
        design = np.column_stack((np.ones_like(x), z))
        floor, slope = np.linalg.lstsq(design, y, rcond=None)[0]
        errors = y - (floor + slope*z)
        sse = float(errors @ errors)
        if best is None or sse < best[0]:
            best = (sse, float(knee), float(floor), float(slope))
    sse, knee, floor, slope = best
    sst = float(np.sum((y - np.mean(y))**2))
    return dict(model='floor_linear', points=len(x), floor_ms=floor,
                knee_px=knee*1e6, slope_ms_per_mpix=slope,
                r2_all_points=(1-sse/sst if sst else None), rmse_all_points_ms=math.sqrt(sse/len(x)))


def place_labels(ax, dots, rows):
    """Lay out exact W:H labels in display pixels; use leader lines for displaced labels."""
    from matplotlib.font_manager import FontProperties
    renderer = ax.figure.canvas.get_renderer()
    font = FontProperties(size=8)
    xy = ax.transData.transform(dots)
    boxes = []
    bounds = ax.get_window_extent()
    placed = []
    # Label crowded areas first while screen space is available.
    distances = np.sum((xy[:,None,:] - xy[None,:,:])**2, axis=2)
    np.fill_diagonal(distances, np.inf)
    for index in np.argsort(np.min(distances,axis=1), kind='stable'):
        px, py = xy[index]
        label = rows[index]['ratio']
        width = renderer.get_text_width_height_descent(label, font, False)[0] + 6
        height = renderer.points_to_pixels(10) + 3
        best = None
        for radius in (11, 23, 37, 55, 78, 105, 140, 180, 240, 320):
            for angle in (70, -70, 110, -110, 40, -40, 140, -140, 0, 180, 90, -90):
                rad = math.radians(angle)
                cx = px + math.cos(rad)*(radius+width/2)
                cy = py + math.sin(rad)*(radius+height/2)
                l, r, b, t = cx-width/2, cx+width/2, cy-height/2, cy+height/2
                if l < bounds.x0 or r > bounds.x1 or b < bounds.y0 or t > bounds.y1:
                    continue
                overlaps = sum(l<r2 and r>l2 and b<t2 and t>b2 for l2,r2,b2,t2 in boxes)
                covered = np.count_nonzero((xy[:,0]>l-4)&(xy[:,0]<r+4)&(xy[:,1]>b-4)&(xy[:,1]<t+4))
                score = 1000*(overlaps+covered)+radius
                if best is None or score < best[0]:
                    best = (score, (l,r,b,t), cx, cy)
            if best is not None and best[0] < 1000:
                break
        if best is not None:
            _, box, cx, cy = best
            boxes.append(box)
            placed.append((index, cx-px, cy-py))
        else:
            placed.append((index, 0, 10))
    for index, dx, dy in placed:
        offset_pts = 72 / ax.figure.dpi
        ax.annotate(rows[index]['ratio'], dots[index],
                    xytext=(dx*offset_pts, dy*offset_pts), textcoords='offset points',
                    ha='center', va='center', fontsize=8, color='#263442',
                    arrowprops=dict(arrowstyle='-',color='#839198',lw=.55,shrinkA=1,shrinkB=4),
                    zorder=2)


def report(run, dest, labels=True):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = read_shapes(run)
    x = np.array([r['area_px']/1e6 for r in rows])
    y = np.array([r['resnet_fpn_median_ms'] for r in rows])
    fit = fit_floor_linear(x,y)
    dest.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(14,8),dpi=130)
    fig.subplots_adjust(left=.075,right=.895,top=.91,bottom=.13)
    cax = fig.add_axes([.916,.25,.012,.48])
    ratios = np.array([r['width_to_height'] for r in rows])
    scale = max(1,math.ceil(np.max(np.abs(np.log2(ratios)))))
    points = ax.scatter(x,y,c=np.log2(ratios),cmap='coolwarm',vmin=-scale,vmax=scale,
                        s=39,edgecolors='#253649',linewidths=.55,zorder=4)
    bar = fig.colorbar(points,cax=cax)
    ticks = np.arange(-scale,scale+1)
    bar.set_ticks(ticks)
    bar.set_ticklabels([f'1:{2**(-int(t))}' if t<0 else f'{2**int(t)}:1' for t in ticks])
    cax.set_title('W:H',fontsize=10)
    k = fit['knee_px']/1e6
    grid = np.array([x.min(),k,x.max()])
    ax.plot(grid,fit['floor_ms']+fit['slope_ms_per_mpix']*np.maximum(0,grid-k),
            color='#183642',linewidth=1.8,zorder=1,label='Floor-linear fit (all points)')
    ax.set(title=f'ResNet + FPN latency across {len(rows)} input shapes',
           xlabel='Single-camera input area (megapixels)',ylabel='Median ResNet + FPN latency (ms)')
    ax.grid(axis='y',alpha=.2)
    ax.margins(x=.045,y=.16)
    fig.text(.075,.035,'Dot = one measured shape   |   ' +
             ('Labels and colors = width : height' if labels else 'Color = width : height'),
             fontsize=10)
    fig.legend(loc='lower right',bbox_to_anchor=(.898,.017),frameon=False)
    fig.canvas.draw()
    if labels:
        place_labels(ax,np.column_stack((x,y)),rows)
    fig.savefig(dest/'area_latency.png',dpi=220)
    plt.close(fig)
    with (dest/'shapes.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (dest/'fit.json').write_text(json.dumps(fit,indent=2,allow_nan=False)+'\n')
    r2 = fit['r2_all_points']
    msg = (f"ResNet+FPN | floor_linear | all {len(rows)} shapes\n"
           f"floor = {fit['floor_ms']:.3f} ms, knee = {fit['knee_px']:.0f} pixels, "
           f"slope = {fit['slope_ms_per_mpix']:.3f} ms/MPix\n"
           f"All-point descriptive R2 = {format(r2,'.5f') if r2 is not None else 'undefined'}, "
           f"RMSE = {fit['rmse_all_points_ms']:.3f} ms\n")
    (dest/'summary.txt').write_text(msg)
    print(msg, end='')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--color-only',action='store_true',help='Hide text labels on the same figure')
    args = parser.parse_args()
    report(args.run, args.output_dir or args.run, not args.color_only)
