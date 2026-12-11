"""Plans use y0,x0,y1,x1 in original image pixels, grouped within one camera."""
from collections import defaultdict
from functools import lru_cache
from typing import NamedTuple


class Tile(NamedTuple):
    core: tuple
    source: tuple


def ceildiv(n, d):
    return -(-n // d)


def bounds(boxes):
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))


def components(ids, rows, cols):
    left = set(ids)
    while left:
        seed = min(left)
        left.remove(seed)
        stack, cells = [seed], []
        while stack:
            t = stack.pop()
            cells.append(t)
            y, x = divmod(t, cols)
            for r, c in ((y-1,x),(y+1,x),(y,x-1),(y,x+1)):
                v = r*cols+c
                if 0 <= r < rows and 0 <= c < cols and v in left:
                    left.remove(v)
                    stack.append(v)
        yield cells


def shape(tile):
    y,x,r,c = tile.source
    return r-y,c-x


def key(group):
    return len(group), max(shape(t)[0] for t in group), max(shape(t)[1] for t in group)


def packed(groups, cap):
    return tuple(tuple(g[i:i+cap]) for g in groups for i in range(0, len(g), cap))


@lru_cache(maxsize=8192)
def candidates(H,W,rows,cols,ids,halo,cap):
    if not ids or min(H,W,rows,cols,cap) < 1 or halo < 0:
        raise ValueError("invalid ROI workload")
    ph,pw = H//rows,W//cols
    def box(cells):
        ys,xs = zip(*(divmod(t, cols) for t in cells))
        return (min(ys)*ph//32*32,min(xs)*pw//32*32,
                min(H,ceildiv((max(ys)+1)*ph,32)*32),
                min(W,ceildiv((max(xs)+1)*pw,32)*32))
    if min(ids)<0 or max(ids)>=rows*cols:
        raise ValueError("patch outside grid")
    union = box(ids)
    # Merge overlapping component bboxes: every output pixel has one writer.
    boxes = []
    for cells in components(ids, rows,cols):
        b = box(cells)
        i = 0
        while i < len(boxes):
            a = boxes[i]
            if b[0]<a[2] and a[0]<b[2] and b[1]<a[3] and a[1]<b[3]:
                b = bounds([b, boxes.pop(i)])
                i = 0
            else:
                i += 1
        boxes.append(b)
    # Anchor FPN sampling phase to the native enclosing crop (P3..P6).
    uy,ux,ur,uc = union
    def context(b):
        y,x,r,c = b
        return (max(uy,uy+(y-uy-halo)//64*64), max(ux,ux+(x-ux-halo)//64*64),
                min(ur,uy+ceildiv(r-uy+halo,64)*64), min(uc,ux+ceildiv(c-ux+halo,64)*64))
    tiles = [Tile(b,context(b)) for b in sorted(boxes)]
    sizes = defaultdict(list)
    for t in tiles:
        sizes[shape(t)].append(t)
    plans = {"union": ((Tile(union,union),),),
             "serial": tuple((t,) for t in tiles),
             "maxbatch": packed([tiles],cap),
             "bucket": packed(sizes.values(),cap)}
    # Dependency expansion often connects all ROIs. Cover the occupied 32-pixel
    # cells with disjoint rectangles even when the footprint is one component.
    boxes_by_row = defaultdict(set)
    for cell in ids:
        y,x,r,c = box((cell,))
        for line in range(y//32,ceildiv(r,32)):
            boxes_by_row[line].update(range(x//32,ceildiv(c,32)))
    strips = []
    open_rows = {}
    for line in range(uy//32,ceildiv(ur,32)+1):
        spans = []
        for column in sorted(boxes_by_row.get(line,())):
            if spans and spans[-1][1]==column:
                spans[-1]=(spans[-1][0],column+1)
            else:
                spans.append((column,column+1))
        current=set(spans)
        for span in sorted(open_rows.keys()-current):
            start=open_rows.pop(span)
            b=(start*32,span[0]*32,min(H,line*32),min(W,span[1]*32))
            strips.append(Tile(b,context(b)))
        for span in spans:
            open_rows.setdefault(span,line)
    by_shape=defaultdict(list)
    for t in strips:
        by_shape[shape(t)].append(t)
    plans["strips"]=packed(by_shape.values(),cap)
    return union, plans


def slices(tile, union, stride, native_stride, canvas_hw):
    cy,cx,cr,cc = tile.core
    sy,sx,_,_ = tile.source
    uy,ux,_,_ = union
    y,x = (sy-uy)//stride,(sx-ux)//stride
    a,b = ceildiv(cy-uy,stride),ceildiv(cx-ux,stride)
    e,f = ceildiv(cr-uy,stride),ceildiv(cc-ux,stride)
    dy,dx = uy//native_stride,ux//native_stride
    e,f = min(e,canvas_hw[0]-dy),min(f,canvas_hw[1]-dx)
    if a>=e or b>=f:
        return None
    return (slice(dy+a,dy+e),slice(dx+b,dx+f),
            slice(a-y,e-y),slice(b-x,f-x))
