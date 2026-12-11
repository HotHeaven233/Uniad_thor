import csv
import json
import time
from collections import Counter
from statistics import median

import torch
from geometry import candidates, key, shape, slices, Tile

FPN = (8,16,32,64)


def sync_ms(fn):
    torch.cuda.synchronize()
    t = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    return (time.perf_counter()-t)*1000


def cnn(model,x):
    f = model.img_backbone(x)
    if isinstance(f, dict):
        f = list(f.values())
    return tuple(model.img_neck(f))


def packed_input(camera, group, target=None):
    n,h,w = key(group)
    if target is None and n == 1:
        y,x,r,c = group[0].source
        return camera[:,:,y:r,x:c]
    if target is None:
        target = camera.new_empty((n,camera.shape[1],h,w))
    if any(shape(t)!=(h,w) for t in group):
        target.zero_()
    for i,tile in enumerate(group):
        y,x,r,c = tile.source
        target[i,:,:r-y,:c-x].copy_(camera[0,:,y:r,x:c])
    return target


class Slot:
    def __init__(self,model,x):
        self.x = x.contiguous().clone()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                cnn(model,self.x)
        side.synchronize()
        self.g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g,stream=side):
            self.out = cnn(model,self.x)
        for sample in (x, x*.5+.125):
            self.x.copy_(sample)
            self.g.replay()
            for got,want in zip(self.out,cnn(model,sample.contiguous())):
                torch.testing.assert_close(got,want,rtol=1e-3,atol=1e-4)


class Engine:
    def __init__(self,model,image,opt,examples):
        if image.ndim!=5 or image.shape[:3]!=(1,6,3) or image.dtype!=torch.float32 or not image.is_cuda:
            raise ValueError(f"Expected CUDA FP32 [1,6,3,H,W]; got {image.shape} {image.dtype}")
        self.model,self.opt = model,opt
        self.H,self.W = image.shape[-2:]
        self.slots,self.costs = {},{}
        self.last = []
        self.strides = model._backbone_feat_meta["strides"]
        if len(self.strides)!=len(FPN):
            raise ValueError("Expected four FPN levels")
        if opt.mode not in ("trace","baseline"):
            self.prepare(image,examples)

    def plans(self,ids,rows,cols):
        return candidates(self.H,self.W,rows,cols,tuple(sorted(ids)),self.opt.halo,self.opt.batch)

    def execute(self,camera,canvas,cam,union,group,graph):
        k = key(group)
        if graph:
            slot = self.slots[k]
            packed_input(camera,group,slot.x)
            slot.g.replay()
            features = slot.out
        else:
            features = cnn(self.model,packed_input(camera,group))
        for level,(f,s,native) in enumerate(zip(features,FPN,self.strides)):
            for i,t in enumerate(group):
                native_hw = self.model._backbone_feat_meta["shapes"][level][-2:]
                limit = tuple(min(a,b) for a,b in zip(native_hw,canvas[level].shape[-2:]))
                sl = slices(t,union,s,native,limit)
                if sl:
                    dy,dx,sy,sx = sl
                    canvas[level][0,cam,:,dy,dx].copy_(f[i,:,sy,sx])

    def prepare(self,image,examples):
        opt = self.opt
        groups, frequency = {}, Counter()
        for row in examples:
            if (row["H"],row["W"])!=(self.H,self.W):
                continue
            for cam,ids in enumerate(row["patches"]):
                if not ids:
                    continue
                u,ps = self.plans(ids,row["rows"],row["cols"])
                seen=set()
                for plan in ps.values():
                    for g in plan:
                        k=key(g)
                        frequency[k] += 1
                        if k not in seen:
                            pool=groups.setdefault(k,[])
                            if len(pool)<3:
                                pool.append((cam,u,g))
                            seen.add(k)
        def synthetic(k):
            n,h,w=k
            if not (0<n<=opt.batch and 0<h<=self.H and 0<w<=self.W and h%32==w%32==0):
                raise ValueError(f"unsupported extra key {k}")
            u=(0,0,h,w)
            g=(Tile(u,u),)*n
            groups.setdefault(k,[(0,u,g)])
            frequency[k]+=1
        for spec in opt.extra_shape:
            synthetic(tuple(map(int,spec.lower().split("x"))))
        if not groups:
            raise ValueError("No active calibration geometry for this image size")
        frequency_keys=sorted(groups,key=lambda k:(-frequency[k],k))
        graph_keys=[k for k in frequency_keys if k[0]*k[1]*k[2]<opt.knee]
        frozen = None
        if opt.table:
            import shutil
            cfg=json.loads((opt.table/"settings.json").read_text())
            for field in ("halo","batch","graphs","ieee"):
                if cfg[field]!=getattr(opt,field):
                    raise ValueError(f"frozen table has different {field}")
            profile=json.loads((opt.table/"capture.json").read_text())
            if (profile["gpu"]!=torch.cuda.get_device_name() or profile["torch"]!=str(torch.__version__)
                    or profile["cuda"]!=torch.version.cuda or profile["threshold"]!=opt.knee
                    or profile["tf32"]!=torch.backends.cuda.matmul.allow_tf32
                    or profile["cudnn_tf32"]!=torch.backends.cudnn.allow_tf32):
                raise ValueError("Device, precision, threshold or software differs from frozen table")
            with (opt.table/"shape_times.csv").open() as f:
                frozen=list(csv.DictReader(f))
            graph_keys=[] if opt.no_graph else [tuple(k) for k in profile["slots"]]
            for k in graph_keys:
                if k not in groups:
                    synthetic(k)
        self.model.eval()
        # Calibration input may be a single frame; cycle through its cameras.
        rows=[]
        ref = cnn(self.model,image[:,0])
        canvas=[f.new_zeros((1,6,*f.shape[1:])) for f in ref]
        del ref
        initial = torch.cuda.memory_reserved()
        for k in graph_keys[:opt.graphs]:
            if k[0]*k[1]*k[2]>=opt.knee:
                raise ValueError(f"Invalid graph key exceeding area threshold: {k}")
            if opt.no_graph:
                break
            free,_=torch.cuda.mem_get_info()
            if free < opt.reserve_mib*2**20 or torch.cuda.memory_reserved()-initial >= opt.pool_mib*2**20:
                break
            cam,_,g=groups[k][0]
            try:
                self.slots[k]=Slot(self.model,packed_input(image[:,cam],g))
            except torch.cuda.OutOfMemoryError:
                # Abort before READY rather than use an invalidated CUDA context.
                raise RuntimeError(f"Capture OOM at {k}; start a new run with fewer --graphs")
        if frozen is not None:
            if set(self.slots)!=set(graph_keys):
                raise RuntimeError("frozen Graph set does not fit this process; lower graph count and rediscover")
            samples={}
            for r in frozen:
                k=(int(r["batch"]),int(r["h"]),int(r["w"]))
                if not opt.no_graph or not int(r["graph"]):
                    samples.setdefault((k,bool(int(r["graph"]))),[]).append(float(r["ms"]))
            self.costs={k:median(v) for k,v in samples.items()}
            shutil.copyfile(opt.table/"shape_times.csv",opt.out/"shape_times.csv")
        for k in ([] if frozen is not None else frequency_keys):
            options=[False,True] if k in self.slots else [False]
            values={graph:[] for graph in options}
            pool=groups[k]
            for i in range(opt.repeats+1):
                cam,u,g=pool[i%len(pool)]
                for graph in (options if i%2==0 else options[::-1]):
                    elapsed=sync_ms(lambda: self.execute(image[:,cam],canvas,cam,u,g,graph))
                    if i:
                        values[graph].append(elapsed)
            for graph,v in values.items():
                self.costs[k,graph]=median(v)
                for i,ms in enumerate(v):
                    rows.append(dict(batch=k[0],h=k[1],w=k[2],graph=int(graph),repeat=i,ms=ms))
        if rows:
            with (opt.out/"shape_times.csv").open("w",newline="") as f:
                wr=csv.DictWriter(f,fieldnames=rows[0])
                wr.writeheader()
                wr.writerows(rows)
        (opt.out/"capture.json").write_text(json.dumps(dict(
            slots=list(self.slots),threshold=opt.knee,graph_candidate_count=len(graph_keys),
            capture_reserved_delta_bytes=torch.cuda.memory_reserved()-initial,
            gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
            cuda=torch.version.cuda,tf32=torch.backends.cuda.matmul.allow_tf32,
            cudnn_tf32=torch.backends.cudnn.allow_tf32,halo=opt.halo,batch=opt.batch),indent=2))

    def price(self,g):
        k=key(g)
        e=self.costs.get((k,False))
        if e is None:
            # Unseen union: reproducible fallback, usable for accounting only.
            base=self.opt.basecost
            return False,k[0]*(base["resnet_base_ms"]+base["resnet_slope_ms"]*
                              max(0,k[1]*k[2]-base["resnet_flat_area"])),False
        graph=self.costs.get((k,True),float("inf")) < e
        return graph,self.costs[k,graph],True

    def choose(self,ids,rows,cols):
        union,ps=self.plans(ids,rows,cols)
        mode=self.opt.mode
        options=list(ps) if mode=="auto" else [mode]
        scored=[]
        for name in options:
            groups=ps[name]
            costs=[self.price(g) for g in groups]
            if mode=="auto" and name!="union" and not all(c[2] for c in costs):
                continue
            scored.append((sum(c[1] for c in costs),name,groups,costs))
        # If the baseline itself has not been calibrated, use the enclosing crop.
        if mode=="auto" and not scored[0][3][0][2]:
            return union,scored[0]
        return union,min(scored,key=lambda t:t[0])

    def forward(self,img,active,rows,cols,backbone_stride=32):
        if backbone_stride!=32 or tuple(img.shape[-2:])!=(self.H,self.W):
            raise ValueError("unexpected image size/stride")
        ref=self.model.prev_img_feats
        if ref is None:
            canvas=[img.new_zeros((1,6,c,h,w)) for c,h,w in self.model._backbone_feat_meta["shapes"]]
        else:
            canvas=[f.clone() for f in ref]
        info={i:(0,0) for i in range(6)}
        timing={i:0. for i in range(6)}
        self.last=[]
        for cam in range(6):
            ids=active.get(cam)
            if not ids:
                continue
            u,(estimate,name,groups,costs)=self.choose(ids,rows,cols)
            y,x,r,c=u
            info[cam]=(c-x,r-y) # native telemetry is enclosing width/height
            camera=img[:,cam]
            if self.model.use_grid_mask:
                camera=self.model.grid_mask(camera)
            def process():
                for g,(graph,_,_) in zip(groups,costs):
                    self.execute(camera,canvas,cam,u,g,graph)
            timing[cam]=sync_ms(process)
            self.last.append(dict(cam=cam,route=name,groups=[key(g) for g in groups],
                graph=[int(v[0]) for v in costs],known=all(v[2] for v in costs),
                union_pixels=(r-y)*(c-x),work_pixels=sum(n*h*w for n,h,w in map(key,groups)),
                predicted_ms=estimate,route_ms=timing[cam]))
        return canvas,info,timing
