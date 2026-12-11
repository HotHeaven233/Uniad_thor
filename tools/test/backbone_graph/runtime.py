"""GPU code imported only by the offline owner process."""
import importlib
import math
import os
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from common import ROOT, CSV, history, read_json, select_shapes, write_json
AREA=ROOT/'tools/test/backbone_area'
sys.path.insert(0,str(AREA))
if not (AREA/'area_design.py').is_file():
    raise RuntimeError('Install the earlier thor_backbone_area_100 package in this checkout first.')
import collect as original
from area_design import sample_shapes
from report import fit_floor_linear, read_shapes
import numpy as np
import torch


def get_images(batch):
    value=batch['img']
    while not torch.is_tensor(value):
        if isinstance(value,(list,tuple)):
            if len(value)!=1:
                raise ValueError('Expected one test augmentation and one device')
            value=value[0]
        else:
            value=value.data
    if value.ndim!=5 or tuple(value.shape[:2])!=(1,6) or value.dtype!=torch.float32:
        raise ValueError(f'Unexpected input: {value.shape}, {value.dtype}')
    return value


def cnn(model,x):
    f=model.img_backbone(x)
    return tuple(model.img_neck(list(f.values()) if isinstance(f,dict) else f))


def crop_camera(flat,cam,h,w):
    H,W=flat.shape[-2:]
    y,x=(H-h)//128*64,(W-w)//128*64
    return flat[cam:cam+1,:,y:y+h,x:x+w].contiguous(),y,x


def now_ms():
    return time.perf_counter_ns()/1e6


def mem_mib():
    return torch.cuda.memory_reserved()/2**20


class Slot:
    def __init__(self,model,inputs,warmups):
        a,b=inputs
        self.input=torch.empty_like(a)
        self.input.copy_(a)
        self.graph=torch.cuda.CUDAGraph()
        side=torch.cuda.Stream()
        origin=torch.cuda.current_stream()
        torch.cuda.synchronize()
        start=now_ms()
        side.wait_stream(origin)
        with torch.cuda.stream(side):
            for _ in range(warmups):
                cnn(model,self.input)
        side.synchronize()
        warm=now_ms()-start
        start=now_ms()
        with torch.cuda.graph(self.graph,stream=side):
            self.outputs=cnn(model,self.input)
        torch.cuda.synchronize()
        capture=now_ms()-start
        start=now_ms()
        self.graph.replay()
        torch.cuda.synchronize()
        first=now_ms()-start
        # A second real camera crop tests that replay consumes the updated static input.
        max_abs=0.
        if torch.equal(a,b):
            b=a.mul(.5).add(1.)
        for sample in (a,b):
            ref=cnn(model,sample)
            actual=self.run(sample)
            if len(ref)!=4 or len(actual)!=4:
                raise RuntimeError('Expected four FPN levels')
            for expected,got in zip(ref,actual):
                torch.testing.assert_close(got,expected,rtol=1e-3,atol=1e-4)
                max_abs=max(max_abs,(got-expected).abs().max().item())
        self.cost=dict(warmup_ms=warm,capture_instantiate_ms=capture,
                       first_replay_ms=first,max_abs_error=max_abs)

    def run(self,crop):
        self.input.copy_(crop)
        self.graph.replay()
        return self.outputs


class Probe:
    strides=(8,16,32,64)

    def __init__(self,model,hw,slots):
        self.model,self.hw,self.slots=model,tuple(hw),slots
        self.events=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(6)]
        self.record=False
        self.mode='eager'
        self.shape=None

    def extract(self,img,len_queue=None):
        if (len_queue is not None or img.ndim!=5 or tuple(img.shape[:2])!=(1,6)
                or tuple(img.shape[-2:])!=self.hw or img.dtype!=torch.float32 or not img.is_cuda):
            raise RuntimeError('Unsupported online image layout, dtype or device')
        self.calls+=1
        flat=img[0]
        if self.model.use_grid_mask:
            flat=self.model.grid_mask(flat)
        h,w=self.shape
        H,W=self.hw
        canvases=[]
        self.enqueue=[]
        for camera,(begin,end) in enumerate(self.events):
            crop,y,x=crop_camera(flat,camera,h,w)
            if self.record:
                begin.record()
                start=now_ms()
            if self.mode=='graph':
                features=self.slots[self.shape].run(crop)
            else:
                features=cnn(self.model,crop)
            if self.record:
                host=now_ms()-start
                end.record()
                self.enqueue.append(host)
            if len(features)!=4:
                raise RuntimeError('Expected four FPN levels')
            for i,(stride,f) in enumerate(zip(self.strides,features)):
                fh,fw=f.shape[-2:]
                if (fh,fw)!=((h+stride-1)//stride,(w+stride-1)//stride):
                    raise RuntimeError(f'Unexpected FPN level shape: {tuple(f.shape)}')
                if camera==0:
                    canvases.append(f.new_zeros((1,6,f.shape[1],(H+stride-1)//stride,(W+stride-1)//stride)))
                yy,xx=y//stride,x//stride
                # Consume each static output on the replay stream before the next camera overwrites it.
                canvases[i][:,camera,:,yy:yy+fh,xx:xx+fw]=f
        return canvases


class Experiment:
    def __init__(self,args):
        self.args=args
        self.out=args.run_dir
        self.slots={}

    def batch(self,idx):
        original.seed((self.args.seed+idx)%2**32)
        return original.collate([self.ds[idx]],samples_per_gpu=1)

    @torch.no_grad()
    def prepare(self):
        a=self.args
        if not torch.cuda.is_available():
            raise RuntimeError('Thor CUDA device required')
        original.seed(a.seed)
        torch.backends.cuda.matmul.allow_tf32=True
        torch.backends.cudnn.allow_tf32=True
        torch.backends.cudnn.benchmark=False
        config=Path(os.environ.get('CONFIG','projects/configs/stage2_e2e/base_e2e_tf32.py')).resolve()
        ckpt=Path(os.environ.get('CHECKPOINT','ckpts/uniad_base_e2e.pth')).resolve()
        cfg=original.Config.fromfile(str(config))
        if cfg.get('fp16') is not None:
            raise RuntimeError('Expected FP32 tensors with TF32 allowed')
        if cfg.get('custom_imports'):
            from mmcv.utils import import_modules_from_strings
            import_modules_from_strings(**cfg.custom_imports)
        if cfg.get('plugin') and cfg.get('plugin_dir'):
            importlib.import_module(cfg.plugin_dir.rstrip('/').replace('/','.'))
        cfg.model.pretrained=None
        cfg.model.train_cfg=None
        cfg.data.test.test_mode=True
        if int(cfg.data.test.pop('samples_per_gpu',1))!=1:
            raise ValueError('Expected batch size 1')
        self.ds=original.build_dataset(cfg.data.test)
        prev=history(a.seed,a.baseline)
        old_points=[]
        if prev:
            m=read_json(prev/'manifest.json')
            self.cases=m['cases']
            old_points=read_shapes(prev)
            x=np.array([r['area_px']/1e6 for r in old_points])
            y=np.array([r['resnet_fpn_median_ms'] for r in old_points])
            old_fit=fit_floor_linear(x,y)
            cutoff=math.ceil(old_fit['knee_px'])
            all_shapes=m['shapes']
            source='historical fitted knee'
        else:
            desc=SimpleNamespace(seed=a.seed,scenes=3,warmup=2,frames_per_scene=1)
            self.cases=original.make_manifest(self.ds,desc)['cases']
        original.check_manifest(self.ds,dict(cases=self.cases))
        first=self.cases[0]['warmup'][0]
        self.hw=original.image_size(self.batch(first))
        if prev and tuple(m['image_hw'])!=self.hw:
            raise RuntimeError('Historical run input size differs from this checkout')
        if not prev:
            all_shapes=sample_shapes(*self.hw,100,a.seed)
            cutoff=round(.25*math.prod(self.hw))
            source='25% of native image area; workload definition'
        if a.small_max_px is not None:
            cutoff,source=a.small_max_px,'user supplied'
        self.shapes=select_shapes(all_shapes,cutoff,a.small_shapes,a.large_shapes,a.all_shapes)
        plan=dict(seed=a.seed,image_hw=self.hw,shapes=self.shapes,cases=self.cases,repeats=a.repeats,
                  small_max_px=cutoff,cutoff_source=source,baseline=str(prev) if prev else None,
                  historical=[dict(pixels=r['area_px'],ms=r['resnet_fpn_median_ms']) for r in old_points],
                  gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),cuda=torch.version.cuda,
                  git=original.command(['git','rev-parse','HEAD']),config=str(config),checkpoint=str(ckpt),
                  tf32=True,cudnn_benchmark=False,power=original.command(['nvpmodel','-q']),
                  clocks=original.command(['jetson_clocks','--show']))
        write_json(self.out/'plan.json',plan)
        model=original.build_model(cfg.model,test_cfg=cfg.get('test_cfg'))
        weights=original.load_checkpoint(model,str(ckpt),map_location='cpu')
        model.CLASSES=weights.get('meta',{}).get('CLASSES',self.ds.CLASSES)
        del weights
        self.model=model.eval().cuda()
        self.net=original.MMDataParallel(self.model,device_ids=[torch.cuda.current_device()])
        # Exercise the complete model once before populating shape caches.
        self.net(return_loss=False,rescale=True,**self.batch(first))
        torch.cuda.synchronize()
        original.reset(self.model)
        image=get_images(self.batch(first)).cuda()[0]
        if self.model.use_grid_mask:
            image=self.model.grid_mask(image)
        report=CSV(self.out/'capture.csv')
        try:
            for h,w in self.shapes:
                print(f'Capturing {h}x{w}; reserved={mem_mib():.0f} MiB',flush=True)
                before=mem_mib()
                start=now_ms()
                inputs=[crop_camera(image,cam,h,w)[0] for cam in (0,1)]
                slot=Slot(self.model,inputs,a.capture_warmups)
                torch.cuda.synchronize()
                self.slots[h,w]=slot
                report.row(dict(h=h,w=w,pixels=h*w,**slot.cost,setup_verified_ms=now_ms()-start,
                                reserved_before_mib=before,reserved_after_mib=mem_mib()))
                report.flush()
        finally:
            report.close()
        self.probe=Probe(self.model,self.hw,self.slots)
        # Materialize timing handles before either online arm is measured.
        for begin,end in self.probe.events:
            begin.record()
            end.record()
        torch.cuda.synchronize()
        self.model.extract_img_feat=self.probe.extract

    @torch.no_grad()
    def arm(self,case,shape,rep,mode,camera_rows,frame_rows):
        original.reset(self.model)
        p=self.probe
        p.mode,p.shape=mode,shape
        for idx in case['warmup']+case['measure']:
            data=self.batch(idx)
            p.record=idx in case['measure']
            p.calls=0
            torch.cuda.synchronize()
            start=now_ms()
            result=self.net(return_loss=False,rescale=True,**data)
            torch.cuda.synchronize()
            wall=now_ms()-start
            del result
            if p.calls!=1:
                raise RuntimeError(f'Expected one extract_img_feat call; got {p.calls}')
            if p.record:
                h,w=shape
                key=dict(scene=case['scene'],frame=idx,repeat=rep,h=h,w=w,mode=mode)
                frame_rows.row(dict(**key,e2e_wall_ms=wall))
                for cam,(begin,end) in enumerate(p.events):
                    camera_rows.row(dict(**key,camera=cam,cnn_span_ms=begin.elapsed_time(end),
                                         cpu_enqueue_ms=p.enqueue[cam]))
        camera_rows.flush()
        frame_rows.flush()

    def online(self):
        camera_rows=CSV(self.out/'camera.csv')
        frame_rows=CSV(self.out/'frames.csv')
        try:
            for rep in range(self.args.repeats):
                for case in self.cases:
                    order=self.shapes.copy()
                    random.Random(f'{self.args.seed}/{case["scene"]}/{rep}').shuffle(order)
                    for shape in order:
                        first=random.Random(f'{self.args.seed}/{case["scene"]}/{shape}').randrange(2)
                        modes=('eager','graph') if (first+rep)%2==0 else ('graph','eager')
                        for mode in modes:
                            self.arm(case,shape,rep,mode,camera_rows,frame_rows)
                        print(f'Paired case: repeat={rep}, scene={case["scene"]}, shape={shape}',flush=True)
        finally:
            camera_rows.close()
            frame_rows.close()
