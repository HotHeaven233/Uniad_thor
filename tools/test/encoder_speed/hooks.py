"""In-forward event boundaries from the Thor encoder-cost experiment."""
import time
import types
from contextlib import nullcontext
import torch
from optimized import compact, spatial_cached
from profile_encoder_model_a_thor import events


def idle_mark(name):
    return nullcontext()


def install(model,ae,warp):
    head=model.pts_bbox_head; enc=head.transformer.encoder
    n=head.bev_h*head.bev_w
    if (head.bev_h,head.bev_w)!=(200,200) or len(enc.layers)!=6: raise RuntimeError('Expected 200x200 BEV, six encoder layers')
    for layer in enc.layers:
        if tuple(layer.operation_order)!=('self_attn','norm','cross_attn','norm','ffn','norm'): raise RuntimeError('Unexpected encoder layer ordering')
        if not layer.attentions[0].batch_first: raise RuntimeError('Expected batch_first TSA')
    ae.patch_bevformer_selective(model) # installs AE internal methods; native transformer entry remains in use
    state={'mode':'warm','cache':None,'pose':None,'record':None,'mask':None,'indices':None,'ffn':[],'sca':[],'tsa':[]}
    orig_head=head.get_bev_features; orig_point=enc.point_sampling
    def point(self,*a,**kw):
        r=orig_point(*a,**kw)
        if state['check']:
            state['projection']=r
        return r
    enc.point_sampling=types.MethodType(point,enc)
    def hook(key):
        def record(mod,inputs):
            state[key].append(int(inputs[0].shape[1]))
        return record
    def instrument_selective_tsa(tsa):
        original=tsa.forward_selective
        def wrapped(self,query,*a,**kw):
            state['tsa'].append(int(query.shape[1]))
            return original(query,*a,**kw)
        tsa.forward_selective=types.MethodType(wrapped,tsa)
    for layer in enc.layers:
        layer.attentions[0].register_forward_pre_hook(hook('tsa'))
        instrument_selective_tsa(layer.attentions[0])
        layer.ffns[0].register_forward_pre_hook(hook('ffn'))
        layer.attentions[1].register_forward_pre_hook(hook('sca'))
    # The SCA pre-hook still sees exactly the same active queries on all arms.
    for layer in enc.layers:
        sca=layer.attentions[1]
        native=sca.forward
        def spatial(self,query,key,value,*a,_native=native,camera_plan=None,**kw):
            if camera_plan is None:
                return _native(query,key,value,*a,**kw)
            return spatial_cached(self,query,key,value,camera_plan,
                                  kw['spatial_shapes'],kw['level_start_index'])
        sca.forward=types.MethodType(spatial,sca)
    def core(self,*a,**kw):
        state['core_calls']+=1
        ev=events();ev[0].record()
        if state['mode']=='warm':
            result,cache=self._forward_full_with_cache(*a,**kw)
        elif state['variant']!='A' and len(state['indices'])<n:
            result,cache=compact(self,*a,ids=state['device_ids'],variant=state['variant'],
                                 historical=state['warped_layers'],mark=state['mark'],**kw)
        else:
            if state['cache'] is None or state['warped'] is None: raise RuntimeError('No actual previous-frame cache')
            result,cache=self.forward_selective(*a,update_mask=state['update_mask'],
                prev_bev_warped=state['warped'],prev_layer_bevs_warped=state['warped_layers'],**kw)
        ev[1].record();state['core_event']=ev
        state['next_cache']=cache
        if state['check']:
            state['output']=result.detach().clone()
        return result
    enc.forward=types.MethodType(core,enc)
    def get(self,mlvl_feats,img_metas,prev_bev=None):
        if state['record'] is not None: raise RuntimeError('Multiple head calls in one E2E forward')
        if mlvl_feats[0].shape[:2]!=(1,6): raise RuntimeError('Expected one sample and six cameras')
        state['core_calls']=0;state['ffn']=[];state['sca']=[];state['tsa']=[];state['mask']=None
        ev=events();t=time.perf_counter();ev[0].record()
        current_pose=(model.l2g_r_mat,model.l2g_t)
        if any(x is None for x in current_pose): raise RuntimeError('Missing LiDAR pose in inference path')
        warp_ev=None
        if state['mode']!='warm':
            if prev_bev is None or state['pose'] is None or len(state['cache'] or [])!=len(enc.layers): raise RuntimeError('Missing previous BEV or layer cache')
            if len(state['indices'])>n: raise RuntimeError('Too many query indices')
            device=mlvl_feats[0].device
            ids=torch.as_tensor(state['indices'],device=device,dtype=torch.long)
            if state['variant']=='A' or len(state['indices'])==n:
                mask=torch.zeros(n,device=device,dtype=torch.bool)
                mask[ids]=True
                state['update_mask']=mask
            else:
                state['device_ids']=ids
            warp_ev=events();warp_ev[0].record()
            prev_r,prev_t=state['pose'];curr_r,curr_t=current_pose
            def warp_one(x): return warp(x,prev_r,prev_t,curr_r,curr_t,self.bev_h,self.bev_w,self.pc_range,padding_mode='border')[0]
            # Use the actual preceding full-frame layer outputs; no fake or random BEV.
            if state['variant']!='W':
                state['warped']=warp_one(state['cache'][-1])
            state['warped_layers']=[warp_one(x) for x in state['cache']]
            if state['variant']=='W':
                state['warped']=state['warped_layers'][-1]
            warp_ev[1].record()
        # Thor's own v2 get_bev_features / transformer prepare the real FPN values,
        # position encoding and ego shift. The original transformer may mutate prev_bev.
        result=orig_head(mlvl_feats=mlvl_feats,img_metas=img_metas,prev_bev=prev_bev.clone() if prev_bev is not None else None)
        ev[1].record();host=(time.perf_counter()-t)*1000
        if state['core_calls']!=1 or len(state['next_cache'])!=len(enc.layers): raise RuntimeError('Encoder core/cache incomplete')
        expected=n if state['mode']=='warm' else len(state['indices'])
        expected_counts=[expected]*len(enc.layers) if expected else []
        if any(state[k]!=expected_counts for k in ('tsa','sca','ffn')):
            raise RuntimeError(f'Actual query execution mismatch: expected {expected_counts}, TSA={state["tsa"]}, FFN={state["ffn"]}, SCA={state["sca"]}')
        bev,pos=result
        if tuple(bev.shape)!=(1,n,head.embed_dims): raise RuntimeError(f'Unexpected BEV output {tuple(bev.shape)}')
        state['record']=dict(total=ev,core=state['core_event'],warp=warp_ev,host=host,n=expected,
            layer_count=len(state['ffn']),fpn_shapes=[list(x.shape) for x in mlvl_feats])
        state['cache']=state.pop('next_cache');state['pose']=current_pose
        for k in ('warped','warped_layers','update_mask'):state[k]=None
        return result
    head.get_bev_features=types.MethodType(get,head)
    state.update(variant='A',check=False,mark=idle_mark)
    return state

