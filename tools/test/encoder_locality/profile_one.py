#!/usr/bin/env python3
"""One warm, one priming selective, then one NVTX-tagged selective pass for Nsight."""
import argparse
from contextlib import nullcontext
from generate_data import configure
from orders import ARMS, input_ids


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--arm',choices=ARMS,required=True)
    p.add_argument('--q',type=int,required=True)
    p.add_argument('--tile',type=int,default=8)
    a=p.parse_args()
    if not 0<=a.seed<2**32 or not 0<a.q<40000 or not 0<a.tile<=200:
        p.error('Invalid seed, Q or tile size')
    w,ds,pairs,model,state,net,_=configure()
    import torch
    ids=input_ids(w.query_ids(a.seed,0,a.q),a.arm,a.seed,0,pairs[0]['measured'])
    def annotate(name):
        if name in ('history_gather','tsa_sampling','sca','ffn','order'):
            return torch.cuda.nvtx.range(name)
        return nullcontext()
    for measured in (False,True):
        w.base._reset_temporal_state(model)
        state.update(mode='warm',variant=a.arm,check=False,tile=a.tile,indices=None,cache=None,pose=None)
        w.forward(net,ds,pairs[0]['previous'],pairs[0]['scene'],w.PAIR_SEED,state)
        state.update(mode='measure',indices=ids)
        if measured:
            state['mark']=annotate
        w.forward(net,ds,pairs[0]['measured'],pairs[0]['scene'],w.PAIR_SEED+1,state)


if __name__=='__main__':
    main()
