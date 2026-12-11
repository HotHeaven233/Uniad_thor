from collections import defaultdict
from contextlib import contextmanager, ExitStack
import torch

from hooks import idle_mark


class Sections:
    """Extra events used only during untimed diagnostics. Some intervals nest."""
    def __init__(self):
        self.spans = defaultdict(list)

    def begin(self, name):
        a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        self.spans[name].append((a, b))
        a.record()
        return b

    @contextmanager
    def mark(self, name):
        end = self.begin(name)
        try:
            yield
        finally:
            end.record()

    def values(self):
        return {name:sum(a.elapsed_time(b) for a,b in spans) for name,spans in self.spans.items()}

    @contextmanager
    def attach(self, encoder, state):
        def wrap(obj, name, label):
            original = getattr(obj, name)
            def measured(*args, **kwargs):
                with self.mark(label):
                    return original(*args, **kwargs)
            had_override = name in vars(obj)
            setattr(obj, name, measured)
            if had_override:
                stack.callback(setattr, obj, name, original)
            else:
                stack.callback(delattr, obj, name)

        with ExitStack() as stack:
            state['mark'] = self.mark
            stack.callback(state.update, mark=idle_mark)
            wrap(encoder, 'point_sampling', 'point_sampling')
            for layer in encoder.layers:
                tsa, sca = layer.attentions
                wrap(tsa, 'forward_selective', 'tsa_module')
                wrap(tsa, 'forward', 'tsa_module')
                wrap(tsa.value_proj, 'forward', 'tsa_value_proj')
                wrap(sca, 'forward', 'sca_module')
                wrap(sca.deformable_attention, 'forward', 'sca_deformable')
                wrap(layer.ffns[0], 'forward', 'ffn_module')
            yield
