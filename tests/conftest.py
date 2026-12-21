"""Stand-ins for the ComfyUI modules that node files import at module level, so pure helpers can be tested
without a ComfyUI install."""

import contextlib
import sys
import types
from unittest.mock import MagicMock


class _Stub(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        value = MagicMock(name="%s.%s" % (self.__name__, name))
        setattr(self, name, value)
        return value


def _stub(name, **attrs):
    mod = _Stub(name)
    mod.__dict__.update(attrs)
    sys.modules.setdefault(name, mod)
    return sys.modules[name]


class _ComfyNode:
    pass


class _ComfyExtension:
    pass


def _align_frame_count(frames):
    return max(5, frames + (5 - frames) % 17)


comfy = _stub("comfy")
for sub in ("model_management", "nested_tensor", "ops", "patcher_extension", "sample", "samplers", "utils"):
    setattr(comfy, sub, _stub("comfy." + sub))
comfy.model_prefetch = _stub("comfy.model_prefetch", pause_malloc_graph=contextlib.nullcontext)
# no run is ever cancelled under the stubs; tests that cancel patch these
comfy.model_management.processing_interrupted = lambda: False
comfy.model_management.throw_exception_if_processing_interrupted = lambda: None

ldm = _stub("comfy.ldm")
ldm_modules = _stub("comfy.ldm.modules")
ldm_attn = _stub("comfy.ldm.modules.attention", COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE=False)
ldm_modules.attention = ldm_attn
ldm.modules = ldm_modules
comfy.ldm = ldm

_stub("folder_paths")
_stub("node_helpers")
_stub("nodes", MAX_RESOLUTION=16384)
_stub("comfy_api")
_stub("comfy_api.latest", ComfyExtension=_ComfyExtension, io=_stub("comfy_api.latest.io", ComfyNode=_ComfyNode),
      ui=_stub("comfy_api.latest.ui"))
_stub("comfy_execution")
_stub("comfy_execution.graph")
_stub("comfy_extras")
_stub("comfy_extras.nodes_minimax_h3", align_frame_count=_align_frame_count)
