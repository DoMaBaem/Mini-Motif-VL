"""Profile actual vision operators on resident tensors captured from a fixed checkpoint."""
import argparse
import ctypes
import json
import math
import statistics
from collections import defaultdict
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.profiler import ProfilerActivity, profile, record_function

from data.language import file_hash
from models.vision import VisionClassifier
from training.candidates import from_checkpoint


def counter_support():
    import nvidia.cuda_cupti

    class Init(ctypes.Structure):
        _fields_ = [("size", ctypes.c_size_t), ("priv", ctypes.c_void_p)]

    class Available(ctypes.Structure):
        _fields_ = Init._fields_ + [("context", ctypes.c_void_p), ("bytes", ctypes.c_size_t), ("buffer", ctypes.c_void_p)]

    lib = ctypes.CDLL(str(Path(nvidia.cuda_cupti.__file__).parent / "lib/libcupti.so.12"))
    def invoke(name, params):
        params.size = ctypes.sizeof(params)
        code = getattr(lib, name)(ctypes.byref(params))
        desc = ctypes.c_char_p()
        lib.cuptiGetResultString(code, ctypes.byref(desc))
        return {"api":name, "code":code, "status":desc.value.decode() if desc.value else None}
    result = {"cupti":version("nvidia-cuda-cupti-cu12"), "initialize":invoke("cuptiProfilerInitialize",Init())}
    if result["initialize"]["code"] == 0:
        params = Available()
        try:
            result["availability"] = invoke("cuptiProfilerGetCounterAvailability",params)
            result["availability_bytes"] = params.bytes
        finally:
            result["deinitialize"] = invoke("cuptiProfilerDeInitialize",Init())
    return result


def elapsed(function):
    for _ in range(20):
        function()
    torch.cuda.synchronize()
    pairs = []
    for _ in range(100):
        start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start.record()
        function()
        end.record()
        pairs.append((start,end))
    torch.cuda.synchronize()
    values = [a.elapsed_time(b)*1000 for a,b in pairs]
    return dict(median_us=statistics.median(values), p95_us=sorted(values)[math.ceil(.95*len(values))-1],
                mean_us=statistics.mean(values), samples=len(values))


def device_kernels(functions):
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for role, op in functions.items():
            with record_function("vision/"+role):
                op()
        torch.cuda.synchronize()
    groups = defaultdict(lambda: defaultdict(list))
    for event in prof.events():
        if not event.kernels:
            continue
        scope = event
        while scope is not None and not scope.name.startswith("vision/"):
            scope = scope.cpu_parent
        if scope is not None:
            for k in event.kernels:
                groups[scope.name][k.name].append(k.duration)
    return {role: [{"kernel":name,"launches":len(values),"device_us_sum":sum(values)}
                   for name,values in sorted(kernels.items(),key=lambda kv:-sum(kv[1]))]
            for role,kernels in groups.items()}


@torch.inference_mode()
def observe_checkpoint(checkpoint, observer):
    saved = torch.load(checkpoint,map_location="cpu",weights_only=False,mmap=True)
    cfg = from_checkpoint(saved["provenance"]["config"]["model"])
    model = VisionClassifier(cfg,42,False).cuda().eval()
    model.load_state_dict(saved["model"])
    model.encoder.post_multiplier = saved["post_multiplier"]
    generator = torch.Generator(device="cuda").manual_seed(42)
    image = torch.randn((16,3,224,224),device="cuda",generator=generator)
    backend = getattr(SDPBackend,saved["provenance"]["runtime"]["selected_backend"])
    # Last available layer of each actual attention scope, including FFN and residual on the final block.
    observed = {scope:max(i for i,s in enumerate(cfg.attention_pattern) if s==scope)
                for scope in dict.fromkeys(cfg.attention_pattern)}
    inputs,outputs = {},{}
    last = model.encoder.blocks[-1]
    modules = {f"L{i+1}.attention.{scope}":model.encoder.blocks[i].attention for scope,i in observed.items()}
    modules[f"L{len(model.encoder.blocks)}.ffn"] = last.ffn
    if last.uses_streams:
        modules[f"L{len(model.encoder.blocks)}.attention_mapping"] = last.attn_map
        modules[f"L{len(model.encoder.blocks)}.ffn_mapping"] = last.ffn_map
    with torch.autocast("cuda",dtype=torch.bfloat16), sdpa_kernel(backend):
        with ExitStack() as stack:
            for role,module in modules.items():
                def capture(_, args, output, role=role):
                    inputs[role],outputs[role] = args,output
                stack.callback(module.register_forward_hook(capture).remove)
            def capture_block(_, args):
                inputs["residual_input"] = args[0]
            stack.callback(last.register_forward_pre_hook(capture_block).remove)
            model(image)
        functions = {role:(lambda m=m, args=inputs[role]:m(*args)) for role,m in modules.items()}
        final_attention = outputs[f"L{len(model.encoder.blocks)}.attention.{cfg.attention_pattern[-1]}"]
        if not last.uses_streams:
            functions["residual_add"] = lambda: inputs["residual_input"] + final_attention
        else:
            _,post,mixed = outputs[f"L{len(model.encoder.blocks)}.attention_mapping"]
            functions["residual_post_mix"] = lambda: (mixed+post*final_attention.unsqueeze(-2)).to(inputs["residual_input"].dtype)
        return observer(functions, saved, backend)


def measure(checkpoint):
    def collect(functions, saved, backend):
        times = {role:elapsed(func) for role,func in functions.items()}
        trace = device_kernels(functions)
        return times, trace, saved, backend

    times, trace, saved, backend = observe_checkpoint(checkpoint, collect)
    result = dict(checkpoint=str(checkpoint),checkpoint_sha256=file_hash(checkpoint),step=saved["step"],
                  code=saved["provenance"]["code"]["commit"], analysis_sha256=file_hash(Path(__file__)),
                  gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),backend=backend.name,
                  batch=16,input_hw=[224,224],dtype="bf16 autocast",warmup=20,repeats=100,
                  measurement="Isolated operator CUDA events on checkpoint activations from resident synthetic RGB, Seed 42.",
                  operators=times,device_kernel_trace=trace,cupti=counter_support(),
                  dram_bytes=None, arithmetic_intensity=None)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    report=measure(args.checkpoint)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
    print(json.dumps(report,indent=2),flush=True)
