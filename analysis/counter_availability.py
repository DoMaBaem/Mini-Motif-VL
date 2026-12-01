"""Query the NVIDIA performance-counter availability image as the current user."""
import argparse
import ctypes as c
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


class Initialize(c.Structure):
    _fields_ = [("size", c.c_size_t), ("private", c.c_void_p)]


class Availability(c.Structure):
    _fields_ = Initialize._fields_ + [("context", c.c_void_p), ("bytes", c.c_size_t), ("buffer", c.c_void_p)]


def probe(path):
    driver = c.CDLL("libcuda.so.1")
    cupti = c.CDLL(str(path.resolve()))
    result = {}
    device = c.c_int()
    context = c.c_void_p()

    def cuda(name, *args):
        status = getattr(driver, name)(*args)
        if status:
            raise RuntimeError(f"{name} returned {status}")

    def request(name, data, label):
        data.size = c.sizeof(data)
        code = getattr(cupti, name)(c.byref(data))
        message = c.c_char_p()
        cupti.cuptiGetResultString(code, c.byref(message))
        result[label] = {"api": name, "code": code, "status": message.value.decode()}
        return code == 0

    cuda("cuInit", 0)
    cuda("cuDeviceGet", c.byref(device), 0)
    cuda("cuDevicePrimaryCtxRetain", c.byref(context), device)
    cuda("cuCtxSetCurrent", context)
    try:
        if request("cuptiProfilerInitialize", Initialize(), "initialize"):
            try:
                query = Availability(context=context)
                if request("cuptiProfilerGetCounterAvailability", query, "query_image_size"):
                    result["query_image_size"]["bytes"] = query.bytes
                    image = c.create_string_buffer(query.bytes)
                    query.buffer = c.cast(image, c.c_void_p)
                    request("cuptiProfilerGetCounterAvailability", query, "read_counter_image")
            finally:
                request("cuptiProfilerDeInitialize", Initialize(), "deinitialize")
    finally:
        cuda("cuCtxSetCurrent", c.c_void_p())
        cuda("cuDevicePrimaryCtxRelease_v2", device)
    with path.open("rb") as f:
        return {"library": path.name, "sha256": hashlib.file_digest(f, "sha256").hexdigest(), "calls": result}


def compare(paths, output):
    results = []
    for path in paths:
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = str(path.resolve().parent) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
        proc = subprocess.run([sys.executable, "-m", "analysis.counter_availability", "--probe", str(path)],
                              env=env, capture_output=True, text=True, check=True)
        results.append(json.loads(proc.stdout))
    smi = subprocess.check_output(["nvidia-smi", "--query-gpu=name,compute_cap,driver_version",
                                   "--format=csv,noheader"], text=True).strip()
    driver = dict(line.split(": ", 1) for line in Path("/proc/driver/nvidia/params").read_text().splitlines())
    cap = next(line.split()[1] for line in Path("/proc/self/status").read_text().splitlines()
               if line.startswith("CapEff:"))
    report = {"gpu_compute_capability_driver": smi, "RmProfilingAdminOnly": int(driver["RmProfilingAdminOnly"]),
              "effective_cap_sys_admin": bool(int(cap, 16) & (1 << 21)), "cupti": results,
              "requested_measurements": ["DRAM read bytes", "DRAM write bytes", "arithmetic intensity", "Roofline"],
              "scope": "Counter availability probes on an initialized primary context, in separate unprivileged processes. "
                       "GPU kernel activity timestamps are independently reported in kernel-activity.json."}
    output.write_text(json.dumps(report,indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    opts = p.add_mutually_exclusive_group(required=True)
    opts.add_argument("--libraries",nargs="+",type=Path)
    opts.add_argument("--probe",type=Path)
    p.add_argument("--output",type=Path,default=Path("results/final-evaluation/roofline-counter-access.json"))
    args=p.parse_args()
    if args.probe:
        print(json.dumps(probe(args.probe)))
    else:
        compare(args.libraries,args.output)
