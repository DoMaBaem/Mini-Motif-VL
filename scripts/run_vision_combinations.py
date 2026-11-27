"""After the seven individual runs, train unique Vision combinations and select alignment inputs."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training.candidates import candidates


def logged(tag, command):
    subprocess.run(["bash", "scripts/run_logged.sh", tag, *map(str,command)], check=True)


def selected(phase, folder, protocol):
    path = folder / f"selection-{phase}.json"
    if not path.exists():
        logged(f"vision-selection-{phase}", [sys.executable,"-m","analysis.vision_selection",
               "--results",folder,"--protocol",protocol,"--phase",phase,"--output",path])
    return path, json.loads(path.read_text())


def run_variant(name, folder, selection=None):
    result = folder / f"{name}.json"
    if result.exists():
        return
    runs = list(Path("runs").glob(f"{name}-full-2*"))
    if not runs:
        command = [sys.executable,"-m","training.vision","--variant",name,"--full"]
        if selection:
            command += ["--selection",selection]
        logged(name+"-full",command)
        runs = list(Path("runs").glob(f"{name}-full-2*"))
    if len(runs) != 1 or not (runs[0] / "summary.json").exists():
        raise ValueError(f"inspect the unfinished or ambiguous {name} run before resuming")
    logged(name+"-full-results",[sys.executable,"-m","analysis.vision_metrics","--run",runs[0],
           "--checkpoint",runs[0]/f"cp-1-vision-{name}.pt","--output",result,"--profile"])


def main(folder, protocol):
    if not all((folder / f"{v}.json").exists() for v in json.loads(protocol.read_text())["variants"]):
        raise ValueError("the individual comparison is incomplete")
    axes_path, axes = selected("axes",folder,protocol)
    selections = {k:axes[k] for k in ("attention","ffn","residual")}
    models = candidates(**selections)
    trained = {models[n]:n for n in ("b0","a1","f1","f2","r1","r2")}
    for name in ("c1","c2","c3","c4"):
        if models[name] in trained:
            print(f"{name} reuses {trained[models[name]]}", flush=True)
        else:
            run_variant(name,folder,axes_path)
            trained[models[name]] = name
    hybrid_path, hybrid = selected("hybrid",folder,protocol)
    models = candidates(**selections,global_source=hybrid["global_source"])
    run_variant("g0",folder)
    if models["gstar"] != models["g0"]:
        run_variant("gstar",folder,hybrid_path)
    else:
        print("gstar reuses g0",flush=True)
    selected("finalists",folder,protocol)
    logged("vision-full-diagnostics", [sys.executable, "scripts/run_vision_diagnostics.py",
                                       "--results", folder, "--output", folder / "diagnostics",
                                       "--runs", Path("runs") / (folder.name + "-diagnostics")])


if __name__ == "__main__":
    os.chdir(ROOT)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("results/vision-full-20261128"))
    p.add_argument("--protocol",type=Path,default=Path("configs/vision/comparison_protocol.json"))
    args = p.parse_args()
    main(args.results,args.protocol)
