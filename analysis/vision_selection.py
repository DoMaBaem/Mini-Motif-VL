"""Select Vision variants from completed full-run VAL results under the registered protocol."""
import argparse
import json
import math
from pathlib import Path

from analysis.vision_curves import timeline, tokens_at_loss
from data.language import file_hash


def winner(rows):
    best_ce = min(r["val_ce"] for r in rows)
    close = [r for r in rows if r["val_ce"] <= 1.01 * best_ce]
    def dominates(a, b):
        pairs = list(zip(a["tokens_at_loss"], b["tokens_at_loss"]))
        costs = [(math.inf if x is None else x, math.inf if y is None else y) for x, y in pairs]
        return all(x <= y for x, y in costs) and any(x < y for x, y in costs)
    candidates = [r for r in close if not any(dominates(other, r) for other in close)]
    order = lambda r: (-r["top1"], r["wall_seconds"], r["peak_allocated_bytes"])
    best = min(candidates, key=order)
    if sum(order(r) == order(best) for r in candidates) != 1:
        raise ValueError("all registered selection criteria tie")
    return best["variant"]


def measurements(folder, variants, protocol):
    records = {}
    for name in variants:
        result = json.loads((folder / f"{name}.json").read_text())
        run = Path(result["run"])
        setup = json.loads((run / "run.json").read_text())
        valid = [row for row in timeline(run) if row["event"] == "validation" and row["scheduled"]]
        expected = [math.ceil(setup["full_steps"] * 0.05 * i) for i in range(1,21)]
        if (result["pilot"] or setup["config"]["training"]["epochs"] != protocol["epochs"]
                or result["seed"] != protocol["seed"] or setup["limit"] != setup["full_steps"]
                or [v["step"] for v in valid] != expected or any(v["images"] != 5000 for v in valid)
                or valid[-1] != result["final_validation"]):
            raise ValueError(f"incomplete or inconsistent validation evidence: {name}")
        records[name] = dict(variant=name, val_ce=valid[-1]["ce"], top1=valid[-1]["top1"],
                             tokens_at_loss=[tokens_at_loss(valid, t) for t in protocol["thresholds"]],
                             wall_seconds=result["summary"]["total_training_wall_seconds"],
                             peak_allocated_bytes=result["summary"]["peak_allocated_bytes"],
                             checkpoint=result["checkpoint"], checkpoint_sha256=result["checkpoint_sha256"],
                             split_hashes=result["split_hashes"], final_step=valid[-1]["step"],
                             patch_tokens=valid[-1]["patch_tokens"])
    ref = next(iter(records.values()))
    if any(r[k] != ref[k] for r in records.values() for k in ("split_hashes","final_step","patch_tokens")):
        raise ValueError("incompatible validation data or training budget")
    return records


def select(folder, protocol, phase):
    base = ["b0", "a1", "f1", "f2", "r1", "r2"]
    combos = [v for v in ("c1","c2","c3","c4") if (folder / f"{v}.json").exists()]
    names = base if phase == "axes" else base + combos
    if phase == "finalists":
        names += [v for v in ("g0","gstar") if (folder / f"{v}.json").exists()]
        if "g0" not in names:
            raise ValueError("G0 missing")
    rows = measurements(folder, names, json.loads(protocol.read_text()))
    axes = {key: winner([rows[n] for n in ("b0", *group)]) for key, group in
            [("attention", ["a1"]), ("ffn", ["f1","f2"]), ("residual", ["r1","r2"])]}
    if phase != "axes":
        from training.candidates import candidates
        variants = candidates(**axes)
        done = {variants[n] for n in names if n in variants}
        if any(variants[n] not in done for n in ("c1","c2","c3","c4")):
            raise ValueError("required unique hybrid combinations missing")
        axes["global_source"] = winner([rows[n] for n in base + combos])
    if phase == "finalists":
        variants = candidates(**axes)
        if "gstar" not in names and variants["gstar"] != variants["g0"]:
            raise ValueError("G* missing")
        remaining = list(rows.values())
        first = winner(remaining)
        second = winner([r for r in remaining if r["variant"] != first])
        axes["alignment_candidates"] = list(dict.fromkeys([first,second,"b0"]))
    return dict(**axes, protocol_sha256=file_hash(protocol), evidence=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--protocol", type=Path, required=True)
    p.add_argument("--phase", choices=("axes","hybrid","finalists"), required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = select(args.results,args.protocol,args.phase)
    with args.output.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
    print({k:v for k,v in result.items() if k != "evidence"}, flush=True)
