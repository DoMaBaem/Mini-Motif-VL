"""Compare free generation and digit-only decisions on paired original/shuffled CSAT Val images."""
import argparse
from collections import Counter
import copy
import json
from math import comb
from pathlib import Path
import random

import torch
import yaml

from data.language import file_hash
from evaluation.csat import normalize, _generate
from training.exam_sft import DEFAULT_CONFIG, load_model, open_split, restore_adapter


def image_permutation(rows, indices):
    # One-to-one within subject. Exclude shared pages or passages, including repeated crops.
    rng = random.Random(42)
    mapping = {}
    for subject in sorted({rows[i]["subject"] for i in indices}):
        group = [i for i in indices if rows[i]["subject"] == subject]
        rng.shuffle(group)
        shifts = list(range(1, len(group)))
        rng.shuffle(shifts)
        for shift in shifts:
            partners = group[shift:] + group[:shift]
            if all(rows[i]["passage_group_id"] != rows[j]["passage_group_id"]
                   and set(rows[i]["sha256"]).isdisjoint(rows[j]["sha256"]) for i,j in zip(group,partners)):
                mapping.update(zip(group,partners))
                break
        else:
            raise ValueError(f"No disjoint image permutation for {subject}")
    return mapping


def summarize(rows):
    metrics = {}
    for mode in ("free", "free_shuffled", "choice", "choice_shuffled"):
        metrics[mode] = dict(correct=sum(r[mode] in r["gold"] for r in rows),
                             valid=sum(r[mode] is not None for r in rows),
                             histogram=dict(Counter(r[mode] for r in rows if r[mode] is not None)))
    for mode in ("choice", "free"):
        other = mode + "_shuffled"
        wins = sum(r[mode] in r["gold"] and r[other] not in r["gold"] for r in rows)
        losses = sum(r[other] in r["gold"] and r[mode] not in r["gold"] for r in rows)
        n = wins + losses
        metrics[mode + "_paired"] = dict(correct_only_original=wins, correct_only_shuffled=losses,
            responses_changed=sum(r[mode] != r[other] for r in rows),
            exact_two_sided_p=min(1., 2*sum(comb(n,k) for k in range(min(wins,losses)+1))/2**n))
    return dict(items=len(rows), constant_correct={str(k):sum(str(k) in r["gold"] for r in rows)
                for k in range(1,6)}, expected_uniform_correct=sum(len(r["gold"])/5 for r in rows), **metrics)


@torch.inference_mode()
def run(args):
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text())
    sel = json.loads((args.run/'selection.json').read_text())
    cp = args.run/'latest.pt'
    if file_hash(cp) != sel['checkpoint_sha256']:
        raise ValueError("Selection checksum mismatch")
    state = torch.load(cp,map_location='cpu',weights_only=False)
    if state['best_step'] != sel['selected_step']:
        raise ValueError("Selected update mismatch")
    dev = torch.device('cuda')
    model, tok = load_model(args.base,args.tokenizer,cfg,dev)
    restore_adapter(model,state['best_adapter'])
    model.eval()
    ds = open_split(args.data,'val',tok,cfg['dataset'])
    recorded_file = args.run/'val'/f"step-{sel['selected_step']}.json"
    recorded = json.loads(recorded_file.read_text())
    if recorded["manifest_sha256"] != ds.digest or len(recorded["details"]) != len(ds.rows):
        raise ValueError("Incompatible Val evidence")
    choices = [tok.encode(str(n)).ids for n in range(1,6)]
    if any(len(x)!=1 for x in choices) or len({x[0] for x in choices})!=5:
        raise ValueError("This diagnostic requires five distinct single-token canonical digits")
    digits = torch.tensor([x[0] for x in choices],device=dev)
    indices = [i for i,r in enumerate(ds.rows) if r['answer_type']=='mcq']
    perm = image_permutation(ds.rows, indices)
    # Share verified assets. Replace image loading only. Prompts and scoring stay tied to the original ID.
    swapped = copy.copy(ds)
    swapped.load_image = lambda i: ds.load_image(perm[i])
    rows = []
    audit_ids = set(indices[::70])
    with torch.autocast("cuda",dtype=torch.bfloat16):
        for i in indices:
            item = ds.rows[i]
            ref = recorded['details'][i]
            if item['id']!=ref['id']:
                raise ValueError("Val item order changed")
            if i in audit_ids:
                repeat = _generate(model, ds, i, dev, cfg['evaluation']['max_new_tokens'])
                if repeat != ref['prediction']:
                    raise ValueError(f"Archived free response differs for {item['id']}")
            row = dict(id=item['id'],subject=item['subject'],partner=ds.rows[perm[i]]['id'],
                       gold=item['accepted_answers'],free=ref['normalized'])
            for dataset, key in ((ds,'choice'),(swapped,'choice_shuffled')):
                image, before, after = dataset.batch(i,dev,include_gold=False)
                logits = model(image,before,after)[0][0,-1,digits].float()
                if not torch.isfinite(logits).all():
                    raise ValueError("Nonfinite answer logits")
                # Equivalent to ranking the likelihoods of the five first answer tokens, independent of EOS.
                row[key] = str(1+logits.argmax().item())
                row[key+'_logits'] = logits.tolist()
            row['free_shuffled'] = normalize(_generate(model,swapped,i,dev,cfg['evaluation']['max_new_tokens']),'mcq')
            rows.append(row)
            if len(rows)%50==0:
                print(f"{len(rows)}/{len(indices)}",flush=True)
    report = dict(split="val", seed=42, selected_step=sel['selected_step'], adapter_sha256=file_hash(cp),
                  val_sha256=ds.digest, archived_free_sha256=file_hash(recorded_file),
                  diagnostic_sha256=file_hash(Path(__file__)), torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),
                  protocol="All Val MCQs; fixed within-subject cyclic derangement over shuffled IDs excluding shared passages/images; digit-only next-token argmax before EOS; equal logits select the lowest digit. Archived matched free generation; same 8-token greedy decoding for shuffled images.",
                  matched_greedy_audit_items=len(audit_ids), all=summarize(rows), by_subject={s:summarize([r for r in rows if r['subject']==s])
                  for s in sorted({r['subject'] for r in rows})})
    args.rows.parent.mkdir(parents=True,exist_ok=True)
    args.rows.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    report['rows_sha256']=file_hash(args.rows)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report['all'],ensure_ascii=False),flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ('data','base','tokenizer','run','rows','output'):
        p.add_argument('--'+flag,type=Path,required=True)
    run(p.parse_args())
