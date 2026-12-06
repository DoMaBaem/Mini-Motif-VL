"""Evaluate C4 with the paired Korean exam instruction and native greedy decoder."""
import torch

from evaluation.artifacts import atomic_json
from evaluation.csat import _answer_loss, score
from training.exam_rationale import GENERATION_LIMIT, parse_response


@torch.inference_mode()
def evaluate_paired(model, data, device, settings, path, compute_ce):
    model.eval()
    preds, outputs = [], []
    loss_sum = tokens = 0
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        for i, row in enumerate(data.rows):
            image, before, prompt = data.batch(i, device, include_gold=False)
            language = model.language
            visual = model.connector(model.vision(image))
            seq = torch.cat((language.embedding(before), visual, language.embedding(prompt)), dim=1)
            prefix_length = seq.shape[1]
            generated = []
            raw = ""
            for step in range(GENERATION_LIMIT):
                logits = language(seq)[0][:, -1, :]
                if not torch.isfinite(logits).all():
                    raise ValueError(f"Nonfinite logits: {row['id']}")
                choice = logits.argmax(-1)
                token = choice.item()
                if token == data.special["EOS"]:
                    break
                generated.append(token)
                raw = data.tokenizer.decode(generated, skip_special_tokens=False)
                if compute_ce:
                    # The strict first-line score is final after newline, or once
                    # a stable decoded prefix cannot begin with the required label.
                    prefix = raw.lstrip().rstrip("\ufffd")
                    if "\n" in raw or (prefix and not "정답".startswith(prefix) and not prefix.startswith("정답")):
                        break
                if step + 1 < GENERATION_LIMIT:
                    seq = torch.cat((seq, language.embedding(choice[:, None])), dim=1)
            ans, explanation = parse_response(raw, row["answer_type"])
            outputs.append(dict(id=row["id"],raw=raw,rationale=explanation,
                                generated_tokens=step+1,input_tokens=prefix_length))
            preds.append(dict(id=row["id"],prediction=ans,status="ok"))
            if compute_ce:
                loss, count = _answer_loss(model,data,i,device)
                loss_sum += loss
                tokens += count
            if (i+1)%50 == 0:
                print(f"{path.stem} {i+1}/{len(data)}",flush=True)
    summary, details = score(data.rows,preds)
    if compute_ce:
        summary.update(target_ce=loss_sum/tokens,target_tokens=tokens)
    atomic_json(path,dict(manifest_sha256=data.digest,summary=summary,details=details,outputs=outputs))
    return summary
