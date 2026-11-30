"""Verify the two CP-5 update methods share the same audited source-answer trajectory."""

STAGES = {"joint":"CP-3 Joint", "sft":"CP-4 SFT", "extra_sft":"CP-5 Full SFT", "lora":"CP-5 LoRA SFT"}


def validate_cp5(stages, comparison, audit):
    full, adapter = stages["extra_sft"], stages["lora"]
    shared = ("parent","tokenizer","seed","train_manifest","val_manifest","scheduler","lr_schedule_sha256",
              "question_order_sha256","exposures_sha256","target_tokens","steps","exposures")
    if not all(full[k] == adapter[k] for k in shared):
        raise ValueError("CP-5 branches differ in data, parent, token budget, order, update schedule or exposure")
    expected = dict(parent_sha256=stages["sft"]["checkpoint_sha256"],target_tokens=audit["target_tokens"],
                    train_manifest=audit["sha256"],question_order=audit["question_order_sha256"],
                    exposures_sha256=audit["exposures_sha256"],steps=audit["steps"],val_manifest=full["val_manifest"],
                    lr_schedule_sha256=full["lr_schedule_sha256"],
                    question_exposures={s:stages[s]["exposures"] for s in ("extra_sft","lora")},
                    branches={s:stages[s]["final_val_ce"] for s in ("extra_sft","lora")},
                    trainable_parameters={s:stages[s]["trainable_parameters"] for s in ("extra_sft","lora")})
    if (any(comparison[k] != v for k,v in expected.items())
            or full["parent"] != {"parent":expected["parent_sha256"]}
            or full["train_manifest"] != audit["sha256"] or full["tokenizer"] != audit["tokenizer_sha256"]
            or full["exposures_sha256"] != audit["exposures_sha256"] or full["question_order_sha256"] != audit["question_order_sha256"]
            or full["target_tokens"] != audit["target_tokens"] or full["steps"] != audit["steps"]
            or full["exposures"] != audit["exposures"] or sum(audit["counts"].values()) != audit["exposures"]
            or audit["source_field"] != "answer" or audit["validation_sha256"] != full["val_manifest"]
            or (audit["exposures"],audit["steps"],audit["epochs"]) != (2000,125,1)
            or audit["counts"] != {"ko_vqa":1400,"en_vqa":200,"textvqa":200,"docvqa":200}
            or full["adaptation"] != "full" or adapter["adaptation"] != "lora"
            or not full["update_routing_bias"] or adapter["update_routing_bias"]
            or full["trainable_parameters"] != full["total_parameters"]
            or not 0 < adapter["trainable_parameters"] < full["trainable_parameters"]
            or adapter["total_parameters"] != full["total_parameters"]+adapter["trainable_parameters"]):
        raise ValueError("CP-5 comparison disagrees with source audit, update methods or parameter counts")
