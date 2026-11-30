"""Package an exact Git tree and render a local model card after final evaluation."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import shlex
import shutil
import stat
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "Mini-Motif-VL/"
STAGES = ("joint", "sft", "extra_sft", "lora")
VQA = {"TextVQA": ("VQA_consensus", 1000), "DocVQA": ("ANLS", 1000), "K-MMBench": ("CircularEval", 4329)}


def git(root, *args):
    exe = shutil.which("git") or str(ROOT / ".venv-tools/git-package/usr/bin/git")
    return subprocess.run([exe, "-C", str(root), *map(str,args)], check=True, stdout=subprocess.PIPE).stdout


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_archive(root, path, commit):
    entries = {}
    directories = {PREFIX}
    for line in git(root, "ls-tree", "-rz", commit).split(b"\0"):
        if not line:
            continue
        meta, name = line.split(b"\t", 1)
        mode, kind, oid = meta.decode().split()
        if kind != "blob" or mode not in {"100644", "100755", "120000"}:
            raise ValueError(f"unsupported Git archive entry {name!r}, {mode}")
        name = name.decode()
        entries[PREFIX + name] = (int(mode, 8), oid)
        directories.update(PREFIX + str(p) + "/" for p in PurePosixPath(name).parents if str(p) != ".")
    fmt = git(root, "rev-parse", "--show-object-format").decode().strip()
    with ZipFile(path) as z:
        if z.comment != commit.encode():
            raise ValueError("ZIP comment differs from the exact Git revision")
        names = z.namelist()
        if len(names) != len(set(names)) or set(names) != set(entries) | directories:
            raise ValueError("ZIP paths differ from the complete Git tree")
        for info in z.infolist():
            if info.filename in directories:
                if not info.is_dir():
                    raise ValueError(f"invalid ZIP directory {info.filename}")
                continue
            mode, oid = entries[info.filename]
            # Git's ZIP writer represents ordinary 0644 blobs using DOS defaults.
            archive_mode = info.external_attr >> 16 or stat.S_IFREG | 0o644
            # Git trees record symlinks as 120000; the ZIP writer uses POSIX 120777.
            expected_mode = stat.S_IFLNK | 0o777 if stat.S_ISLNK(mode) else mode
            if archive_mode != expected_mode:
                raise ValueError(f"ZIP mode differs from Git for {info.filename}")
            digest = hashlib.new(fmt, f"blob {info.file_size}\0".encode())
            with z.open(info) as f:
                for block in iter(lambda: f.read(1 << 20), b""):
                    digest.update(block)
            if digest.hexdigest() != oid:
                raise ValueError(f"ZIP content differs from Git blob {info.filename}")
    return len(entries)


def source_archive(root, output, revision):
    commit = git(root, "rev-parse", "--verify", "--end-of-options", revision + "^{commit}").decode().strip()
    output.mkdir(parents=True, exist_ok=True)
    dest = output / f"Mini-Motif-VL-source-{commit[:12]}.zip"
    if not dest.exists():
        with TemporaryDirectory(dir=output) as tmp:
            archive = Path(tmp) / "source.zip"
            git(root, "archive", "--format=zip", "--prefix="+PREFIX, "--output="+str(archive.resolve()), commit)
            verify_archive(root, archive, commit)
            try:
                os.link(archive, dest)
            except FileExistsError:
                pass
    files = verify_archive(root, dest, commit)
    return dict(revision=commit, path=str(dest), files=files, bytes=dest.stat().st_size, sha256=sha256(dest))


def read(path):
    return json.loads(path.read_text())


def verify_bundle(bundle, selected, winner, selection, report_path):
    """Verify the portable artifacts against the same checkpoint used for evaluation."""
    manifest_path = bundle / "manifest.json"
    allowed = {"manifest.json", "config.json", "tokenizer.json", "model.safetensors", "README.md"}
    if any(p.name not in allowed for p in bundle.iterdir()):
        raise ValueError("unexpected files in portable demo bundle")
    if manifest_path.is_symlink():
        raise ValueError("portable bundle manifest must be local")
    manifest = read(manifest_path)
    config = read(bundle / "config.json")
    fmt = "mini-motif-student-v1"
    expected = dict(stage=selected["stage"], variant=winner["variant"],
                    checkpoint_sha256=selected["sha256"], tokenizer_sha256=winner["tokenizer"])
    report_sha = sha256(report_path)
    if read(report_path)["selection"] != selection:
        raise ValueError("final report and model card refer to different selections")
    source = dict(expected, training_commit=winner["code"], val_ce=selected["val_ce"],
                  selection_metric=selected["metric"], steps=winner["steps"], target_tokens=winner["target_tokens"],
                  train_manifest_sha256=winner["train_manifest"], val_manifest_sha256=winner["val_manifest"],
                  parents=winner["parent"], benchmark_ids_sha256=selection["benchmark_ids"],
                  common_language_sha256=selection["lm"], report_sha256=report_sha)
    if (manifest.get("format") != fmt or config.get("format") != fmt
            or config.get("output_projection") != "language.embedding.weight" or config.get("post_multiplier") not in (1.0,2.0)
            or any(manifest["source"].get(k) != v for k,v in source.items())
            or any(config.get(k) != v for k,v in expected.items())):
        raise ValueError("portable bundle provenance differs from the selected evaluated checkpoint")

    files = manifest["files"]
    if set(files) != {"model.safetensors", "config.json", "tokenizer.json"}:
        raise ValueError("portable bundle must declare its weights, configuration and tokenizer")
    for filename,digest in files.items():
        if (bundle / filename).is_symlink() or sha256(bundle / filename) != digest:
            raise ValueError(f"portable bundle checksum mismatch: {filename}")
    if files["tokenizer.json"] != winner["tokenizer"]:
        raise ValueError("portable tokenizer differs from the selected evaluated tokenizer")

    with (bundle / "model.safetensors").open("rb") as stream:
        size = int.from_bytes(stream.read(8), byteorder="little")
        if not 2 <= size <= min(100_000_000, os.fstat(stream.fileno()).st_size - 8):
            raise ValueError("invalid portable safetensors header length")
        header = json.loads(stream.read(size))
    if not any(key != "__metadata__" for key in header):
        raise ValueError("portable safetensors has no weight tensors")
    metadata = header.get("__metadata__", {})
    expected_header = dict(format=fmt, checkpoint_sha256=selected["sha256"],
                           tokenizer_sha256=winner["tokenizer"], config_sha256=files["config.json"])
    if any(metadata.get(k) != v for k,v in expected_header.items()):
        raise ValueError("safetensors metadata differs from selected weights, tokenizer or configuration")
    return {**files, "manifest.json":sha256(manifest_path)}


def publish_card(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with TemporaryDirectory(dir=path.parent) as tmp:
            card = Path(tmp) / "card.md"
            card.write_text(body, encoding="utf8")
            try:
                os.link(card, path)
            except FileExistsError:
                pass
    if path.read_text(encoding="utf8") != body:
        raise ValueError(f"existing model card has different evidence: {path}")


def model_card(root, results, output, archive, tokenizer, bundle):
    final = results / "final-evaluation"
    vlm = results / "vlm-20261128"
    selected = read(vlm / "demo-selection.json")
    alignment = read(vlm / "alignment-selection.json")
    selection = read(final / "selection.json")
    demo = read(final / "demo.json")
    variant, chosen = alignment["variant"], selected["stage"]
    tag = { "joint":"CP-3", "sft":"CP-4", "extra_sft":"CP-5 Full SFT", "lora":"CP-5 LoRA SFT" }
    tasks = {"ko_caption", "en_caption", "ko_vqa", "en_vqa", "textvqa", "docvqa"}
    if selection["demo"] != selected or demo["selection"] != selected or set(demo["examples"]) != tasks:
        raise ValueError("completed six-task demo and selection must agree")
    if sha256(root / tokenizer) != selection["tokenizer"]:
        raise ValueError("final tokenizer hash differs from the selection")
    lm = read(final / "language/summary.json")
    if (lm["evidence"]["row_count"] != 6361 or lm["provenance"]["model"] != selection["lm"]
            or lm["provenance"]["tokenizer"] != selection["tokenizer"]
            or lm["provenance"]["ids"]["question_ids_sha256"] != selection["benchmark_ids"]):
        raise ValueError("incomplete or mismatched CP-1 external evaluation")
    stages, table = {}, []
    for stage in STAGES:
        record = stages[stage] = read(vlm / f"{stage}-{variant}.json")
        internal = read(final / f"{stage}-internal.json")
        external = read(final / f"visual-{stage}/summary.json")
        terminal = read(root / record["run"] / "summary.json")
        digest = selection["vlm"][stage]
        if (record["stage"] != stage or record["variant"] != variant or record["tokenizer"] != selection["tokenizer"]
                or record["checkpoint_sha256"] != digest or internal["checkpoint_sha256"] != digest
                or external["provenance"]["model"]["sha256"] != digest or external["evidence"]["row_count"] != 6329
                or external["provenance"]["benchmark"]["ids_sha256"] != selection["benchmark_ids"]
                or internal["samples"] != 1000 or internal["data_sha256"] != selection["internal_vlm_test"]
                or internal["tokenizer_sha256"] != selection["tokenizer"]
                or not all(math.isfinite(x) for x in (record["final_val_ce"],internal["metrics"]["ce"]))
                or terminal["steps"] != record["steps"] or terminal["target_tokens"] != record["target_tokens"]
                or Path(record["checkpoint"]).name != terminal["checkpoint"]):
            raise ValueError(f"incomplete or mixed stage and evaluation evidence: {stage}")
        scores = []
        for task,(metric,n) in VQA.items():
            r = external["metrics"][task]
            if (r["metric"], r["row_count"]) != (metric,n) or not 0 <= r["score"] <= 1:
                raise ValueError(f"incomplete {stage} {task} evaluation")
            scores.append(r["score"])
        table.append(f"| {tag[stage]} | {record['target_tokens']:,} | {record['final_val_ce']:.6f} | "
                     f"{internal['metrics']['ce']:.6f} | " + " | ".join(f"{v:.4f}" for v in scores) + " |")
    winner = stages[chosen]
    if (selected["checkpoint"] != winner["checkpoint"] or selected["sha256"] != winner["checkpoint_sha256"]
            or sha256(root / winner["checkpoint"]) != selected["sha256"] or selected["val_ce"] != winner["final_val_ce"]
            or any(r["final_val_ce"] <= winner["final_val_ce"] for k,r in stages.items() if k != chosen)):
        raise ValueError("winning checkpoint disagrees with the unique terminal VAL selection")
    full,adapter=stages["extra_sft"],stages["lora"]
    if any(full[k] != adapter[k] for k in ("target_tokens","steps","exposures","train_manifest","exposures_sha256",
                                            "lr_schedule_sha256","parent")) or full["parent"] != {"parent":stages["sft"]["checkpoint_sha256"]}:
        raise ValueError("CP-5 branches disagree in parent, source answers, order or training budget")
    commit = archive["revision"]
    checkpoint = winner["checkpoint"]
    report_path = results / "final-report/provenance.json"
    portable = verify_bundle(bundle, selected, winner, selection, report_path)
    post_path = report_path.parent/"post-training.csv"
    if read(report_path)["outputs"].get("post-training.csv") != sha256(post_path):
        raise ValueError("model card post-training cost table checksum mismatch")
    with post_path.open(encoding="utf8",newline="") as stream:
        post = {row["stage"]:row for row in csv.DictReader(stream)}
    adaptation = adapter["lora"]
    cost_table = []
    for stage in ("extra_sft","lora"):
        row = post[stage]
        if row["checkpoint_sha256"] != selection["vlm"][stage] or int(row["trainable_parameters"]) != stages[stage]["trainable_parameters"]:
            raise ValueError("model card cost source differs from compared checkpoint")
        cost_table.append(f"| {tag[stage]} | {int(row['trainable_parameters']):,} | {float(row['trainable_pct']):.3f}% | "
                          f"{float(row['training_wall_hours']):.4f} | {float(row['peak_allocated_gib']):.3f} | "
                          f"{float(row['targets_per_update_second']):.1f} |")
    demo_cmd = shlex.join(["python", "-m", "demo.generate", "--bundle", "student-demo",
                           "--image", "example.jpg", "--prompt", "이미지를 설명해 주세요."])
    checksums = "\n".join(f"| `{file}` | `{portable[file]}` |" for file in
                          ("model.safetensors", "config.json", "tokenizer.json", "manifest.json"))
    body = f"""---
language:
- ko
- en
library_name: pytorch
pipeline_tag: image-text-to-text
tags:
- vision-language
- research
---

# Mini-Motif-VL {tag[chosen]}

이미지 한 장과 한국어·영어 질문을 받아 짧은 캡션이나 답을 생성하는 연구용 모델입니다. 단일 GPU에서 Vision 구조와 학습 단계의 영향을 통제 비교하기 위해 만들었습니다.

## 모델과 선정

Vision 후보 **{variant}**를 공통 캡션 VAL로 선정했습니다. 224×224 이미지의 196개 패치를 49개 visual token으로 병합합니다. 12층 Decoder는 1층 Dense와 11층 MoE로 구성되며 32,768개 어휘를 사용합니다. 공통 언어 사전학습은 한국어 140M과 영어 60M target tokens를 사용했습니다. 최종 데모 체크포인트는 공통 내부 VAL 1,000표본의 CE가 가장 낮은 **{tag[chosen]}**입니다.

## 측정 결과

Val 및 Test CE는 유효 응답 토큰 기준입니다. 외부 점수는 0–1 척도입니다. TextVQA와 DocVQA는 각각 고정 1,000문항, K-MMBench는 4,329개 회전 문항을 원 질문 단위로 집계했습니다.

| 단계 | 단계 학습 target tokens | VAL CE | Test CE | TextVQA consensus | DocVQA ANLS | K-MMBench CircularEval |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(table)}

## CP-5 학습 효율

LoRA는 Decoder의 `{", ".join(adaptation['targets'])}` 선형층에 rank {adaptation['rank']}, alpha {adaptation['alpha']}, dropout {adaptation['dropout']}을 사용했습니다. 원래 파라미터와 라우팅 bias는 고정했습니다.

공통 CP-4에서 고정한 원천 정답 {full['exposures']:,}개와 {full['target_tokens']:,}개 유효 응답 토큰을 같은 순서로 {full['steps']:,}회 업데이트했습니다. 시간에는 검증과 저장이 포함됩니다. 처리량은 최적화 업데이트 시간 기준입니다. LoRA의 학습 파라미터 비율은 어댑터를 포함한 학습 시점의 파라미터 수로 계산했습니다.

| 학습 방식 | 학습 파라미터 | 학습 가능 비율 | GPU 시간 (h) | Peak allocated VRAM (GiB) | 유효 토큰/s |
|---|---:|---:|---:|---:|---:|
{chr(10).join(cost_table)}

## 재현

- 공통 CP-1 Language SHA-256 `{selection['lm']}` · 고정 1,800문항 KMMLU 45분야 macro accuracy {lm['metrics']['KMMLU']['macro_accuracy']:.4f}
- 선정 체크포인트 `{checkpoint}` · SHA-256 `{selected['sha256']}`
- 학습 커밋 `{winner['code']}` · 선택한 단계의 학습 manifest SHA-256 `{winner['train_manifest']}`
- SuperBPE `{tokenizer}` · SHA-256 `{selection['tokenizer']}`
- 공통 외부 평가 ID SHA-256 `{selection['benchmark_ids']}` · 내부 Test SHA-256 `{selection['internal_vlm_test']}`
- 최종 결과 출처 `results/final-report/provenance.json` · SHA-256 `{sha256(report_path)}`
- 제출 소스 ZIP `{Path(archive['path']).name}` · SHA-256 `{archive['sha256']}`. [GitHub 소스](https://github.com/DoMaBaem/Mini-Motif-VL/tree/{commit})

## 휴대용 데모

제출 소스 ZIP을 풀거나 위 커밋을 체크아웃한 후, 프로젝트 루트에 모델 폴더 전체를 `student-demo/`로 둡니다. 프로젝트의 PyTorch 환경에서 아래 명령을 실행하세요. `example.jpg`는 직접 준비한 이미지 경로입니다. 추론에는 폴더 안의 가중치, 구성, 토크나이저를 사용합니다.

```bash
{demo_cmd}
```

번들의 원본 학습 체크포인트는 `{selected['sha256']}`입니다. `manifest.json`은 학습 단계·구조·커밋과 선정 기준을 기록합니다. 아래 해시는 이 카드와 함께 검증한 파일입니다.

| 파일 | SHA-256 |
|---|---|
{checksums}

## 데이터와 사용 조건

언어 manifest는 `data-cache/language-documents-200m`, 멀티모달 분할은 `data-cache/multimodal/dataset.json`, 최종 평가와 데모 근거는 `results/final-evaluation`에서 확인할 수 있습니다. 원본 데이터 이용에는 각 제공처의 사용 조건이 적용됩니다.

- [ImageNet-100](https://huggingface.co/datasets/clane9/imagenet-100), [FineWeb2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2), [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)
- [ko-coco-bal](https://huggingface.co/datasets/kms7530/ko-coco-bal), [Ko-LLaVA-Instruct-150K](https://huggingface.co/datasets/etri-vilab/Ko-LLaVA-Instruct-150K), [The Cauldron](https://huggingface.co/datasets/HuggingFaceM4/the_cauldron), [COCO 이미지 이용 조건](https://cocodataset.org/#termsofuse)
- CP-5 Full SFT와 LoRA SFT는 동일한 원천 정답 manifest를 사용했습니다. SHA-256 `{full['train_manifest']}`. LoRA 평가는 어댑터를 병합한 Student 가중치를 사용했습니다.

## 한계

전체 문맥 512토큰에 이미지·프롬프트·생성 예산이 모두 포함됩니다. 224×224 입력에서는 작은 글씨나 숫자를 구별하기 어려울 수 있습니다. 문서 판독과 수량 응답을 사용할 때는 원본 이미지로 확인해야 합니다. 성능 수치는 고정 평가 문항과 Seed 42의 단일 학습에 해당합니다.
"""
    dest = output / f"model-card-{commit[:12]}-{selected['sha256'][:12]}" / "README.md"
    destinations = (dest, bundle / "README.md")
    for path in destinations:
        if path.is_symlink() or (path.exists() and path.read_text(encoding="utf8") != body):
            raise ValueError(f"existing model card has different evidence: {path}")
    for path in destinations:
        publish_card(path, body)
    return dest


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--revision", default="refs/remotes/origin/main")
    cli.add_argument("--output", type=Path, default=Path("runs/submission"))
    cli.add_argument("--results", type=Path, default=Path("results"))
    cli.add_argument("--tokenizer", type=Path, default=Path("data-cache/tokenizers-200m/super32/tokenizer.json"))
    cli.add_argument("--bundle", type=Path, default=Path(os.environ.get("VLM_RUNS", "runs/vlm-series-20261128")) / "submission/student-demo",
                     help="verified portable demo directory produced by scripts/package_demo.py")
    cli.add_argument("--archive-only", action="store_true")
    args = cli.parse_args()
    os.chdir(ROOT)
    archive = source_archive(ROOT, args.output, args.revision)
    print(json.dumps(archive), flush=True)
    if not args.archive_only:
        print(model_card(ROOT, args.results, args.output, archive, args.tokenizer, args.bundle))
        print(args.bundle / "README.md")
