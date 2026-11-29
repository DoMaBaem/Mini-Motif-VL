"""Batch-one generation cost on the fixed synthetic image used for the native processor check."""
import numpy as np
from PIL import Image, ImageDraw

PROFILE_PROMPT = "What color is the square? Answer briefly."


TIMING_SCOPES = dict(
    end_to_end="synchronized wall time from PIL image and prompt through decoded text, including input transfers",
    preprocessing="CPU image processing and prompt tokenization, before device transfers",
    model="vision encoding and autoregressive generation on device-resident inputs, before CPU text decoding",
    cuda="CUDA-event model interval including host launch/control gaps between model operations",
)


def reference_image():
    image = Image.new("RGB", (256, 192), "white")
    ImageDraw.Draw(image).rectangle((70, 35, 180, 145), fill="red")
    return image


def timing_summary(rows):
    latencies = [r["generation_wall_seconds"] for r in rows]
    total_seconds = sum(latencies)
    counts = sum(r["generated_positions"] for r in rows)
    result = dict(measurements=len(rows), generated_positions=counts, wall_seconds_total=total_seconds,
                  generated_positions_per_second=counts / total_seconds,
                  wall_latency_ms_median=float(np.median(latencies) * 1000),
                  wall_latency_ms_p95=float(np.percentile(latencies, 95) * 1000))
    for key in ("preprocessing", "model"):
        seconds = [r[key + "_wall_seconds"] for r in rows if r.get(key + "_wall_seconds") is not None]
        if seconds:
            result[key + "_wall_ms_median"] = float(np.median(seconds) * 1000)
            result[key + "_wall_ms_p95"] = float(np.percentile(seconds, 95) * 1000)
    cuda = [r["cuda_elapsed_ms"] for r in rows if r["cuda_elapsed_ms"] is not None]
    if cuda:
        cuda_positions = sum(r["generated_positions"] for r in rows if r["cuda_elapsed_ms"] is not None)
        result.update(cuda_elapsed_ms_median=float(np.median(cuda)), cuda_elapsed_ms_p95=float(np.percentile(cuda, 95)),
                      model_generated_positions_per_cuda_second=cuda_positions / (sum(cuda) / 1000),
                      peak_allocated_bytes=max(r["peak_allocated_bytes"] for r in rows),
                      peak_reserved_bytes=max(r["peak_reserved_bytes"] for r in rows))
    return result


def profile(answer):
    image = reference_image()
    for _ in range(20):
        answer(image, PROFILE_PROMPT, 64)
    samples = [answer(image, PROFILE_PROMPT, 64)[1] for _ in range(100)]
    return dict(scope="Batch-one greedy generation", timing_scopes=TIMING_SCOPES,
                image="synthetic red square", image_wh=list(image.size), prompt=PROFILE_PROMPT, max_new_tokens=64,
                warmup=20, repeats=100, samples=samples, **timing_summary(samples))
