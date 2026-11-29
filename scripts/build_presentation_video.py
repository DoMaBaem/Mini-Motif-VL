"""Create a narrated, subtitled MP4 from the actual presentation frames and speaker notes."""
import argparse
import ctypes
import ctypes.util
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path


FPS = 25


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ffmpeg_path():
    executable = shutil.which("ffmpeg")
    if executable:
        return executable
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def narrate(phrases, speed):
    library = ctypes.util.find_library("espeak-ng")
    if not library:
        raise RuntimeError("Korean offline narration requires libespeak-ng and its Korean voice data")
    engine = ctypes.CDLL(library)
    rate = engine.espeak_Initialize(2, 0, None, 0)  # Synchronous samples without a sound device.
    if rate <= 0:
        raise RuntimeError("eSpeak NG failed to initialize")
    callback_type = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_short), ctypes.c_int, ctypes.c_void_p)
    chunks = []

    @callback_type
    def collect(samples, count, _events):
        if samples and count:
            chunks.append(ctypes.string_at(samples, 2 * count))
        return 0

    try:
        engine.espeak_SetSynthCallback(collect)
        if engine.espeak_SetVoiceByName(b"ko") or engine.espeak_SetParameter(1, speed, 0):
            raise RuntimeError("the Korean narration voice or rate was unavailable")
        samples = []
        for phrase in phrases:
            text = ctypes.create_string_buffer(phrase.encode("utf-8"))
            chunks.clear()
            if engine.espeak_Synth(text, len(text), 0, 1, 0, 1, None, None) or engine.espeak_Synchronize():
                raise RuntimeError("speech synthesis failed")
            data = b"".join(chunks)
            if not data:
                raise ValueError("empty synthesized speech")
            samples.append(data)
    finally:
        engine.espeak_Terminate()
    return rate, samples


def srt_time(seconds):
    milliseconds = round(seconds * 1000)
    minutes, rest = divmod(milliseconds, 60000)
    seconds, ms = divmod(rest, 1000)
    return f"{minutes//60:02}:{minutes%60:02}:{seconds:02},{ms:03}"


def render(manifest, output, duration):
    from PIL import Image

    slides = json.loads(manifest.read_text())["slides"]
    if not slides or not all(s["title"].strip() and s["notes"].strip() for s in slides):
        raise ValueError("every presentation slide needs a title and actual speaker notes")
    images = [(manifest.parent / s["png"]).resolve(strict=True) for s in slides]
    for path in images:
        with Image.open(path) as im:
            if im.size != (1920, 1080):
                raise ValueError(f"expected a 1920×1080 presentation frame: {path}")
    frame_hashes = [digest(path) for path in images]
    for slide, actual in zip(slides, frame_hashes, strict=True):
        if "sha256" in slide and slide["sha256"] != actual:
            raise ValueError(f"slide frame checksum mismatch: {slide['title']}")
    ffmpeg = ffmpeg_path()
    version = subprocess.check_output([ffmpeg, "-version"], text=True).splitlines()[0]
    inputs = {"manifest":digest(manifest), "frames":frame_hashes,
              "renderer":digest(Path(__file__)), "requested_seconds":duration, "fps":FPS,
              "narration":"eSpeak NG, ko", "ffmpeg":version}
    receipt = output.with_suffix(".video.json")
    if output.is_file() and receipt.is_file():
        previous = json.loads(receipt.read_text())
        if previous["inputs"] == inputs and previous["sha256"] == digest(output):
            return previous
    output.parent.mkdir(parents=True, exist_ok=True)
    sentences = [re.split(r"(?<=[.!?。])\s+|\n+", s["notes"].strip()) for s in slides]
    flat = [line for group in sentences for line in group]
    rate, spoken = narrate(flat, 160)
    # Reserve a short pause for the viewer to read each visual and hear the next one.
    gap = 1.2
    seconds = sum(len(b) for b in spoken) / (2 * rate)
    if duration is not None:
        available = duration - gap * len(slides)
        if available <= 0:
            raise ValueError("duration is too short for the slide count")
        speed = min(245, max(100, round(160 * seconds / available)))
        if abs(speed - 160) > 8:
            rate, spoken = narrate(flat, speed)
            seconds = sum(len(b) for b in spoken) / (2 * rate)
        tempo = seconds / available
        if not 0.62 <= tempo <= 1.55:
            raise ValueError(f"speaker notes cover {seconds:.1f}s of speech for {available:.1f}s available")
    else:
        tempo = 1.0
    frames_total = round((seconds / tempo + gap * len(slides)) * FPS)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        work = Path(temp)
        pcm_path = work/"audio.wav"
        concat = ["ffconcat version 1.0"]
        captions = []
        times = []
        index = previous_frame = 0
        ideal_time = 0.0
        with wave.open(str(pcm_path), "wb") as full:
            full.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            for i, (slide, path, lines) in enumerate(zip(slides, images, sentences, strict=True)):
                samples = spoken[index:index + len(lines)]
                index += len(lines)
                lengths = [len(s) / (2 * rate) for s in samples]
                ideal_time += gap + sum(lengths) / tempo
                end_frame = round(ideal_time * FPS)
                if end_frame <= previous_frame:
                    raise ValueError("empty slide time")
                start = previous_frame / FPS
                end = end_frame / FPS
                start_samples = round(start * rate)
                end_samples = round(end * rate)
                samples_needed = end_samples - start_samples
                name = f"slide-{i:02d}.png"
                (work/name).symlink_to(path)
                concat.extend([f"file '{name}'", f"duration {end-start:.8f}"])
                src = work/"speech.wav"
                with wave.open(str(src), "wb") as stream:
                    stream.setparams((1, 2, rate, 0, "NONE", "not compressed"))
                    stream.writeframes(b"".join(samples))
                cmd = [ffmpeg,"-v","error","-nostdin","-i",str(src),"-af",f"atempo={tempo:.9f}",
                       "-f","s16le","-ac","1","-ar",str(rate),"pipe:1"]
                pcm = subprocess.run(cmd, stdout=subprocess.PIPE, check=True).stdout
                lead = round(0.25 * rate)
                if len(pcm)//2 + lead > samples_needed:
                    raise ValueError("narration exceeds its slide duration")
                full.writeframes(b"\0" * (lead * 2) + pcm + b"\0" * ((samples_needed - lead) * 2 - len(pcm)))
                clock = start + lead / rate
                actual = len(pcm) / (2 * rate)
                for text, length in zip(lines, lengths, strict=True):
                    next_time = clock + actual * length / sum(lengths)
                    captions.extend([str(len(captions)//4+1), f"{srt_time(clock)} --> {srt_time(next_time)}", text, ""])
                    clock = next_time
                times.append(dict(title=slide["title"], start=start, end=end))
                previous_frame = end_frame
        if previous_frame != frames_total or (duration is not None and frames_total != round(duration * FPS)):
            raise ValueError("video frame accounting mismatch")
        concat.append(f"file '{name}'")
        (work/"frames.txt").write_text("\n".join(concat)+"\n")
        (work/"notes.srt").write_text("\n".join(captions)+"\n")
        video = work/"presentation.mp4"
        cmd = [ffmpeg,"-v","error","-nostdin","-f","concat","-safe","0","-i",str(work/"frames.txt"),
               "-i",str(pcm_path),"-i",str(work/"notes.srt"),"-map","0:v","-map","1:a","-map","2:s",
               "-vf",f"fps={FPS},format=yuv420p","-filter_threads","1","-threads","2","-c:v","libx264",
               "-preset","veryfast","-tune","stillimage","-crf","22","-c:a","aac","-b:a","96k",
               "-c:s","mov_text","-metadata:s:a:0","language=kor","-metadata:s:s:0","language=kor",
               "-t",f"{frames_total/FPS:.3f}","-movflags","+faststart",str(video)]
        subprocess.run(cmd, check=True)
        value = dict(inputs=inputs, sha256=digest(video), seconds=frames_total/FPS, frames=frames_total,
                     audio_sample_rate=rate, slides=times)
        evidence = work/"receipt.json"
        evidence.write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n")
        os.replace(video, output)
        os.replace(evidence, receipt)
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("progress","final"), required=True)
    parser.add_argument("--directory", type=Path, default=Path("runs/submission"))
    args = parser.parse_args()
    path = args.directory/f"Mini-Motif-VL-{args.mode}.mp4"
    value = render(args.directory/f"{args.mode}-slides/slides.json", path, 300 if args.mode=="final" else None)
    print(f"{path}: {value['seconds']:.2f}s, {len(value['slides'])} slides, SHA-256 {value['sha256']}")
