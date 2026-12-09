import argparse
import asyncio
import csv
import os
import subprocess
import tempfile

import numpy as np
import soundfile as sf

RATES = ["+0%", "+15%", "-10%"]
# Training audio uses other speakers and speeds than the evaluation set (ko-KR voices, RATES above).
TRAIN_RATES = ["+5%", "-5%", "+20%", "-15%", "+10%"]
TRAIN_PITCHES = ["+0Hz", "-20Hz", "+15Hz"]


async def _edge_voices(voice_set="ko"):
    import edge_tts
    voices = await edge_tts.list_voices()
    if voice_set == "ko":
        return sorted(v["ShortName"] for v in voices if v["Locale"] == "ko-KR")
    # Multilingual voices of other locales read Korean text; none of them is in the evaluation set.
    return sorted(v["ShortName"] for v in voices if "Multilingual" in v["ShortName"] and v["Locale"] != "ko-KR")


async def _edge_one(text, voice, rate, mp3_path, pitch="+0Hz"):
    import edge_tts
    await edge_tts.Communicate(text, voice, rate=rate, pitch=pitch).save(mp3_path)


def mp3_to_16k(mp3_path):
    wav = os.path.splitext(mp3_path)[0] + ".16k.wav"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", mp3_path, "-ac", "1", "-ar", "16000", wav], check=True)
    audio, _ = sf.read(wav, dtype="float32")
    os.remove(wav)
    return audio


def _synth_plan(plan, out_dir, concurrency, drop_failures):
    """plan: (row, voice, rate, pitch) per utterance. Requests run concurrently; audio goes to out_dir/audio."""
    tmp_dir = tempfile.mkdtemp()

    async def run_all():
        sem = asyncio.Semaphore(concurrency)
        done = 0

        async def one(i, r, voice, rate, pitch):
            nonlocal done
            mp3 = os.path.join(tmp_dir, f"{i}.mp3")
            async with sem:
                for attempt in range(4):
                    try:
                        await _edge_one(r["spoken"], voice, rate, mp3, pitch)
                        break
                    except Exception:
                        if attempt == 3:
                            if drop_failures:
                                return None
                            raise
                        await asyncio.sleep(2 * (attempt + 1))
            done += 1
            if done % 50 == 0:
                print(f"  tts {done}/{len(plan)}")
            return mp3

        return await asyncio.gather(*(one(i, *p) for i, p in enumerate(plan)))

    mp3s = asyncio.run(run_all())
    kept = []
    for (r, voice, rate, pitch), mp3 in zip(plan, mp3s):
        if mp3 is None:
            continue
        rel = "audio/" + r["id"] + ".flac"
        sf.write(os.path.join(out_dir, rel), mp3_to_16k(mp3), 16000, format="FLAC")
        os.remove(mp3)
        r.update({"audio": rel, "tts": "edge-tts", "voice": voice, "rate": rate if pitch == "+0Hz" else f"{rate} {pitch}"})
        kept.append(r)
    os.rmdir(tmp_dir)
    return kept


def synth_edge(rows, out_dir, concurrency=1):
    """Evaluation-style audio (evaluation and dev sets): ko-KR voices and RATES, assigned by row order."""
    voices = asyncio.run(_edge_voices())
    if not voices:
        raise RuntimeError("no ko-KR voices")
    print("edge-tts voices:", voices)
    plan = [(r, voices[i % len(voices)], RATES[(i // len(voices)) % len(RATES)], "+0Hz") for i, r in enumerate(rows)]
    return _synth_plan(plan, out_dir, concurrency, drop_failures=False)


def synth_edge_train(rows, out_dir, concurrency=8):
    """Training audio: multilingual voices, other speeds and pitches, several requests at once."""
    voices = asyncio.run(_edge_voices("multi"))
    if not voices:
        raise RuntimeError("no multilingual voices")
    print("edge-tts training voices:", voices)
    plan = []
    for i, r in enumerate(rows):
        voice = voices[i % len(voices)]
        rate = TRAIN_RATES[(i // len(voices)) % len(TRAIN_RATES)]
        pitch = TRAIN_PITCHES[(i // (len(voices) * len(TRAIN_RATES))) % len(TRAIN_PITCHES)]
        plan.append((r, voice, rate, pitch))
    kept = _synth_plan(plan, out_dir, concurrency, drop_failures=True)
    print(f"synthesized {len(kept)}/{len(rows)} (failed requests are dropped)")
    return kept


def synth_mms(rows, out_dir):
    import torch
    from transformers import AutoTokenizer, VitsModel
    import librosa
    tok = AutoTokenizer.from_pretrained("facebook/mms-tts-kor")
    model = VitsModel.from_pretrained("facebook/mms-tts-kor").eval()
    roman = None
    if getattr(tok, "is_uroman", False):
        import uroman as ur
        roman = ur.Uroman()
    for i, r in enumerate(rows):
        text = roman.romanize_string(r["spoken"]) if roman else r["spoken"]
        with torch.no_grad():
            wav = model(**tok(text, return_tensors="pt")).waveform[0].numpy()
        wav = librosa.resample(wav.astype(np.float32), orig_sr=model.config.sampling_rate, target_sr=16000)
        rel = "audio/" + r["id"] + ".flac"
        sf.write(os.path.join(out_dir, rel), wav, 16000, format="FLAC")
        r.update({"audio": rel, "tts": "mms-tts-kor", "voice": "mms", "rate": "+0%"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default="data/synthetic/metadata.csv")
    ap.add_argument("--backend", choices=["edge", "mms"], default="edge")
    ap.add_argument("--train", action="store_true",
                    help="training audio: multilingual voices and other speeds, never the evaluation voices")
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()
    out_dir = os.path.dirname(args.meta)
    os.makedirs(os.path.join(out_dir, "audio"), exist_ok=True)
    with open(args.meta, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if args.train:
        rows = synth_edge_train(rows, out_dir, args.concurrency)
    elif args.backend == "edge":
        try:
            rows = synth_edge(rows, out_dir, args.concurrency)
        except Exception as e:
            print(f"edge-tts failed ({e}); falling back to MMS-TTS")
            synth_mms(rows, out_dir)
    else:
        synth_mms(rows, out_dir)
    fields = ["id", "category", "text", "spoken", "audio", "tts", "voice", "rate"]
    with open(args.meta, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows({k: r.get(k, "") for k in fields} for r in rows)
    print(f"synthesized {len(rows)} utterances")


if __name__ == "__main__":
    main()
