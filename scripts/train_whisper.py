"""Fine-tune Whisper with LoRA on numeric Korean speech, then save a merged model for run_asr.py.

Training data comes from build_train_text.py + synthesize_tts.py --train and
build_fleurs_subset.py --train. Both keep the evaluation set out; this script checks again and
refuses to train on any utterance whose id or sentence is in the evaluation metadata.

    python scripts/train_whisper.py --model openai/whisper-small --out checkpoints/whisper-small-num
    python scripts/run_asr.py --model checkpoints/whisper-small-num --system whisper-small+NumFT
"""
import argparse
import csv
import json
import math
import os
import random
import time

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset

# Evaluation sets and the dev set: none of their utterances or sentences may be trained on.
EVAL_META = ["data/synthetic/metadata.csv", "data/fleurs_num/metadata.csv", "data/recorded/sentences.csv",
             "dev_data/synthetic/metadata.csv"]


def load_rows(meta_paths):
    rows = []
    for p in meta_paths:
        base = os.path.dirname(p)
        with open(p, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("audio"):
                    rows.append({"id": r["id"], "text": r["text"], "category": r["category"],
                                 "path": os.path.join(base, r["audio"].replace("\\", "/"))})
    return rows


def check_no_eval_overlap(rows, eval_meta):
    ids, texts = set(), set()
    for p in eval_meta:
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                ids.add(r["id"])
                texts.add(r["text"])
    bad = [r["id"] for r in rows if r["id"] in ids or r["text"] in texts]
    if bad:
        raise SystemExit(f"{len(bad)} training utterances are in the evaluation set, e.g. {bad[:3]}")
    return len(texts)


def load_audio(path):
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        import librosa
        audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
    return audio


class SpeechSet(Dataset):
    def __init__(self, rows, augment):
        self.rows, self.augment = rows, augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        audio = load_audio(r["path"])
        if self.augment:
            rng = np.random.default_rng()
            audio = audio * rng.uniform(0.5, 1.2)
            if rng.random() < 0.5:
                # Clean TTS audio is easier than real speech; add noise at 15-40 dB SNR.
                snr = rng.uniform(15, 40)
                power = float(np.mean(audio ** 2)) + 1e-10
                audio = audio + rng.normal(0, math.sqrt(power / 10 ** (snr / 10)), size=audio.shape).astype(np.float32)
        return audio[: 30 * 16000], r["text"]


class Collator:
    def __init__(self, proc, decoder_start_id):
        self.proc, self.start = proc, decoder_start_id

    def __call__(self, batch):
        audios, texts = zip(*batch)
        feats = self.proc.feature_extractor(list(audios), sampling_rate=16000, return_tensors="pt").input_features
        tok = self.proc.tokenizer(list(texts), padding=True, truncation=True, max_length=440, return_tensors="pt")
        labels = tok.input_ids.masked_fill(tok.attention_mask.eq(0), -100)
        if (labels[:, 0] == self.start).all():
            labels = labels[:, 1:]  # the model puts the start token back when it shifts labels right
        return feats, labels


def evaluate_loss(model, loader, device, amp_dtype):
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for feats, labels in loader:
            with torch.autocast(device_type=device, dtype=amp_dtype, enabled=amp_dtype is not None):
                loss = model(input_features=feats.to(device), labels=labels.to(device)).loss
            total += loss.item() * len(labels)
            n += len(labels)
    model.train()
    return total / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/whisper-small")
    ap.add_argument("--train_meta", nargs="+", default=["train_data/synthetic/metadata.csv", "train_data/fleurs_train/metadata.csv"])
    ap.add_argument("--eval_meta", nargs="*", default=EVAL_META, help="checked so that none of it is trained on")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--lora_r", type=int, default=32)
    ap.add_argument("--val_frac", type=float, default=0.05)
    ap.add_argument("--max_rows", type=int, default=0, help="debug: use only this many training rows")
    ap.add_argument("--grad_ckpt", action="store_true", help="gradient checkpointing for large models")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    from peft import LoraConfig, get_peft_model
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rows = load_rows(args.train_meta)
    n_eval = check_no_eval_overlap(rows, args.eval_meta)
    random.shuffle(rows)
    if args.max_rows:
        rows = rows[: args.max_rows]
    n_val = max(1, int(len(rows) * args.val_frac))
    val_rows, train_rows = rows[:n_val], rows[n_val:]
    print(f"train {len(train_rows)}, val {len(val_rows)} (checked against {n_eval} evaluation sentences)")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    else:
        amp_dtype = None
    proc = WhisperProcessor.from_pretrained(args.model)
    proc.tokenizer.set_prefix_tokens(language="korean", task="transcribe", predict_timestamps=False)
    model = WhisperForConditionalGeneration.from_pretrained(args.model, torch_dtype=torch.float32)
    model.config.forced_decoder_ids = None
    model.config.apply_spec_augment = True
    model.config.mask_time_prob = 0.05
    if args.grad_ckpt:
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lora = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
                      target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"])
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    model.to(device).train()

    collate = Collator(proc, model.config.decoder_start_token_id)
    train_dl = DataLoader(SpeechSet(train_rows, augment=True), batch_size=args.batch_size, shuffle=True,
                          collate_fn=collate, num_workers=args.workers, drop_last=len(train_rows) > args.batch_size)
    val_dl = DataLoader(SpeechSet(val_rows, augment=False), batch_size=args.batch_size, collate_fn=collate,
                        num_workers=args.workers)
    steps = max(1, math.ceil(len(train_dl) * args.epochs / args.grad_accum))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, args.warmup)) * max(0.0, (steps - s) / steps))
    scaler = torch.amp.GradScaler(enabled=amp_dtype == torch.float16)

    history = [{"step": 0, "val_loss": evaluate_loss(model, val_dl, device, amp_dtype)}]
    print(f"step 0/{steps} val_loss {history[-1]['val_loss']:.4f}")
    t0, step, micro, running = time.time(), 0, 0, []
    eval_every = max(1, steps // 6)
    while step < steps:
        for feats, labels in train_dl:
            with torch.autocast(device_type=device, dtype=amp_dtype, enabled=amp_dtype is not None):
                loss = model(input_features=feats.to(device), labels=labels.to(device)).loss / args.grad_accum
            scaler.scale(loss).backward()
            running.append(loss.item() * args.grad_accum)
            micro += 1
            if micro % args.grad_accum:
                continue
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            if step % eval_every == 0 or step == steps:
                vl = evaluate_loss(model, val_dl, device, amp_dtype)
                history.append({"step": step, "train_loss": float(np.mean(running)), "val_loss": vl})
                print(f"step {step}/{steps} train_loss {np.mean(running):.4f} val_loss {vl:.4f} ({time.time() - t0:.0f}s)")
                running = []
            if step >= steps:
                break

    model = model.merge_and_unload()
    model.config.apply_spec_augment = False
    model.config.use_cache = True
    os.makedirs(args.out, exist_ok=True)
    model.to(torch.float16).save_pretrained(args.out)
    proc.save_pretrained(args.out)
    with open(os.path.join(args.out, "train_info.json"), "w", encoding="utf-8") as f:
        json.dump({"base_model": args.model, "train_meta": args.train_meta, "n_train": len(train_rows),
                   "n_val": len(val_rows), "args": vars(args), "seconds": round(time.time() - t0, 1),
                   "history": history}, f, ensure_ascii=False, indent=1)
    print(f"saved merged model to {args.out}")


if __name__ == "__main__":
    main()
