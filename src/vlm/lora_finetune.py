"""P4: LoRA fine-tune an open VLM on simulator-labelled block images (answer = one word).

NOT RUN in the authoring sandbox (needs GPU + HuggingFace). Written for CCR; expect first-run debugging.
Trains on block_train (n in 2..4) images, evaluates on test_id / test_ood by next-token logit comparison
STABLE vs UNSTABLE (gives a confidence for calibration analysis).

  python src/vlm/lora_finetune.py --model Qwen/Qwen2-VL-2B-Instruct --data $DATA --out results/lora_qwen2b.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "eval"))
from metrics import acc_ci, ece  # noqa: E402

PROMPT = "This shows a stack of rigid blocks resting on a table under gravity. Will the stack stay standing or collapse? Answer with exactly one word: STABLE or UNSTABLE."
WORDS = ["STABLE", "UNSTABLE"]


def build(proc, rec, png_dir, answer=None):
    img = Image.open(os.path.join(png_dir, f"{rec['id']:05d}.png")).convert("RGB")
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    chat = proc.apply_chat_template(msgs, add_generation_prompt=True)
    return chat, img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-train", type=int, default=4000)
    ap.add_argument("--max-eval", type=int, default=400)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForVision2Seq, AutoProcessor
    proc = AutoProcessor.from_pretrained(a.model)
    model = AutoModelForVision2Seq.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="auto")
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05,
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                                             task_type="CAUSAL_LM"))
    tok = proc.tokenizer
    ids = [tok(w, add_special_tokens=False)["input_ids"][0] for w in WORDS]  # first token of each answer word
    assert ids[0] != ids[1], "answer words share a first token; change WORDS"
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)

    def logits_for(recs, png_dir):
        chats, imgs = zip(*[build(proc, r, png_dir) for r in recs])
        inp = proc(text=list(chats), images=list(imgs), return_tensors="pt", padding=True).to(model.device)
        out = model(**inp)
        return out.logits[:, -1, :][:, ids].float()  # 2-way logits at the first answer position

    tr = [json.loads(l) for l in open(os.path.join(a.data, "block_train.jsonl"))][:a.max_train]
    tr_png = os.path.join(a.data, "block_train_png")
    assert os.path.isdir(tr_png), "build_dataset must be run with a PNG dump for train too (see note in README_RUN.md)"
    model.train()
    for ep in range(a.epochs):
        perm = np.random.permutation(len(tr))
        for i in range(0, len(tr), a.bs):
            b = [tr[j] for j in perm[i:i + a.bs]]
            y = torch.tensor([r["label"] for r in b], device=model.device)
            loss = torch.nn.functional.cross_entropy(logits_for(b, tr_png), y)
            opt.zero_grad(); loss.backward(); opt.step()
            if (i // a.bs) % 50 == 0:
                print(f"ep {ep} step {i // a.bs} loss {loss.item():.4f}", flush=True)
    model.eval()
    res = {"args": vars(a), "splits": {}}
    for split in ["test_id", "test_ood", "cf"]:
        p = os.path.join(a.data, f"block_{split}.jsonl")
        if not os.path.exists(p):
            continue
        recs = [json.loads(l) for l in open(p)][:a.max_eval if split != "cf" else None]
        png = os.path.join(a.data, f"block_{split}_png")
        conf, correct = [], []
        with torch.no_grad():
            for i in range(0, len(recs), a.bs):
                b = recs[i:i + a.bs]
                pr = torch.softmax(logits_for(b, png), -1).cpu()
                conf += pr.max(-1).values.tolist()
                correct += (pr.argmax(-1).numpy() == np.array([r["label"] for r in b])).tolist()
        correct = np.array(correct)
        res["splits"][split] = {"overall": acc_ci(correct), "ece": ece(np.array(conf), correct)}
        if split == "cf":
            res["splits"][split]["pair_acc"] = acc_ci(correct[0::2] & correct[1::2])
        print(split, res["splits"][split]["overall"], flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
