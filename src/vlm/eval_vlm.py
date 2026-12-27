"""Zero-shot evaluation of an open-weight VLM on the image / text / both conditions.

NOT RUN in the authoring sandbox (no GPU, no HuggingFace access). Written for CCR.
Condition C_img: image only. C_txt: structured state as JSON only. C_both: both.
Greedy decoding, fixed prompts (3 paraphrases), answer parsed by a strict regex; unparseable -> counted wrong
and reported separately.

  python src/vlm/eval_vlm.py --model Qwen/Qwen2-VL-7B-Instruct --data $DATA --task block \
      --split test_id --cond img --out results/vlm_qwen7b_block_test_id_img.jsonl
"""
import argparse
import json
import os
import re

import numpy as np
from PIL import Image

PROMPTS = {
    "block": [
        "This shows a stack of rigid blocks resting on a table under gravity. Will the stack stay standing or collapse? Answer with exactly one word: STABLE or UNSTABLE.",
        "Look at the tower of blocks. Assuming ordinary gravity and friction, does it remain standing (STABLE) or fall over (UNSTABLE)? Reply with one word.",
        "Predict the physical outcome for this block tower: STABLE or UNSTABLE. Reply with only that word.",
    ],
    "gear": [
        "Gears are meshed with their tangent neighbours. The input gear (marked IN) turns clockwise. Does the gear marked '?' turn CLOCKWISE or COUNTERCLOCKWISE? Answer with exactly one word.",
        "Following the chain of meshing gears from the input gear, in which direction does the red-outlined gear rotate? Reply CLOCKWISE or COUNTERCLOCKWISE.",
        "The blue arrow shows the input gear's rotation. Give the rotation direction of the gear marked '?': CLOCKWISE or COUNTERCLOCKWISE (one word).",
    ],
}
LABELS = {"block": ["STABLE", "UNSTABLE"], "gear": ["CLOCKWISE", "COUNTERCLOCKWISE"]}


def parse(task, text):
    t = text.upper()
    a, b = LABELS[task]
    if task == "gear":  # COUNTERCLOCKWISE contains CLOCKWISE
        if re.search(r"COUNTER[\s-]?CLOCKWISE|ANTI[\s-]?CLOCKWISE", t):
            return 1
        return 0 if "CLOCKWISE" in t else None
    if "UNSTABLE" in t:
        return 1
    return 0 if "STABLE" in t else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--task", choices=["block", "gear"], required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--cond", choices=["img", "txt", "both"], required=True)
    ap.add_argument("--size", type=int, default=256, help="PNG size dumped by build_dataset --png-size")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForVision2Seq, AutoProcessor
    proc = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForVision2Seq.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="auto")
    recs = [json.loads(l) for l in open(os.path.join(args.data, f"{args.task}_{args.split}.jsonl"))]
    if args.limit:
        recs = recs[:args.limit]
    png_dir = os.path.join(args.data, f"{args.task}_{args.split}_png")
    with open(args.out, "w") as fo:
        for r in recs:
            for pi, prompt in enumerate(PROMPTS[args.task]):
                content, images = [], []
                if args.cond in ("img", "both"):
                    images.append(Image.open(os.path.join(png_dir, f"{r['id']:05d}.png")).convert("RGB"))
                    content.append({"type": "image"})
                text = prompt
                if args.cond in ("txt", "both"):
                    text += "\nScene state (JSON, metres, bottom to top):\n" + json.dumps(r["state"])
                content.append({"type": "text", "text": text})
                msgs = [{"role": "user", "content": content}]
                chat = proc.apply_chat_template(msgs, add_generation_prompt=True)
                inp = proc(text=[chat], images=images or None, return_tensors="pt").to(model.device)
                with torch.no_grad():
                    out = model.generate(**inp, max_new_tokens=32, do_sample=False)
                ans = proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
                pred = parse(args.task, ans)
                fo.write(json.dumps({"id": r["id"], "prompt": pi, "label": r["label"], "pred": pred,
                                     "raw": ans, "n": r["n"], "margin": r.get("margin"),
                                     "pair": r.get("pair"), "role": r.get("role")}) + "\n")
            fo.flush()


if __name__ == "__main__":
    main()
