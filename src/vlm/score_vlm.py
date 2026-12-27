"""Logit-scoring evaluation: no text generation. score = log P(class1 first token) - log P(class0 first token)."""
import argparse
import json
import os
import sys

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_vlm import PROMPTS, LABELS  # noqa: E402

# gear words CLOCKWISE / COUNTERCLOCKWISE share a first token, so score single letters instead
GEAR_AB = [
    "Gears are meshed with their tangent neighbours. The input gear (marked IN) turns clockwise. Does the gear marked '?' turn clockwise or counterclockwise? Answer with exactly one letter: A for clockwise, B for counterclockwise.",
    "Following the chain of meshing gears from the input gear, in which direction does the red-outlined gear rotate? Reply with one letter: A = clockwise, B = counterclockwise.",
    "The blue arrow shows the input gear's rotation. Give the rotation direction of the gear marked '?': A (clockwise) or B (counterclockwise). One letter only.",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--task", choices=["block", "gear"], required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--cond", choices=["img", "txt", "both"], required=True)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForVision2Seq, AutoProcessor
    proc = AutoProcessor.from_pretrained(a.model)
    model = AutoModelForVision2Seq.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="auto")
    model.eval()
    tok = proc.tokenizer

    def first_ids(word):
        return sorted({tok(v, add_special_tokens=False)["input_ids"][0] for v in (word, word.capitalize(), word.lower())})
    words = ("A", "B") if a.task == "gear" else tuple(LABELS[a.task])
    prompts = GEAR_AB if a.task == "gear" else PROMPTS[a.task]
    ids0, ids1 = first_ids(words[0]), first_ids(words[1])
    assert not (set(ids0) & set(ids1)), f"class words share first tokens: {ids0} {ids1}"
    print("class0 ids", ids0, [tok.decode([i]) for i in ids0], "class1 ids", ids1, [tok.decode([i]) for i in ids1], flush=True)

    recs = [json.loads(l) for l in open(os.path.join(a.data, f"{a.task}_{a.split}.jsonl"))]
    if a.limit:
        recs = recs[:a.limit]
    png_dir = os.path.join(a.data, f"{a.task}_{a.split}_png")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fo:
        for r in recs:
            for pi, prompt in enumerate(prompts):
                content, images = [], []
                if a.cond in ("img", "both"):
                    images.append(Image.open(os.path.join(png_dir, f"{r['id']:05d}.png")).convert("RGB"))
                    content.append({"type": "image"})
                text = prompt
                if a.cond in ("txt", "both"):
                    text += "\nScene state (JSON, metres, bottom to top):\n" + json.dumps(r["state"])
                content.append({"type": "text", "text": text})
                chat = proc.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True)
                inp = proc(text=[chat], images=images or None, return_tensors="pt").to(model.device)
                with torch.no_grad():
                    lg = model(**inp).logits[0, -1].float().log_softmax(-1)
                s0 = torch.logsumexp(lg[ids0], 0).item()
                s1 = torch.logsumexp(lg[ids1], 0).item()
                top = tok.decode([int(lg.argmax())])
                fo.write(json.dumps({"id": r["id"], "prompt": pi, "label": r["label"], "score": s1 - s0,
                                     "top": top, "n": r["n"], "margin": r.get("margin"),
                                     "pair": r.get("pair"), "role": r.get("role")}) + "\n")
            fo.flush()


if __name__ == "__main__":
    main()
