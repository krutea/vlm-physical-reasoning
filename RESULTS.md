# Results summary (all numbers measured; see caveats)

Task A = block-stack stability (simulator label). Compositional split: train on 2-4 blocks, OOD test on 5-7 blocks.
Task B = gear-train rotation direction. Train 3-5 gears, OOD test 6-8 gears.
All accuracies are on simulator-labelled, class-balanced test sets. "±" is std across training seeds.

## 1. Trained models, blocks (accuracy)
| Model | Seeds | In-dist | OOD (5-7) | Counterfactual | Pair-correct | OOD ECE |
|---|---|---|---|---|---|---|
| Image CNN | 3 | 0.938 ± 0.004 | 0.846 ± 0.008 | 0.710 | 0.424 | 0.105 |
| Image CNN + dropout (MC) | 3 | 0.940 | 0.847 | 0.707 | 0.422 | 0.096 |
| Image ViT-Tiny | 5 | 0.829 ± 0.003 | 0.705 ± 0.011 | 0.569 | 0.190 | 0.255 |
| State MLP (exact state) | 5 | 0.992 ± 0.002 | 0.594 ± 0.035 | 0.711 | 0.426 | 0.388 |
| State GRU, label | 5 | 0.991 ± 0.001 | 0.883 ± 0.006 | 0.798 | 0.597 | 0.105 |
| State GRU, displacement (P3) | 5 | 0.992 ± 0.001 | 0.906 ± 0.012 | 0.814 | 0.630 | 0.081 |
GRU OOD accuracy by n: 0.933 (n=5), 0.892 (6), 0.824 (7). MLP: 0.658, 0.595, 0.530.
Selective prediction (OOD): GRU 0.883 -> ~0.95 when abstaining on the 40% least-confident; MLP 0.594 -> 0.644.
Temperature scaling reduces ID calibration error strongly (e.g. ViT 0.14 -> 0.05); OOD calibration stays poor.

## 2. Trained models, gears
| Model | Seeds | In-dist | OOD (6-8) |
|---|---|---|---|
| Image CNN | 3 | 0.963 ± 0.002 | 0.798 ± 0.010 |
| Image CNN + dropout | 3 | 0.965 | 0.796 |
| Image ViT-Tiny | 5 | 0.563 ± 0.019 | 0.512 ± 0.005 |

## 3. Zero-shot VLMs (Qwen2-VL 2B and 7B)
Greedy decoding: the 7B model answered UNSTABLE for 1,965 of 1,965 block prompts (all conditions); the 2B model answered UNSTABLE for 100% of image-only and
text-only block prompts and for ~90-93% in the image+text condition. Accuracy was therefore ~0.45-0.51 and identical for image / text (Delta_P = 0 exactly; uninformative).
Gear generation answers were truncated at 8 tokens (my bug) and are not reported.
Logit scoring (score = log P("UNSTABLE") - log P("STABLE"), averaged over 3 prompt paraphrases; 100 scenes per cell, 60 for gears):
| Model | Task/split | Cond | AUC [95% CI] |
|---|---|---|---|
| 2B | block ID | img / txt | 0.601 [0.49,0.71] / 0.579 [0.47,0.69] |
| 2B | block OOD | img / txt | 0.656 [0.54,0.76] / 0.636 [0.52,0.73] |
| 7B | block ID | img / txt | 0.569 [0.45,0.68] / 0.617 [0.50,0.73] |
| 7B | block OOD | img / txt | 0.643 [0.53,0.75] / 0.545 [0.43,0.66] |
| 2B | gear ID | img / txt | 0.414 [0.26,0.56] / 0.398 [0.25,0.55] |
| 2B | gear OOD | img / txt | 0.456 [0.31,0.61] / 0.552 [0.40,0.70] |
Perception gap, AUC(txt) - AUC(img), paired bootstrap: all intervals include 0 (e.g. 7B block ID +0.047 [-0.10,+0.19]; 7B block OOD -0.099 [-0.25,+0.05]).
Counterfactual pairs, P(score(unstable) > score(stable)): 2B 0.500 [0.41,0.60] (100 pairs); 7B 0.526 [0.40,0.65] (57 pairs). Chance = 0.5.
LoRA (2B, 600 images, 150 steps, 1 epoch): 0.540 ID, 0.540 OOD, 0.515 counterfactual, pair-correct 0.04 (near-constant output). Too small to conclude; it did not learn the task at this scale.

## Interpretation (what is and is not supported)
- Zero-shot Qwen2-VL (2B, 7B) shows weak-to-no graded sensitivity to stability (AUC 0.55-0.66, CIs mostly span 0.5) and none to a minimal counterfactual shift.
  Giving the exact state as text does not help: the limitation is not only perception. Both models are strongly biased toward "UNSTABLE".
- Small models trained from scratch learn the in-distribution task but fail to extrapolate unless the architecture shares weights over levels (GRU 0.88-0.91 vs MLP 0.59 on exact state).
- The image CNN (0.846 OOD) nearly matches the state GRU (0.883) and beats the state MLP, so in trained models architecture mattered more than input modality.
- Simulator tool use (P1): with exact state it is 100% by construction; accuracy falls with extraction noise (preliminary, small test sets: 0.97 at 5 mm, 0.91 at 10 mm, 0.76 at 30 mm; counterfactual set 0.87 at 5 mm, 0.69 at 10 mm).

## Caveats
Single VLM family (Qwen2-VL), 2B and 7B only, bf16, 3 prompt paraphrases; 60-100 scenes per VLM cell, so CIs are wide and modest signal (AUC up to ~0.75) is not excluded.
7B scoring did not finish gears, the 'both' condition, or the full counterfactual set (job time limit); 7B generation covered only blocks.
CNN rows have 3 seeds (jobs hit the time limit). The state-model confidence used for abstention is a heuristic for the displacement model. LoRA run is a pilot.
Sim/analytic disagreement discard rate was not separately reported in the large build. Everything is one simulator (PyBullet, 3 s rollout, 0.05 m threshold).
