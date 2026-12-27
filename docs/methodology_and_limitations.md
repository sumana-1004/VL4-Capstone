# Methodology, Scope, and Limitations (Revised 27 December 2026)

## 1. Revised Study Framing
Following independent technical review and the 29 December 2026 deadline, the
codebase focuses on a **small, controlled empirical study** on **4-bit NF4
LLaVA-1.5-7B** and **POPE** (`random`, `popular`, `adversarial`):

> *We present a controlled empirical study — not a new-method priority claim —
> of whether confidence-gated local-crop re-querying improves POPE
> object-presence decisions in 4-bit LLaVA-1.5-7B beyond yes/no threshold
> calibration, compared against a random-crop control on identical gated items,
> with image-grouped dev/test splits and explicit FPR, recall, and latency
> trade-offs.*

Qwen2-VL-7B-Instruct, integrated VCD decoding, OPERA, AMBER, and COCO-CHAIR are
**out of the current verified scope** and remain explicitly marked incomplete /
future work.

## 2. Method Formulations

### A0 — Ordinary Greedy Baseline
- Prompt (ending with **no trailing space**):
  ```text
  USER: <image>
  {question}
  Answer with yes or no.
  ASSISTANT:
  ```
- Greedy decoding (`do_sample=False`, `max_new_tokens=32`).
- Existing verified Drive baseline on POPE Random (from saved notebook stdout;
  raw JSONL not present in this local clone): `TP=1130, FP=26, FN=370, TN=1474`
  (Accuracy `86.80%`, Precision `97.75%`, Recall `75.33%`, F1 `85.09%`,
  Yes-ratio `38.53%`, Mean latency `0.740 s`).
- Partial POPE Popular run (2,668/3,000) is **unverified locally** and is not
  stitched into new runs.

### A1 — First-Answer-Position YES/NO Logit-Margin Calibration
```text
m(I, Q) = logsumexp(z[YES_IDS]) - logsumexp(z[NO_IDS])
y_hat   = "yes" if m(I, Q) > t* else "no"
```
- `YES_IDS` and `NO_IDS` are resolved **dynamically** from the actual
  `processor.tokenizer` after `"ASSISTANT:"` (`src/methods/margin.py`); no
  token IDs are hardcoded. Multi-token candidates are strictly rejected.
- Both raw `output_logits[0]` and processed `output_scores[0]` are requested and
  compared (`scores_vs_logits_max_diff`) when `use_generate=True`.
- `yes_no_mass = sum(softmax(z)[YES_IDS + NO_IDS])` is always logged alongside
  `m`.
- **Important:** `sigmoid(m)` is a restricted YES/NO probability, **not** a
  calibrated probability of correctness. **A1 is threshold calibration, not
  visual grounding.**

### Image-Grouped Split & Guardrailed Calibration
- Official POPE splits share the **same 500 COCO val2014 images** and all
  **1,500 positive pairs** (5,127 unique `(image_source, question)` pairs).
- Split deterministically by `image_source` using SHA-256
  (`"vl4-42:" + stem + ".jpg"`): 100 dev images / 400 test images
  (`src/data/splits.py`).
- Fit `t*` **on dev images only**: maximize mean balanced accuracy across the
  three splits subject to `mean FPR <= A0_dev_FPR + 0.03` (predeclared cap).
- **Disclosure:** Full POPE-random A0 results were already viewed before the
  image-grouped split was created, so the test partition is not fully blind.

### A5 — Confidence-Gated Local-Crop Verification (Implemented, Unverified)
```text
g      = 1 if |m - t*| < tau else 0
s      = m + g * lambda * (m_crop - m)
y_hat  = "yes" if s > t* else "no"
```
- Reduces **exactly** to A1 when `lambda = 0`.
- Does **not** use `max(m, m_crop)` (avoids one-sided YES bias).
- Attention window selection (`src/methods/crop_verify.py`): one pre-specified
  layer (default `20`), head-averaged attention from object-word positions to the
  `24×24` visual grid, optionally divided by generic-prompt attention to reduce
  attention sinks, selecting the `12×12` window with largest sum.
- Coordinate mapping explicitly tracks `do_center_crop` visible square bounds
  and flags `out_of_visible_square`.
- **Go/no-go required on GPU before test:** confirm dev error concentration
  near `t*` (AUROC of `-|m - t*|`) and visually inspect `>= 10` dev crops.

### A6 — Matched Random-Crop Control (Implemented, Unverified)
- Identical gated items `g`, identical `t*`, `tau`, `lambda`, and identical
  pixel crop dimensions `(crop_w, crop_h)` as A5.
- Only crop location differs, seeded deterministically by `(seed, item_id)`.

## 3. Claims Explicitly Avoided
Based on the independent review (prior concurrent works noted from search
excerpts — verify full papers before citing formally: CHASD, CAI, VIGOR,
CaL-VCD, HALMES, Verifier-guided decoding):
- Do **not** claim priority/novelty for selective uncertainty-triggered gating
  or local crop verification.
- Do **not** claim attention proves an object exists, or that a crop answering
  `"no"` proves absence.
- Do **not** claim `"reduces hallucinations"` if a gain comes purely from
  recovering recall.
- Do **not** claim `"object-token intervention"` on POPE (POPE outputs are
  Yes/No polarity tokens).
- Do **not** claim calibrated uncertainty or generalization beyond 4-bit
  LLaVA-1.5-7B on POPE.

## 4. Current Blockers
1. **No CUDA GPU available:** Colab account currently restricts GPU allocation;
   local workstation has Apple Silicon MPS only without `bitsandbytes`.
   Therefore A1, A5, and A6 have **not** been executed on real LLaVA-1.5-7B yet.
2. **Data & legacy JSONLs not present locally:** POPE images/JSONLs and Drive
   baseline predictions (`llava_random_baseline.jsonl`, partial
   `llava_popular_baseline.jsonl`) reside on Google Drive and are not mounted
   on this machine.
3. **Model revision not pinned yet:** Must record exact Hugging Face
   `model_revision` SHA in `configs/*.json` when GPU runtime is available.
4. **Full assignment departures:** Qwen2-VL-7B-Instruct, integrated VCD, OPERA,
   AMBER, and COCO-CHAIR remain incomplete; guide approval is required for the
   narrowed study scope.
