# VL4 Capstone — Training-Free Hallucination Reduction for VLMs

**Course:** 22AIE213 (Team 21 — M. Sumana, CH.SC.U4AIE25027)  
**Pinned LLaVA Revision:** `b234b804b114d9e37bb655e11cbbb5f5e971b7a9` (`llava-hf/llava-1.5-7b-hf`, 4-bit NF4)

> **Honest Experimental Status:**
> - **All Python code below is CPU-tested (`pytest`).** GPU experiments on the proposed detector-gated method and A1/VCD have **not** yet been run and no experimental improvements are claimed.
> - **Historical Google Drive baselines:** `random` **3,000/3,000** (Cell 64 stdout: Acc 86.80%, F1 85.09%, Prec 97.75%, Rec 75.33%, FP=26, FN=370, mean lat 0.740 s; unpinned revision), `popular` **2,668/3,000** (partial, 332 missing — never stitch new rows onto it), `adversarial` **0/3,000** (missing).
> - **VCD** (`src/methods/vcd.py`, `experiments/run_vcd.py`): dual-branch first-answer-position VCD adaptation using `model(**inputs)` (NOT an exact run of the official `DAMO-NLP-SG/VCD` codebase).
> - **Not yet implemented / run:** `OPERA`, `Qwen2-VL-7B-Instruct`, `AMBER`, `COCO-CHAIR`, and the attention-crop `A5/A6` inference pipeline (`src/methods/crop_verify.py` contains helpers only).

---

## Proposed Method: Detector-Assisted Uncertainty-Gated Grounding

Implemented in [`src/methods/detector_grounding.py`](src/methods/detector_grounding.py) and executed by [`experiments/run_detector_gated.py`](experiments/run_detector_gated.py).

1. **LLaVA YES/NO margin (`A1`):** `m(I, Q) = logsumexp(z[YES_IDS]) - logsumexp(z[NO_IDS])` at the first answer position (`YES_IDS`/`NO_IDS` resolved dynamically after `ASSISTANT:`).
2. **Uncertainty gate:** `g = 1` iff `|m - t*| < tau` (`t*` frozen on dev images only).
3. **Lightweight pretrained detector (only on gated claims, cached per `image_source`):**
   - **Model:** `torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn` (~19.4M params, ~75 MB, zero extra dependencies)
   - **Weights:** `FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT` (COCO 2017)
   - **Classes:** 80 COCO object categories + explicit conservative synonym map (`COCO_SYNONYMS`)
   - **Licence:** BSD-3-Clause (`torchvision`)
   - **Preprocessing:** `PIL.Image.convert("RGB")` → `weights.transforms()` (float tensor in `[0, 1]`)
   - *(Configurable alternatives: `ssdlite320_mobilenet_v3_large`, `fasterrcnn_resnet50_fpn_v2`.)*
4. **Calibrated symmetric fusion (does NOT treat non-detection as proof of absence):**
   ```text
   s = m + g * lambda_det * (d_max - c_det)   if object is COCO-mapped
   s = m                                       otherwise
   y_hat = "yes" if s > t* else "no"
   ```
   - Reduces **exactly** to `A1` when `lambda_det = 0` or `tau = 0`.
   - `tau = +inf` gives the `det_no_gate` ablation (always run detector).
   - Unmapped object phrases are logged explicitly and fall back to `m`.
   - Detector false-negative rate, recall, and mapping coverage are exported to `detector_error_analysis_{dev,test}.json`.

---

## Environments

- **Local CPU dev / tests:** `pip install -r requirements.txt`
- **Google Colab (Tesla T4 CUDA):** `pip install -r requirements-colab.txt`  
  *(Do **not** install `requirements.txt` on Colab — it pins macOS `torch`/`numpy`/`pandas`.)*

---

## Exact Colab Experiment Commands

### 1. Setup & Tests
```bash
!git clone -b fix/preflight https://github.com/sumana-1004/VL4-Capstone.git vl4
%cd vl4
!pip install -r requirements-colab.txt
!python -m pytest -q
```

### 2. Full A1 Margin Extraction (5,127 Unique POPE Pairs, ~63–70 min on T4)
```bash
!python experiments/run_pope.py \
  --config configs/pope_llava_a1.json \
  --unique-pairs --resume \
  --output /content/drive/MyDrive/vl4/a1_unique.jsonl
```

### 3. Dev-Only A1 Calibration & Frozen Test Evaluation
```bash
# Fit t* strictly on 100 dev images (never opens test)
!python experiments/calibrate_margin.py \
  --unique-pairs-file /content/drive/MyDrive/vl4/a1_unique.jsonl \
  --split-manifest /content/drive/MyDrive/vl4/split.json \
  --max-fpr-increase 0.03 \
  --out-dir /content/drive/MyDrive/vl4/calib

# ONLY after accepting t* — evaluate test once & export per-split A0/A1 JSONLs
!python experiments/calibrate_margin.py \
  --unique-pairs-file /content/drive/MyDrive/vl4/a1_unique.jsonl \
  --split-manifest /content/drive/MyDrive/vl4/split.json \
  --out-dir /content/drive/MyDrive/vl4/calib \
  --evaluate-test
```

### 4. Proposed Method: Detector-Gated Grounding + Ablations (Fast on T4!)
```bash
# Step A: Run cached detector & tune (lambda_det, c_det, tau) strictly on dev
!python experiments/run_detector_gated.py \
  --config configs/pope_llava_detector_gated.json \
  --project-dir /content/drive/MyDrive/VL4-Capstone \
  --unique-pairs-file /content/drive/MyDrive/vl4/a1_unique.jsonl \
  --split-manifest /content/drive/MyDrive/vl4/split.json \
  --frozen-a1-file /content/drive/MyDrive/vl4/calib/frozen_a1_threshold.json \
  --out-dir /content/drive/MyDrive/vl4/det_gated

# Step B: ONLY after reviewing frozen_detector_params.json — evaluate test & export ablations
!python experiments/run_detector_gated.py \
  --config configs/pope_llava_detector_gated.json \
  --project-dir /content/drive/MyDrive/VL4-Capstone \
  --unique-pairs-file /content/drive/MyDrive/vl4/a1_unique.jsonl \
  --split-manifest /content/drive/MyDrive/vl4/split.json \
  --frozen-a1-file /content/drive/MyDrive/vl4/calib/frozen_a1_threshold.json \
  --out-dir /content/drive/MyDrive/vl4/det_gated \
  --evaluate-test
```

### 5. Dual-Branch First-Token VCD Adaptation (3 Seeds, Optional)
```bash
for seed in 42 43 44; do
  python experiments/run_vcd.py \
    --config configs/pope_llava_vcd.json \
    --project-dir /content/drive/MyDrive/VL4-Capstone \
    --split random --seed $seed --resume \
    --output /content/drive/MyDrive/vl4/vcd/random_seed${seed}.jsonl
done
```

### 6. Interactive Demo
- **Notebook:** Open [`notebooks/VL4_Interactive_Demo.ipynb`](notebooks/VL4_Interactive_Demo.ipynb) in Colab/Jupyter to visualize images, detector boxes, `A0`, `A1`, and `detector_gated` predictions side by side.
- **CLI:**
  ```bash
  python experiments/demo_side_by_side.py \
    --a0 /content/drive/MyDrive/vl4/det_gated/exports/a0_random_test.jsonl \
    --a1 /content/drive/MyDrive/vl4/det_gated/exports/a1_random_test.jsonl \
    --only-disagreements --limit 10
  ```

---

## Dataset Provenance, Prediction Schema & Requirements Checklist

- **POPE dataset:** `lmms-lab-encoder/POPE`, revision `4db1276663dfa5eb8ad16a52d24c31a09e470896` (3 splits × 3,000 items, 1,500 yes / 1,500 no per split, 500 shared COCO val2014 images re-saved as JPEG q=95; 5,127 unique `(image_source, question)` pairs). Images derive from MS COCO 2014 (check COCO / Flickr terms of use for redistribution).
- **Prediction JSONL schema:** Every exported record contains `item_id`, `model`, `method`, `answer`, `predicted_label`, `ground_truth`, `latency_s`, plus telemetry (`logit_margin`, `yes_no_mass`, `greedy_answer`, `greedy_predicted_label`, `a1_predicted_label`, `gate_triggered`, `intervened`, `object_phrase`, `coco_label`, `object_mapped`, `detector_score`, `detector_arm_cache_hit`, `effective_detector_latency_s`, `combined_score`).
- **Architecture:** `POPE JSONL -> build_unique_pope_pairs -> run_pope.py (LLaVA A0/A1 margins) -> calibrate_margin.py (100 dev / 400 test image-grouped split, frozen t*) -> run_detector_gated.py (cached COCO-80 detector + dev tuning + frozen test ablations) -> VL4_Interactive_Demo.ipynb`.
- **Full checklist:** See [`docs/FINAL_REQUIREMENTS_CHECKLIST.md`](docs/FINAL_REQUIREMENTS_CHECKLIST.md).
- **Tested status:** Verified on CPU via `pytest` only (no local CUDA GPU); real Tesla T4 runs pending.

---

## Requirement-Compliance Matrix (`Team21-25027-VL4.docx`)

| Requirement | Status | Details |
|---|---|---|
| Single `generate(image, question)` interface | `COMPLETE AND VERIFIED` | `src/models/base.py`, `src/models/llava.py` |
| POPE JSONL loader (3 splits) + image-grouped split | `COMPLETE AND VERIFIED` | `src/data/pope_data.py`, `src/data/splits.py` |
| Prediction schema (`item_id, model, method, answer, latency_s`) & resumable store | `COMPLETE AND VERIFIED` | `src/evaluation/predictions.py` |
| Evaluation metrics, flips, McNemar, image-clustered bootstrap | `COMPLETE AND VERIFIED` | `src/evaluation/metrics.py`, `experiments/evaluate_runs.py` |
| Proposed detector-assisted uncertainty-gated method | `IMPLEMENTED (AWAITING GPU RUN)` | `src/methods/detector_grounding.py`, `experiments/run_detector_gated.py` |
| Grounding & threshold ablations (`no detector`, `no gate`, `tau` sweep) | `IMPLEMENTED (AWAITING GPU RUN)` | Exported automatically to `ablation_table.{csv,md}` |
| A1 margin calibration | `IMPLEMENTED (AWAITING GPU RUN)` | `src/methods/margin.py`, `experiments/calibrate_margin.py` |
| VCD baseline | `PARTIALLY COMPLETE (ADAPTATION)` | First-token dual-branch adaptation in `src/methods/vcd.py` & `experiments/run_vcd.py` |
| Interactive demo | `IMPLEMENTED` | `notebooks/VL4_Interactive_Demo.ipynb` + `experiments/demo_side_by_side.py` |
| Historical LLaVA POPE Random baseline | `PARTIALLY COMPLETE` | Verified from Cell 64 stdout (`3,000/3,000`); unpinned revision |
| Historical LLaVA POPE Popular / Adversarial | `PARTIALLY COMPLETE / MISSING` | Popular `2,668/3,000`; Adversarial `0/3,000` |
| OPERA baseline | `NOT COMPLETE` | Not implemented; see `docs/vcd_opera_feasibility.md` |
| Qwen2-VL-7B-Instruct | `NOT COMPLETE` | Deferred / not implemented |
| AMBER & COCO-CHAIR benchmarks | `NOT COMPLETE` | Not implemented |
| `<30%` latency overhead claim | `UNVERIFIED` | Requires real Tesla T4 measurement |
| Attention-crop `A5/A6` pipeline | `HELPERS ONLY` | `src/methods/crop_verify.py` (no runner) |
