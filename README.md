# VL4 Capstone — Training-Free Hallucination Reduction for VLMs

**Course:** 22AIE213 (Team 21 — M. Sumana, CH.SC.U4AIE25027)  
**Revised Scope (27 December 2026):** Controlled empirical study of greedy baseline (`A0`) and first-answer-position YES/NO logit-margin calibration (`A1`) on 4-bit NF4 **LLaVA-1.5-7B** using **POPE** (`random`, `popular`, `adversarial`).

> **Important Honesty Note:**
> - **A1** is **implemented threshold calibration / recall recovery** (NOT visual grounding and NOT a validated hallucination-reduction result; real LLaVA-1.5-7B runs have **not** yet been executed).
> - **A5 / A6** (`src/methods/crop_verify.py`) are **helper functions only; no inference pipeline exists**.
> - **VCD** (`src/methods/vcd.py`) contains isolated tensor/math helpers only — **not** an integrated decoding method.
> - **OPERA**, **Qwen2-VL-7B-Instruct**, **AMBER**, and **COCO-CHAIR** are **not** implemented or run.
> - Existing baseline status on Google Drive: `random` **3,000/3,000** (historical, unpinned revision), `popular` **2,668/3,000** (partial, 332 missing — do not stitch new rows onto it), `adversarial` **0/3,000** (missing).

---

## Environments & Dependencies

- **Local CPU dev / tests (macOS/Linux):** `pip install -r requirements.txt`
- **Google Colab / CUDA GPU:** `pip install -r requirements-colab.txt`  
  *(Do **not** run `pip install -r requirements.txt` on Colab — it pins macOS `torch`/`numpy`/`pandas` versions.)*

---

## Project Structure

- `configs/` — JSON experiment configs (`pope_llava_a0.json`, `pope_llava_a1.json`, `pope_llava_a5_a6.json` — note `run_pope.py` accepts **only** `baseline` and `a1_margin`)
- `src/data/` — `pope_data.py` (POPE loader exposing `image_source`) and `splits.py` (deterministic SHA-256 image-grouped splits & unique-pair deduplication)
- `src/models/` — `base.py` (backwards-compatible `GenerationResult` with optional telemetry) and `llava.py` (LLaVA-1.5-7B adapter with `generate()`, `generate_with_margin()`, and JSON-safe `get_image_processor_info()`)
- `src/methods/` — `margin.py` (A1 dynamic YES/NO resolver & logsumexp margin), `calibration.py` (dev-only FPR-capped calibration & export), `crop_verify.py` (**helper functions only; no inference pipeline**), `vcd.py` (**isolated math helpers only**)
- `src/evaluation/` — `metrics.py` (strict/parsed accuracy, balanced accuracy, FPR, FNR, p95 latency, flip summary, exact McNemar, image-clustered paired bootstrap, AUROC) and `predictions.py` (`PredictionStore` + read-only `read_legacy_predictions()`)
- `src/utils/` — `repro.py` (seeding, SHA-256 hashing, git metadata, environment capture, atomic manifest writes)
- `experiments/` — `run_pope.py` (A0/A1 only), `calibrate_margin.py` (strict completeness + frozen test evaluation + A0/A1 exports), `evaluate_runs.py` (supports `--split-manifest` & `--partition`), `audit_legacy.py`, `demo_side_by_side.py`
- `docs/` — `methodology_and_limitations.md`, `vcd_opera_feasibility.md`
- `tests/` — CPU unit and regression tests

---

## Exact Commands

### 1. Run Full Test Suite (CPU)
```bash
pytest -q
```

### 2. Audit Legacy Baseline JSONL (Read-Only)
```bash
python experiments/audit_legacy.py /path/to/llava_random_baseline.jsonl \
  --expected-count 3000 \
  --output-json results/legacy_random_audit.json
```

### 3. Dry-Run the Resumable POPE Runner
```bash
python experiments/run_pope.py \
  --config configs/pope_llava_a1.json \
  --unique-pairs \
  --dry-run
```

### 4. Run A1 Margin Extraction (Requires CUDA GPU + POPE Data)
```bash
python experiments/run_pope.py \
  --config configs/pope_llava_a1.json \
  --unique-pairs \
  --resume \
  --output /content/drive/MyDrive/vl4/a1_unique.jsonl
```

### 5. Build Image-Grouped Split & Calibrate A1 on Dev Only
*(Requires complete 500-image / 3,000-per-split data by default. Never opens test.)*
```bash
python experiments/calibrate_margin.py \
  --unique-pairs-file /content/drive/MyDrive/vl4/a1_unique.jsonl \
  --split-manifest /content/drive/MyDrive/vl4/split.json \
  --max-fpr-increase 0.03 \
  --out-dir /content/drive/MyDrive/vl4/calib
```

### 6. Evaluate Frozen A1 on Test & Export Per-Split A0/A1 JSONLs
*(Loads `frozen_a1_threshold.json`, verifies hashes/FPR cap, never refits, and writes `exports/a0_{split}_test.jsonl` & `exports/a1_{split}_test.jsonl`.)*
```bash
python experiments/calibrate_margin.py \
  --unique-pairs-file /content/drive/MyDrive/vl4/a1_unique.jsonl \
  --split-manifest /content/drive/MyDrive/vl4/split.json \
  --out-dir /content/drive/MyDrive/vl4/calib \
  --evaluate-test
```

### 7. Evaluate Exported Prediction JSONLs (Split-Filtered to Test)
```bash
python experiments/evaluate_runs.py \
  --baseline /content/drive/MyDrive/vl4/calib/exports/a0_random_test.jsonl \
  --candidate /content/drive/MyDrive/vl4/calib/exports/a1_random_test.jsonl \
  --split-manifest /content/drive/MyDrive/vl4/split.json \
  --partition test \
  --bootstrap-resamples 10000 \
  --output-dir /content/drive/MyDrive/vl4/eval_random
```

### 8. Side-by-Side Output Demo (CPU, From Exported Test JSONLs)
```bash
python experiments/demo_side_by_side.py \
  --a0 /content/drive/MyDrive/vl4/calib/exports/a0_random_test.jsonl \
  --a1 /content/drive/MyDrive/vl4/calib/exports/a1_random_test.jsonl \
  --only-disagreements \
  --limit 10
```

---

## Requirement-Compliance Matrix (`Team21-25027-VL4.docx`)

| Original Assignment Requirement | Status | Evidence / Blocker |
|---|---|---|
| Single `generate(image, question)` interface | `COMPLETE AND VERIFIED` | `src/models/base.py`, `src/models/llava.py`, `tests/test_model_interface.py`, `tests/test_llava.py` (note: A1 uses `generate_with_margin`) |
| POPE JSONL loader (`random`, `popular`, `adversarial`) | `COMPLETE AND VERIFIED` | `src/data/pope_data.py`, `src/data/splits.py`, `tests/test_pope_data.py`, `tests/test_splits_and_calibration.py` |
| Predictions schema & resumable store | `COMPLETE AND VERIFIED` | `src/evaluation/predictions.py`, `experiments/run_pope.py`, `tests/test_predictions.py` |
| Evaluation metrics (Acc, Prec, Rec, F1, FPR, FNR, Bal Acc, Yes-ratio, latency, CIs) | `COMPLETE AND VERIFIED` | `src/evaluation/metrics.py`, `experiments/evaluate_runs.py` (includes parser edge-case fix & split-manifest filtering) |
| LLaVA-1.5-7B POPE Random baseline (A0) | `PARTIALLY COMPLETE` | Historical Colab Cell 64 stdout (`3,000/3,000`: Acc 86.80%, F1 85.09%, Rec 75.33%, Prec 97.75%, FP=26, FN=370, mean lat 0.740 s); raw JSONL & pinned revision not verified locally |
| LLaVA-1.5-7B POPE Popular baseline (A0) | `PARTIALLY COMPLETE` | Partial Drive run (`2,668/3,000`, 332 missing); do not stitch new rows onto it |
| LLaVA-1.5-7B POPE Adversarial baseline (A0) | `NOT COMPLETE` | No prediction file (`0/3,000`); blocked on CUDA GPU |
| First-answer-position YES/NO margin calibration (A1) | `IMPLEMENTED BUT NOT EXPERIMENTALLY VERIFIED` | Threshold calibration / recall recovery only (not visual grounding); CPU-tested; awaits CUDA GPU run |
| Image-evidence grounding (A5) & random-crop control (A6) | `NOT COMPLETE` | **Helper functions only; no completed inference pipeline** (`src/methods/crop_verify.py`) |
| Side-by-side demo | `PARTIALLY COMPLETE` | `experiments/demo_side_by_side.py` works on CPU from exported JSONLs; real A1 outputs pending GPU |
| Qwen2-VL-7B-Instruct | `NOT COMPLETE` | Deferred under narrowed scope |
| VCD baseline (integrated decoding, 3 seeds) | `PARTIALLY COMPLETE` | Isolated math helpers only in `src/methods/vcd.py`; **not** integrated into decoding |
| OPERA baseline | `NOT COMPLETE` | Not implemented; see `docs/vcd_opera_feasibility.md` |
| AMBER benchmark | `NOT COMPLETE` | Not implemented |
| COCO-CHAIR captioning benchmark | `NOT COMPLETE` | Not implemented |
| Under 30% latency overhead verified | `BLOCKED` | Requires real CUDA GPU timing of A0 vs A1 with identical timing boundaries |
| Reproducibility metadata (git commit, env, hashes, manifests) | `COMPLETE AND VERIFIED` | `src/utils/repro.py`, integrated into `run_pope.py`, `calibrate_margin.py`, `evaluate_runs.py` |
| Literature review (20+ papers from 2023+) & verified citations | `PARTIALLY COMPLETE` | Prior 5-page report exists externally; 12/25 references flagged unverified in independent review |
| Full 10–14 page journal-template paper | `NOT COMPLETE` | 5-page initial report submitted earlier; final draft awaits experimental results |
