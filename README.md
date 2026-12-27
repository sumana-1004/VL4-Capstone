# VL4 Capstone — Training-Free Hallucination Reduction for VLMs

**Course:** 22AIE213 (Team 21 — M. Sumana, CH.SC.U4AIE25027)  
**Revised Scope (27 December 2026):** Controlled empirical study of greedy baseline (`A0`), first-answer-position YES/NO logit-margin calibration (`A1`), and optional confidence-gated local-crop verification (`A5`) vs matched random-crop control (`A6`) on 4-bit NF4 **LLaVA-1.5-7B** using **POPE** (`random`, `popular`, `adversarial`).

> **Important Honesty Note:** On this workstation, **no CUDA GPU** is available (and the Colab account currently cannot allocate a GPU). All code below is CPU-verified with unit tests. A1/A5/A6 inference on real LLaVA-1.5-7B weights has **not** yet been executed. **VCD** exists only as isolated tensor/math helpers (`src/methods/vcd.py`) — **not** an integrated decoding method. **OPERA**, **Qwen2-VL-7B-Instruct**, **AMBER**, and **COCO-CHAIR** are **not** implemented or run.

---

## Project Structure

- `configs/` — JSON experiment configs (`pope_llava_a0.json`, `pope_llava_a1.json`, `pope_llava_a5_a6.json`)
- `src/data/` — `pope_data.py` (POPE loader exposing `image_source`) and `splits.py` (deterministic SHA-256 image-grouped splits & unique-pair deduplication)
- `src/models/` — `base.py` (backwards-compatible `GenerationResult` with optional telemetry) and `llava.py` (LLaVA-1.5-7B adapter with `generate()` and `generate_with_margin()`)
- `src/methods/` — `margin.py` (A1 dynamic YES/NO resolver & logsumexp margin), `calibration.py` (dev-only FPR-capped calibration & error diagnostics), `crop_verify.py` (A5/A6 formulation, attention-window mapping, random-crop control), `vcd.py` (isolated math helpers **only**)
- `src/evaluation/` — `metrics.py` (strict/parsed accuracy, balanced accuracy, FPR, FNR, p95 latency, flip summary, exact McNemar, image-clustered paired bootstrap, AUROC) and `predictions.py` (`PredictionStore` with telemetry validation + read-only `read_legacy_predictions()`)
- `src/utils/` — `repro.py` (seeding, SHA-256 hashing, git metadata, environment capture, atomic manifest writes)
- `experiments/` — `run_pope.py`, `calibrate_margin.py`, `evaluate_runs.py`, `audit_legacy.py`, `demo_side_by_side.py`
- `docs/` — `methodology_and_limitations.md`, `vcd_opera_feasibility.md`
- `tests/` — CPU unit tests preserving all 51 original tests plus new coverage for A1/splits/calibration/A5/A6/metrics/telemetry

---

## Exact Commands

### 1. Run Full Test Suite (CPU)
```bash
pytest -v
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
  --resume
```

### 5. Build Image-Grouped Split & Calibrate A1 on Dev Only
```bash
python experiments/calibrate_margin.py \
  --unique-pairs-file predictions/runs/a1_margin/llava_unique_pairs_seed42.jsonl \
  --split-manifest results/pope_split_vl4_42.json \
  --max-fpr-increase 0.03 \
  --out-dir results/a1_calibration
```
Add `--evaluate-test` **only after** freezing `t*`.

### 6. Evaluate Saved Prediction JSONLs & Paired Statistics
```bash
python experiments/evaluate_runs.py \
  --baseline predictions/runs/a0.jsonl \
  --candidate predictions/runs/a1.jsonl \
  --bootstrap-resamples 10000 \
  --output-dir results/eval_summary
```

### 7. Side-by-Side Output Demo (CPU, From Saved JSONLs)
```bash
python experiments/demo_side_by_side.py \
  --a0 predictions/runs/a0.jsonl \
  --a1 predictions/runs/a1.jsonl \
  --only-disagreements \
  --limit 10
```

---

## Requirement-Compliance Matrix (`Team21-25027-VL4.docx`)

| Original Assignment Requirement | Status | Evidence / Blocker |
|---|---|---|
| Single `generate(image, question)` interface | `COMPLETE AND VERIFIED` | `src/models/base.py`, `src/models/llava.py`, `tests/test_model_interface.py`, `tests/test_llava.py` |
| POPE JSONL loader (`random`, `popular`, `adversarial`) | `COMPLETE AND VERIFIED` | `src/data/pope_data.py`, `src/data/splits.py`, `tests/test_pope_data.py`, `tests/test_splits_and_calibration.py` |
| Predictions schema (`item_id, model, method, answer, latency_s`) & resumable store | `COMPLETE AND VERIFIED` | `src/evaluation/predictions.py`, `experiments/run_pope.py`, `tests/test_predictions.py` |
| Evaluation metrics (Acc, Prec, Rec, F1, FPR, FNR, Bal Acc, Yes-ratio, latency, CIs) | `COMPLETE AND VERIFIED` | `src/evaluation/metrics.py`, `experiments/evaluate_runs.py`, `tests/test_metrics.py`, `tests/test_pipeline_and_metrics.py` |
| LLaVA-1.5-7B POPE Random baseline (A0) | `PARTIALLY COMPLETE` | Verified from saved Colab notebook Cell 64 stdout (`Acc 86.80%, F1 85.09%, Rec 75.33%, Prec 97.75%, FP=26, FN=370, mean lat 0.740s`); raw JSONL not present in local clone |
| LLaVA-1.5-7B POPE Popular & Adversarial baselines | `BLOCKED` | Popular partial (2,668/3,000) unverified locally; Adversarial 0/3,000; blocked on CUDA GPU access |
| First-answer-position YES/NO margin extraction & calibration (A1) | `IMPLEMENTED BUT NOT EXPERIMENTALLY VERIFIED` | `src/methods/margin.py`, `src/methods/calibration.py`, `experiments/calibrate_margin.py`; CPU tests pass; awaits CUDA GPU run |
| Image-evidence grounding method (A5) & matched random-crop control (A6) | `IMPLEMENTED BUT NOT EXPERIMENTALLY VERIFIED` | `src/methods/crop_verify.py`, CPU tests pass; awaits CUDA GPU eager-attention check and inspection of >= 10 dev crops |
| Side-by-side demo | `PARTIALLY COMPLETE` | `experiments/demo_side_by_side.py` works on CPU with JSONLs; real A1/A5/A6 outputs pending GPU |
| Qwen2-VL-7B-Instruct | `NOT COMPLETE` | Deferred under narrowed deadline scope |
| VCD baseline (integrated decoding, 3 seeds) | `PARTIALLY COMPLETE` | Math helpers only in `src/methods/vcd.py`; **not** integrated into decoding loop |
| OPERA baseline | `NOT COMPLETE` | Not implemented; see `docs/vcd_opera_feasibility.md` |
| AMBER benchmark | `NOT COMPLETE` | Not implemented |
| COCO-CHAIR captioning benchmark | `NOT COMPLETE` | Not implemented |
| Under 30% latency overhead verified | `BLOCKED` | Cannot measure real A5/A6 overhead without CUDA GPU |
| Clean GitHub repo without unrelated files | `COMPLETE AND VERIFIED` | `docs/first_review_methodology.md` (`22MAT230`) excluded from repo |
| Reproducibility metadata (git commit, env, hashes, manifests) | `COMPLETE AND VERIFIED` | `src/utils/repro.py`, integrated into `run_pope.py`, `calibrate_margin.py`, `evaluate_runs.py` |
| Literature review (20+ papers from 2023+) & verified citations | `PARTIALLY COMPLETE` | Prior 5-page report exists externally; 12/25 references flagged unverified in independent review |
| Full 10–14 page journal-template paper | `NOT COMPLETE` | 5-page initial report submitted earlier; final results depend on GPU runs |

---

## References Note
- VCD (Leng et al., CVPR 2024, arXiv:2311.16922 — preprint 2023, published 2024)
- OPERA (Huang et al., CVPR 2024, arXiv:2311.17911 — preprint 2023, published 2024)
- POPE (Li et al., EMNLP 2023, arXiv:2305.10355)
- See `docs/methodology_and_limitations.md` for additional concurrent works to verify directly before citing.
