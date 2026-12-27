# VL4 Final Requirements Checklist (`Team21-25027-VL4.docx`)

Updated: 27 December 2026 | Branch: `fix/preflight`

Status legend:
- **COMPLETE** — implemented and verified with automated CPU tests (or verified artifacts).
- **IMPLEMENTED BUT NOT EXPERIMENTALLY VERIFIED** — code & CPU tests complete; requires CUDA GPU execution on real data/weights.
- **INCOMPLETE** — not implemented or missing verified outputs.

| # | Original Assignment Requirement | Status | Exact Evidence Paths / Notes |
|---|---|---|---|
| 1 | Single `generate(image, question)` interface | **COMPLETE** | `src/models/base.py`, `src/models/llava.py`, `tests/test_model_interface.py`, `tests/test_llava.py` |
| 2 | POPE loader (`random`, `popular`, `adversarial`) & image-grouped split | **COMPLETE** | `src/data/pope_data.py`, `src/data/splits.py`, `tests/test_pope_data.py`, `tests/test_splits_and_calibration.py` |
| 3 | Prediction schema (`item_id`, `model`, `method`, `answer`, `latency_s`) & resumable store | **COMPLETE** | `src/evaluation/predictions.py`, `tests/test_predictions.py`, `tests/test_preflight_fixes.py` |
| 4 | Evaluation metrics (Acc, Bal Acc, Prec, Rec, F1, FPR, FNR, Yes-ratio, latency, CIs, McNemar, flips) | **COMPLETE** | `src/evaluation/metrics.py`, `experiments/evaluate_runs.py`, `tests/test_metrics.py`, `tests/test_pipeline_and_metrics.py` |
| 5 | Reproducibility manifests (commit, env, model/processor revisions, SHA-256) | **COMPLETE** | `src/utils/repro.py`, `experiments/run_pope.py`, `configs/*.json` (LLaVA pinned to `b234b804b114d9e37bb655e11cbbb5f5e971b7a9`) |
| 6 | Fixed model: LLaVA-1.5-7B (greedy baseline) | **IMPLEMENTED BUT NOT EXPERIMENTALLY VERIFIED** | Historical Drive `random` 3,000/3,000 (`Cell 64` stdout, unpinned revision), `popular` 2,668/3,000 partial, `adversarial` 0/3,000; full rerun via `experiments/run_pope.py` pending GPU |
| 7 | A1 first-answer-position YES/NO logit-margin calibration | **IMPLEMENTED BUT NOT EXPERIMENTALLY VERIFIED** | `src/methods/margin.py`, `src/methods/calibration.py`, `experiments/calibrate_margin.py`, `tests/test_margin.py`, `tests/test_preflight_fixes.py` |
| 8 | Proposed training-free method (lightweight object detector, uncertainty-gated) | **IMPLEMENTED BUT NOT EXPERIMENTALLY VERIFIED** | `src/methods/detector_grounding.py`, `experiments/run_detector_gated.py`, `configs/pope_llava_detector_gated.json`, `tests/test_detector_grounding.py` |
| 9 | Ablations (no detector, no uncertainty gate, trigger threshold sweep) | **IMPLEMENTED BUT NOT EXPERIMENTALLY VERIFIED** | `experiments/run_detector_gated.py` exports `ablation_table.{csv,md}` & `detector_error_analysis_{dev,test}.json` |
| 10 | Interactive demo (side-by-side image + pipeline trace) | **IMPLEMENTED BUT NOT EXPERIMENTALLY VERIFIED** | `notebooks/VL4_Interactive_Demo.ipynb` (loads exported test JSONLs + images + boxes) & `experiments/demo_side_by_side.py` |
| 11 | VCD baseline (3 seeds) | **INCOMPLETE** | First-token dual-branch **adaptation** only (`src/methods/vcd.py`, `experiments/run_vcd.py`, `configs/pope_llava_vcd.json`); NOT exact official `DAMO-NLP-SG/VCD` reproduction; no GPU results yet |
| 12 | OPERA baseline | **INCOMPLETE** | Not implemented; see `docs/vcd_opera_feasibility.md` |
| 13 | Fixed model: Qwen2-VL-7B-Instruct | **INCOMPLETE** | Not implemented |
| 14 | AMBER benchmark | **INCOMPLETE** | Not implemented |
| 15 | COCO captions / CHAIR evaluation | **INCOMPLETE** | Not implemented |
| 16 | Latency target (`<30%` overhead without recall loss) | **INCOMPLETE** | Requires Tesla T4 timing measurements from real runs |
| 17 | Attention-crop `A5/A6` pipeline | **INCOMPLETE** | Helper functions only in `src/methods/crop_verify.py` (no runner) |
| 18 | Journal-style 10–14 page paper with verified citations | **INCOMPLETE** | Structural outline only at `docs/DRAFT_FINAL_REPORT_OUTLINE.md`; citations & real results pending |
