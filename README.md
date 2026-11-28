# VL4 Capstone — Training-Free Visual Hallucination Reduction

## Project Overview

This project investigates training-free methods for reducing
visual hallucinations in Large Vision-Language Models (LVLMs).

The research focuses on improving the reliability of generated
answers by checking whether generated object-related claims
are supported by visual evidence.

## Fixed Models

- LLaVA-1.5-7B
- Qwen2-VL-7B-Instruct

## Baseline Methods

- Visual Contrastive Decoding (VCD), 2023
- OPERA, 2023

## Evaluation Benchmarks

- POPE (Random, Popular, Adversarial)
- AMBER
- COCO captions for CHAIR evaluation

## Proposed Research Direction

Selective grounding: applying a visual grounding signal to
object-related tokens only when the model exhibits uncertainty.

## Evaluation Metrics

- Accuracy
- F1-score
- Yes-ratio
- Hallucination-related metrics
- Inference latency and overhead
- Recall

## Reproducibility

Experiments will document:

- Python and package versions
- Model and dataset versions
- Random seeds
- Exact experiment commands
- Git commit identifiers

## Project Structure

- `configs/` — Experiment configurations
- `src/` — Research implementation
- `experiments/` — Experiment scripts
- `predictions/` — Model predictions
- `results/` — Evaluation results
- `notebooks/` — Exploratory analysis
- `tests/` — Code tests
- `data/` — Dataset storage (excluded from Git)

## Project Status

Week 1 — Development environment and project setup.
