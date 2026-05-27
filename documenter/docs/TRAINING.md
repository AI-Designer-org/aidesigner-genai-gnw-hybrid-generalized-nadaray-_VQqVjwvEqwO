# Training & Reproduction

## Environment

- Python: 3.10+
- PyTorch: 2.0+ (for MLP value head)
- LightGBM: 4.0+
- scikit-learn: 1.3+
- NumPy: 1.24+
- SciPy: 1.10+
- CUDA: optional (for GPU-accelerated MLP training)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -c "import lightgbm; print(lightgbm.__version__)"
```

**requirements.txt** (from research stage):

```
numpy>=1.24.0
scipy>=1.10.0
scikit-learn>=1.3.0
lightgbm>=4.0.0
pandas>=1.5.0
torch>=2.0.0
pytest>=7.0.0
```

## Default hyperparameters

| Field | Default | Rationale |
|---|---|---|
| `gbdt_n_estimators` | 200 | Sufficient tree count for smooth kernel; T=200 gives 201 discrete kernel values |
| `gbdt_num_leaves` | 31 | Standard LightGBM default; balances partition granularity vs. overfitting |
| `gbdt_learning_rate` | 0.1 | Conservative shrinkage; standard for GBDT |
| `gbdt_min_child_samples` | 20 | Prevents singleton leaves; ensures each leaf has enough samples for value learning |
| `gbdt_subsample` | 0.8 | Row subsampling for regularization; reduces overfitting |
| `gbdt_colsample_bytree` | 0.8 | Feature subsampling per tree; encourages diversity across the ensemble |
| `gbdt_reg_lambda` | 1.0 | L2 on leaf scores for stable tree geometry |
| `value_head` | "krr" | KRR is parsimonious; run diagnostics first (see `architecture_diagnostics()`) |
| `krr_alpha` | 1.0 | Moderate ridge regularization; tune via sweep if compute budget allows |
| `mlp_hidden_dims` | [64, 32] | Compact two-layer network; sufficient capacity for leaf-feature patterns |
| `mlp_learning_rate` | 0.001 | Standard AdamW learning rate |
| `mlp_epochs` | 200 | Sufficient with early stopping for convergence |
| `mlp_batch_size` | 64 | Balances gradient stability and memory on CPU |
| `mlp_weight_decay` | 0.0001 | Light L2 regularization |
| `mlp_dropout` | 0.1 | Moderate dropout prevents overfitting to rare leaf patterns |
| `mlp_patience` | 20 | Early stopping patience; ~10% of max epochs |
| `mlp_grad_clip_norm` | 1.0 | Prevents gradient explosion from rare leaf activations |
| `temperature` | 0.0 | Zero-temperature = hard tree routing; no softmax applied |

## Recommended training recipe

| Setting | Value | Notes |
|---|---|---|
| Optimizer | AdamW | β1=0.9, β2=0.999 (default PyTorch) |
| Peak LR | 1e-3 | Linear warmup not implemented; CosineAnnealingLR from start |
| Batch size (MLP) | 64–256 | Larger batches for datasets N > 10000 |
| Weight decay (MLP) | 1e-4 | Excluded from bias/norm (default AdamW behavior) |
| Gradient clipping | 1.0 | Global norm; critical for sparse one-hot features |
| Precision | float32 | bf16 not needed; MLP value head is small |
| LR scheduler | Cosine annealing | T_max = mlp_epochs |
| Early stopping | Patience = 20 | Based on validation loss |
| Validation split | 10% of training | Used for MLP early stopping only |

### Domain-specific recipe additions (Tabular ML)

- **Run `architecture_diagnostics()` first** — This 5-second probe tells you whether KRR or MLP value head is appropriate for your data, based on within-leaf variance (r2_leaf_mean).
- **KRR path**: For N < 5000 and r2_leaf_mean > 0.85, use KRR. Sweep `krr_alpha` over {0.01, 0.1, 1.0, 10.0}.
- **MLP path**: For N > 5000 or r2_leaf_mean < 0.60, use MLP. The MLP avoids the O(N³) KRR solve and scales to larger datasets.
- **No temporal split needed** — Tabular setting; standard train/val/test random split is appropriate.

## Expected behavior

> TODO: unverified — No reference training run has been executed on a real-world dataset. Numbers below are from synthetic benchmarks (N=2000) and may not transfer.

On synthetic benchmarks with N=2000:
- KRR pipeline fit time: ~2–5s (includes GBDT training + kernel build + solve)
- MLP pipeline fit time: ~10–30s (includes GBDT training + MLP mini-batch training)
- Inference throughput: 10,000+ samples/s for KRR path; 5,000+ samples/s for MLP path
- RMSE on smooth regression: ~0.24 (GNW-MLP) vs ~0.26 (raw GBDT)
- RMSE on step regression: ~0.16 (both GNW and GBDT are competitive)

## Testing

```bash
# Full pytest suite (35+ tests)
pytest validator/test_model.py -v

# Smoke test (10 tests, fast)
python coder/smoke_test.py

# Benchmarks
python validator/test_benchmarks.py

# Ablations
python validator/ablation_runner.py

# Profiling
python validator/profile_model.py
```

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| KRR solve fails with LinAlgError | Singular kernel matrix (duplicate rows) | Increase `krr_alpha` — the αI term ensures positive definiteness |
| KRR NaNs in prediction | Ill-conditioned kernel (κ > 1e12) | Use `krr_alpha >= 1.0` or switch to MLP value head |
| MLP loss NaN in first epochs | Sparse one-hot features cause large activations | Verify learning rate ≤ 1e-3; verify gradient clipping is on |
| MLP overfits (train RMSE ≪ test RMSE) | Too many leaves relative to N | Reduce `gbdt_num_leaves` or increase `mlp_dropout` |
| Prediction variance too low | Over-regularized KRR (alpha too high) | Decrease `krr_alpha` towards 0.01 |
| All predictions identical | Tree kernel is degenerate (too few trees, too shallow) | Increase `gbdt_n_estimators` to ≥ 50 |
| MemoryError | N × N kernel matrix too large for RAM | Switch to `value_head="mlp"` (no kernel matrix needed) or reduce `gbdt_n_estimators` |
| Attention weights are uniform | All samples share at least some leaf with every other sample (tree kernel too diffuse) | Increase `gbdt_num_leaves` to deepen trees; reduce `gbdt_subsample` |
| Attention weights all zero for some test sample | Test sample routes to leaves unseen in training | This is a valid OOD signal; the prediction falls back to training mean (after normalization) |
