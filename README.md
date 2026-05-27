> **Project layout** — this bundle contains five stage directories from the
> AI-Designer pipeline:
> `research/` (literature survey), `architect/` (blueprint + `ModelConfig`),
> `coder/` (PyTorch implementation), `validator/` (tests + benchmarks), and
> `documenter/` (this README plus `docs/` and `CHANGELOG.md`).
> An optional `paper/` directory holds the NeurIPS-format writeup when the
> paper-generation step was triggered.
>
> The original research request that produced this bundle is preserved
> verbatim in [`prompt.md`](prompt.md) — if any URLs in the prompt were
> fetched server-side for additional context, their cleaned contents are
> appended there too.

---

# GNW-Hybrid: Generalized Nadaraya-Watson Attention via Tree-Routed QKV

A hybrid tabular ML architecture that decouples learned geometry (**Q/K**) from value aggregation (**V**) by using GBDT leaf-routing as a zero-temperature attention mechanism.

Standard Transformer attention is a learned, differentiable form of the Nadaraya-Watson kernel estimator: `Attention(Q,K,V) = softmax(Q·K^T/√d)·V`. This project replaces the softmax kernel with a **hard tree-routing kernel**: the GBDT ensemble's one-hot leaf assignments become Q and K, the tree-kernel co-occurrence count replaces the dot-product similarity, and a separately learned KRR or MLP value head supplies V. The nonlinearity is entirely front-loaded in the tree's routing rather than back-loaded in a softmax.

> TODO: unverified — The primary hypothesis (GNW-attention outperforms raw GBDT + plain KRR on N > 5000 tabular data) has not been tested on real-world benchmarks. Current results are on synthetic data only. See [BENCHMARKS.md](documenter/docs/BENCHMARKS.md#research-quality-evaluation) for gaps.

## Highlights

- **Decoupled geometry and values** — GBDT trained for Q/K (frozen), KRR or MLP refit on leaf features for V, replacing default leaf scores. See [ARCHITECTURE.md §3](documenter/docs/ARCHITECTURE.md#3-the-core-components).
- **Zero-temperature attention** — Hard one-hot tree routing replaces softmax; nonlinearity is front-loaded in the tree splits, not back-loaded. See [ARCHITECTURE.md §3.3](documenter/docs/ARCHITECTURE.md#33-reference-implementation-walk-through).
- **Q·K·V ≡ KRR (verified)** — The attention formulation `ŷ = K_test @ β` is numerically identical to kernel ridge regression (< 1e-10). See [ARCHITECTURE.md §5](documenter/docs/ARCHITECTURE.md#5-design-decisions).
- **Efficient inference** — Per-tree leaf accumulators give O(T·(N+M)) inference instead of O(M·N), exact not approximate. See [ARCHITECTURE.md §4](documenter/docs/ARCHITECTURE.md#4-tensor-shape-evolution).
- **KRR vs. MLP diagnostic** — Pre-flight check (`architecture_diagnostics()`) recommends which value head to use based on within-leaf variance. See [ARCHITECTURE.md §8](documenter/docs/ARCHITECTURE.md#8-diagnostic-pre-flight-checks).

## Quick start

```bash
pip install -r requirements.txt
python smoke_test.py        # 10 tests covering all three phases
pytest validator/test_model.py -v   # 35+ unit tests
```

## Repository layout

```
gnw_hybrid/
├── __init__.py            # Public API exports
├── config.py              # GNWModelConfig dataclass
├── geometry.py            # TreeKernelGeometry — Q/K extraction
├── value_heads.py         # KRR, MLP, Linear, Identity value heads
├── model.py               # GNWHybridRegressor — full pipeline
├── diagnostics.py         # Pre-flight region-bias analysis
├── baselines.py           # Baseline models (raw GBDT, KRR, MLP)
├── utils.py               # Metrics, data generators, result tracking
smoke_test.py              # All-phases smoke test suite
```

## Documentation

- [docs/ARCHITECTURE.md](documenter/docs/ARCHITECTURE.md) — Design rationale, equations, inductive biases, known limitations
- [docs/TRAINING.md](documenter/docs/TRAINING.md) — Environment setup, hyperparameters, training recipe
- [docs/BENCHMARKS.md](documenter/docs/BENCHMARKS.md) — Domain benchmarks, ablations, profiling, research evaluation
- [docs/API.md](documenter/docs/API.md) — Module-level API reference with shape contracts

## Citation

```bibtex
@misc{gnw-hybrid,
  title  = {GNW-Hybrid: Generalized Nadaraya-Watson Attention via Tree-Routed QKV},
  author = {TODO},
  year   = {2026},
  note   = {Generated via ml-designer pipeline}
}
```
