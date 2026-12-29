# Results Index

The `recovered-mel` and `recovered-cqt` runs use the revised synthetic
generator with separate performance indices across splits. December 25
results below are historical and use a different generator. Do not combine
them with the new scores. See the [project overview](../README.md).

Every run directory contains `config.yaml` (fully resolved),
`metrics.json`, `history.csv`, `loss-curve.svg` and
`checkpoint-manifest.json`. Checkpoint binaries (`.pt`) and demo MIDI
files live in the local `checkpoints/` directory (gitignored — binaries
cannot be committed through the snapshot push path); each manifest
records the checkpoint's SHA-256, size, epoch, validation metric and
config hash so the artefact behind any number is identifiable and the
run is regenerable from its config.

**Data-source honesty:** runs prefixed `2026-12-25-synthetic` use the
deterministic synthetic polyphonic dataset in `src/data/synthetic.py`
for pipeline validation. They are **not MAESTRO results** and must not
be quoted as such. MAESTRO audio (~120 GB, no official small subset)
was unavailable in the development environment.

| Run | What it proves |
|---|---|
| `2026-12-25-synthetic-overfit-gate` | One-batch overfit: finite logits, decreasing loss, reloadable checkpoint |
| `2026-12-25-synthetic-ssl-pretrain` | Masked-span SSL pretraining runs; encoder checkpoint transfers |
| `2026-12-25-synthetic-baseline-100pct` | Supervised baseline, all synthetic labels |
| `2026-12-25-synthetic-ssl-100pct` | SSL-initialised, all synthetic labels |
| `2026-12-25-synthetic-baseline-25pct` | Low-label control |
| `2026-12-25-synthetic-ssl-25pct` | Low-label SSL arm (the core-claim comparison, at synthetic scale) |

Machine-readable aggregate: `summary.json`. Regenerate any run's
metrics table with:

```bash
python scripts/evaluate.py --run-id <run_id>
```
