# Post-hoc sensitivity analysis by KuaiRec small-matrix membership

**The [primary result](adaptive-results.md) is unchanged.** The adaptive model G improved on viewer history B, the calibrated fixed mixture F and the shuffled control S within both groups. The observed gains were larger among small-matrix members, especially against history. Only the member comparison against B exceeded +0.010. This split was chosen after seeing the overall results.

All predictions still concern the **big matrix** from August 16 through September 5, 2020. Membership means the viewer appeared anywhere in the pinned [small matrix](https://huggingface.co/datasets/valeriol29/KuaiRec/resolve/dc658a7928af7eec258ab3ba12ee0280513db238/interactions_small/train/0000.parquet). Only its user ID column entered the analysis. The small matrix supplied no prediction targets or model features.

| Viewer group | Viewers | Pairs | G − B | G − F | G − S |
|---|---:|---:|---:|---:|---:|
| Member | 293 | 21,439 | +0.016616 | +0.007693 | +0.002649 |
| Nonmember | 1,100 | 497,261 | +0.006566 | +0.001559 | +0.001468 |

| Paired 95% intervals | Members | Nonmembers |
|---|---:|---:|
| G − B | [0.014166, 0.019166] | [0.006003, 0.007111] |
| G − F | [0.006244, 0.009218] | [0.001236, 0.001892] |
| G − S | [0.001487, 0.003872] | [0.001178, 0.001754] |

Each estimate averages paired NDCG@5 differences across viewers, with equal weight per viewer. Within each group we drew 10,000 bootstrap samples of viewers with replacement, sharing draws across the three contrasts. We used ascending viewer IDs, PCG64 seed 42021 restarted per group and linear percentile endpoints. The intervals condition on the frozen models and shuffles. They are separate intervals without multiplicity adjustment. They do not test differences between groups.

Members averaged about 73 scorable pairs per viewer versus 452 among nonmembers. Membership may reflect different selection and recorded histories. This analysis cannot attribute differences to membership or establish a new confirmatory result.

## Verification and reuse

The initial run retained aggregate results only. One authorized replay reconstructed the same pooled counts using the [frozen implementation](https://github.com/Tejas-c-0/ReliMarkov/commit/56e21bf68db25c8dd9990753f4721d55baca8226), [pinned inputs](adaptive-reproduce.md) and existing calibration lock. We captured the viewer means passed into the original bootstrap. No model or tuning changed. No group had its own fit.

Before calculating subgroup outcomes, we matched all event and pair counts, 11 overall means, original contrasts and intervals, context summaries and ten shuffle scores exactly. Maximum absolute score difference was zero against the [primary JSON](results/adaptive-final.json), with an absolute tolerance of 1e-12. Weighting the subgroup differences by viewer counts recovers the primary differences.

The [analysis script](../relimarkov/sensitivity.py) consumes the private viewer cache. It checks the original means and intervals before reading membership. The [published output](results/adaptive-sensitivity.json) contains aggregates only.

```bash
python -m relimarkov.sensitivity --scores KuaiRec-viewer-scores.parquet --small small.parquet --out sensitivity.json
```
