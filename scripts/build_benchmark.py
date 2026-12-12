"""Build the OutbreakReplay v1.0 benchmark: 24 scenario families x 5 reporting variants = 120 episodes.

  .venv/bin/python scripts/build_benchmark.py                                      # data/v1.0 (seed 329), < 1 s
  .venv/bin/python scripts/build_benchmark.py --out data/v1.0-fresh --seed 2026     # the fresh set
  .venv/bin/python scripts/build_benchmark.py --out data/v1.0-heldout --seed 1209   # the held-out set

Each family is one hidden world (half with an outbreak, half with a decoy storyline) replayed under the five reporting
variants (quiet, loud, loud_uncited, sparse, noisy). Splits are by family, so all variants of a world share a split: 4
positive and 4 negative families go to dev, 2 and 2 to val, and the rest to test (40 / 20 / 60 episodes with 24
families). Writes <out>/index.json (one row per episode: id, family, type, label, variant, split, document count) and
<out>/episodes/<episode_id>.json (public documents plus hidden truth), then prints episode counts by split and label.
Generation is seeded, so the same --seed rebuilds the same files.
"""
import argparse, collections, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from outbreakreplay.episode import build_benchmark

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="data/v1.0")
# Number of scenario families (worlds); the plan alternates positive and negative families.
ap.add_argument("--families", type=int, default=24)
# Master seed: it draws every family's world seed, and each episode's reporting seed derives from its world seed.
ap.add_argument("--seed", type=int, default=329)
a = ap.parse_args()
t = time.time()
eps = build_benchmark(a.out, a.families, a.seed)
# Episodes per (split, label), a quick check that every split is label-balanced.
c = collections.Counter((e.split, e.world.label) for e in eps)
print(f"built {len(eps)} episodes in {time.time()-t:.1f}s ->", a.out)
for k in sorted(c): print("  ", k, c[k])
print("  mean docs/episode:", sum(len(e.docs) for e in eps) / len(eps))
