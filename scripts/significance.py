"""95% Wilson intervals for exact match and exact McNemar tests between models."""
import json, math, sys
from pathlib import Path


def load(m):
    return {json.loads(l)["utt_id"]: json.loads(l)["em_norm"]
            for l in open(f"results/predictions/{m}.jsonl", encoding="utf-8")}


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar(a, b):
    """Exact two-sided McNemar test on discordant pairs."""
    b01 = sum(1 for u in a if a[u] and not b[u]); b10 = sum(1 for u in a if b[u] and not a[u])
    n = b01 + b10
    if n == 0:
        return b01, b10, 1.0
    k = min(b01, b10)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return b01, b10, min(1.0, p)


PAIRS = [("news_5M_1gram", "news_5M_2gram"), ("news_5M_2gram", "news_5M_3gram"),
         ("news_10K_3gram", "news_100K_3gram"), ("news_100K_3gram", "news_1M_3gram"),
         ("news_1M_3gram", "news_5M_3gram")]
out = {"intervals": {}, "mcnemar": []}
for p in sorted(Path("results/predictions").glob("*.jsonl")):
    r = load(p.stem); k = sum(r.values())
    lo, hi = wilson(k, len(r))
    out["intervals"][p.stem] = dict(em=k / len(r), lo=round(lo, 3), hi=round(hi, 3))
extra = sys.argv[1:]
for a, b in PAIRS + [(x, "news_5M_3gram") for x in extra]:
    if not Path(f"results/predictions/{b}.jsonl").exists() or not Path(f"results/predictions/{a}.jsonl").exists():
        continue
    only_a, only_b, pv = mcnemar(load(a), load(b))
    out["mcnemar"].append(dict(a=a, b=b, only_a_correct=only_a, only_b_correct=only_b, p=round(pv, 4)))
    print(f"{a:>22} vs {b:<22} only-A={only_a:3d} only-B={only_b:3d} p={pv:.4f}")
for m, v in out["intervals"].items():
    print(f"{m:<24} {v['em']:.3f}  95% CI [{v['lo']:.3f}, {v['hi']:.3f}]")
Path("results/significance.json").write_text(json.dumps(out, indent=2))
