"""Effect of length normalization on candidate selection.

Re-uses the per-candidate log-probabilities stored by score.py and compares:
  ppl          10^(-log10P / (words + 1))   (default; </s> counted, as in KenLM)
  ppl_no_eos   10^(-log10P / words)          (literal formula of the assignment)
  total_logp   argmax log10P                 (no length normalization)
"""
import csv, json, sys
from pathlib import Path

VARIANTS = {
    "ppl": lambda c: c["ppl"],
    "ppl_no_eos": lambda c: -c["logprob"] / max(1, len(c["norm"].split())),
    "total_logp": lambda c: -c["logprob"],
}


def main(pred_dir="results/predictions", out="results/scoring_variants.csv"):
    rows_out = []
    for p in sorted(Path(pred_dir).glob("news_*.jsonl")):
        recs = [json.loads(l) for l in open(p, encoding="utf-8")]
        row = {"model": p.stem}
        for name, key in VARIANTS.items():
            row[name] = sum(min(r["candidates"], key=key)["correct"] for r in recs) / len(recs)
        # length bias: how often the selected candidate is shorter than the reference
        for name, key in VARIANTS.items():
            row[f"{name}_shorter"] = sum(
                len(min(r["candidates"], key=key)["norm"].split()) < len(r["ref_norm"].split())
                for r in recs)
        rows_out.append(row)
        print(row)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0])); w.writeheader(); w.writerows(rows_out)


if __name__ == "__main__":
    main(*sys.argv[1:])
