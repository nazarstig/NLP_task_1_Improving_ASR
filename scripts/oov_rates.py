"""OOV rate of the test references for each corpus size (for the data-size analysis)."""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from textnorm import normalize  # noqa: E402


def vocab(arpa):
    words, on = set(), False
    for line in open(arpa, encoding="utf-8"):
        if line.startswith("\\1-grams:"):
            on = True; continue
        if on:
            if not line.strip() or line.startswith("\\"):
                break
            words.add(line.split("\t")[1].rstrip("\n"))
    return words


refs = [normalize(json.loads(l)["reference"]).split()
        for l in open("data/ua_asr_hypotheses_500.jsonl", encoding="utf-8")]
toks = [w for r in refs for w in r]
rows = []
for size in ("10K", "100K", "1M", "5M"):
    v = vocab(f"models/news_{size}_1gram.unigram.arpa")
    oov_tok = sum(w not in v for w in toks) / len(toks)
    oov_sent = sum(any(w not in v for w in r) for r in refs) / len(refs)
    rows.append(dict(size=size, vocab=len(v) - 3, ref_token_oov=round(oov_tok, 4),
                     refs_with_oov=round(oov_sent, 3)))
    print(rows[-1])
Path("results/oov_rates.json").write_text(json.dumps(rows, indent=2))
