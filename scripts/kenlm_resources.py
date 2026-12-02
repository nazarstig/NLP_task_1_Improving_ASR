"""Memory / speed of the KenLM models under the same conditions as llm_score.py.

For each model: load time, resident-memory increase after loading, and scoring
time per sentence over all 4,000 normalized candidates (score() only).
Run in the LLM image (it has psutil):
  IMAGE=ukr-kenlm-llm ./run.sh python scripts/kenlm_resources.py
"""
import json, sys, time
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).parent))
from score import load_dataset, load_model  # noqa: E402
from textnorm import normalize  # noqa: E402

MODELS = ["models/news_5M_1gram.unigram.arpa", "models/news_5M_2gram.binary",
          "models/news_5M_3gram.binary", "models/news_1M_2gram.binary"]

recs = load_dataset("data/ua_asr_hypotheses_500.jsonl", 42)
sents = [normalize(h) for r in recs for _, h in r["cands"]]
out = []
for path in MODELS:
    proc = psutil.Process(); rss0 = proc.memory_info().rss
    t = time.perf_counter(); model = load_model(path); load_s = time.perf_counter() - t
    rss = proc.memory_info().rss - rss0
    t = time.perf_counter()
    for _ in range(5):
        for s in sents:
            model.score(s, bos=True, eos=True)
    per = (time.perf_counter() - t) / (5 * len(sents))
    row = dict(model=Path(path).name, file_mb=round(Path(path).stat().st_size / 1e6),
               rss_increase_mb=round(rss / 1e6), load_s=round(load_s, 2),
               us_per_sentence=round(per * 1e6, 1))
    out.append(row); print(row, flush=True)
    del model
Path("results/kenlm_resources.json").write_text(json.dumps(out, indent=2))
