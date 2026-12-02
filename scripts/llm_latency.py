"""Re-measure neural-LM latency in isolation (warm model, fixed sample of sentences).

Usage: IMAGE=ukr-kenlm-llm ./run.sh python scripts/llm_latency.py Qwen/Qwen2.5-0.5B malteos/gpt2-uk
"""
import json, statistics, sys, time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from llm_score import sentence_logprob  # noqa: E402
from score import load_dataset  # noqa: E402
from textnorm import normalize  # noqa: E402

sents = [normalize(h) for r in load_dataset("data/ua_asr_hypotheses_500.jsonl", 42)[:25] for _, h in r["cands"]]
out = {}
for name in sys.argv[1:]:
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval()
    for threads in (1, 4, 8):
        torch.set_num_threads(threads)
        for s in sents[:10]:
            sentence_logprob(model, tok, s)                      # warm-up
        times = []
        for s in sents:
            t = time.perf_counter(); sentence_logprob(model, tok, s); times.append(time.perf_counter() - t)
        out[f"{name}|{threads}"] = dict(median_ms=round(1000 * statistics.median(times), 1),
                                        mean_ms=round(1000 * statistics.mean(times), 1))
        print(name, threads, out[f"{name}|{threads}"], flush=True)
    del model
Path("results/llm_latency.json").write_text(json.dumps(out, indent=2))
