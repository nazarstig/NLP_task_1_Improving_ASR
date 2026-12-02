"""Bonus: rescore the same N-best lists with a neural causal LM (CPU).

Same protocol as score.py: identical shuffling, identical normalized input,
selection by lowest per-word perplexity:
    log P = sum_t log p(token_t | <|endoftext|>, tokens_<t)  incl. a final EOS
    PPL   = exp(-log P / (words + 1))
The per-word (not per-token) normalization keeps candidates with different
sub-word segmentations comparable and mirrors the KenLM setup.

Sentences are scored one at a time (batch=1) so latency is comparable to KenLM.

Usage (inside the LLM container):
  python scripts/llm_score.py Qwen/Qwen2.5-0.5B
"""
import argparse, csv, json, math, os, sys, time
from pathlib import Path

import psutil
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from score import load_dataset  # noqa: E402
from textnorm import normalize  # noqa: E402


@torch.inference_mode()
def sentence_logprob(model, tok, text):
    ids = tok(text, add_special_tokens=False).input_ids
    ids = [tok.eos_token_id] + ids + [tok.eos_token_id]       # <s> ... </s>
    x = torch.tensor([ids])
    logits = model(x).logits[0, :-1].float()
    logp = torch.log_softmax(logits, -1).gather(1, x[0, 1:, None]).sum().item()
    return logp, len(ids) - 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--dataset", default="data/ua_asr_hypotheses_500.jsonl")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=42)
    # 4 threads: on the 8-vCPU Docker VM, 8 threads give no further speed-up
    # (scripts/llm_latency.py) and are much slower if anything else is running
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    proc = psutil.Process()
    rss0 = proc.memory_info().rss
    t = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).eval()
    load_s = time.perf_counter() - t
    n_params = sum(p.numel() for p in model.parameters())

    recs = load_dataset(args.dataset, args.seed)
    rows, t_score, n_scored, n_tokens = [], 0.0, 0, 0
    for i, r in enumerate(recs):
        scored = []
        for orig_idx, hyp in r["cands"]:
            norm = normalize(hyp)
            t = time.perf_counter()
            lp, ntok = sentence_logprob(model, tok, norm)
            t_score += time.perf_counter() - t
            n_scored += 1; n_tokens += ntok
            n = len(norm.split()) + 1
            scored.append(dict(orig_idx=orig_idx, hyp=hyp, norm=norm,
                               logprob=lp / math.log(10),   # store log10 like KenLM
                               ppl=math.exp(-lp / n), oov=0,
                               correct=norm == r["ref_norm"]))
        order = sorted(range(len(scored)), key=lambda k: scored[k]["ppl"])
        best = scored[order[0]]
        rows.append(dict(utt_id=r["utt_id"], reference=r["reference"], ref_norm=r["ref_norm"],
                         selected=best["hyp"], selected_norm=best["norm"],
                         em_norm=best["correct"], em_raw=best["hyp"] == r["reference"],
                         ref_rank=1 + next(k for k, j in enumerate(order) if scored[j]["correct"]),
                         tie=False, candidates=[scored[j] for j in order]))
        if (i + 1) % 50 == 0:
            acc = sum(x["em_norm"] for x in rows) / len(rows)
            print(f"{i + 1:>4}/{len(recs)}  EM={acc:.3f}  {1000 * t_score / n_scored:.1f} ms/sent", flush=True)

    name = args.model.split("/")[-1]
    pred_dir = Path(args.out) / "predictions"; pred_dir.mkdir(parents=True, exist_ok=True)
    with open(pred_dir / f"llm_{name}.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    import jiwer
    summary = dict(
        model=name, params_m=round(n_params / 1e6),
        em_norm=sum(x["em_norm"] for x in rows) / len(rows),
        em_raw=sum(x["em_raw"] for x in rows) / len(rows),
        wer=jiwer.wer([x["ref_norm"] for x in rows], [x["selected_norm"] for x in rows]),
        mean_ref_rank=sum(x["ref_rank"] for x in rows) / len(rows),
        load_s=round(load_s, 1),
        ms_per_sentence=round(1000 * t_score / n_scored, 1),
        tokens_per_sentence=round(n_tokens / n_scored, 1),
        weights_mb_fp32=round(n_params * 4 / 1e6),
        rss_increase_mb=round((proc.memory_info().rss - rss0) / 1e6),
        threads=args.threads,
    )
    print(json.dumps(summary, indent=2))
    path = Path(args.out) / "llm_summary.csv"
    existing = list(csv.DictReader(open(path, encoding="utf-8"))) if path.exists() else []
    existing = [e for e in existing if e["model"] != name] + [summary]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary)); w.writeheader(); w.writerows(existing)


if __name__ == "__main__":
    main()
