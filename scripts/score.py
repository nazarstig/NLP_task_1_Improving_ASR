"""Rescore N-best ASR hypotheses with KenLM models and evaluate.

For every record:
  1. candidates are shuffled with a fixed seed (in the raw file the reference
     is ALWAYS candidate #0, so "pick the first" on ties would be cheating)
  2. each candidate is normalized exactly like the LM training corpus
  3. log10 P(sentence) = model.score(norm, bos=True, eos=True)
     PPL = 10 ** (-log10P / N), N = number of words + 1 (the </s> token,
     same convention as kenlm.Model.perplexity)
  4. the candidate with the lowest PPL is selected; ties are broken by the
     shuffled order, i.e. randomly

Metrics:
  em_norm   exact match after normalization (primary; candidates differing from
            the reference only in punctuation spacing count as correct)
  em_raw    exact match of raw strings (strict, for reference)
  wer/cer   of the selected candidate vs. reference (normalized)
  ref_rank  mean rank of the (best) correct candidate, 1 = best
  ties      records where the best PPL is shared by >1 distinct candidates

Usage (inside container):
  python scripts/score.py models/news_5M_3gram.binary [more models...]
"""
import argparse, csv, json, random, sys, time
from pathlib import Path

import jiwer
import kenlm

sys.path.insert(0, str(Path(__file__).parent))
from textnorm import normalize  # noqa: E402


class UnigramARPA:
    """Minimal unigram LM with the kenlm.Model interface.

    kenlm (both build_binary and the Python module) refuses order-1 models, so
    the unigram ARPA from lmplz is read directly. Semantics match KenLM:
    log10 P = sum log10 p(w) over words + log10 p(</s>); OOV -> p(<unk>).
    """
    order = 1

    def __init__(self, path):
        self.logp, in_uni = {}, False
        for line in open(path, encoding="utf-8"):
            line = line.rstrip("\n")
            if line.startswith("\\1-grams:"):
                in_uni = True; continue
            if in_uni:
                if not line or line.startswith("\\"):
                    break
                parts = line.split("\t")
                self.logp[parts[1]] = float(parts[0])
        self.unk = self.logp["<unk>"]

    def full_scores(self, sent, bos=True, eos=True):
        words = sent.split() + (["</s>"] if eos else [])
        for w in words:
            lp = self.logp.get(w)
            yield (self.unk if lp is None else lp), 1, lp is None

    def score(self, sent, bos=True, eos=True):
        return sum(s for s, _, _ in self.full_scores(sent, bos, eos))


def load_model(path):
    return UnigramARPA(path) if str(path).endswith(".unigram.arpa") else kenlm.Model(str(path))


def load_dataset(path, seed):
    recs = []
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        rng = random.Random(f"{seed}-{r['utt_id']}")
        cands = list(enumerate(r["hypotheses"]))      # keep original index
        rng.shuffle(cands)
        recs.append(dict(utt_id=r["utt_id"], reference=r["reference"],
                         ref_norm=normalize(r["reference"]), cands=cands))
    return recs


def ppl_and_info(model, norm):
    lp = model.score(norm, bos=True, eos=True)
    n = len(norm.split()) + 1
    oov = sum(1 for _, _, is_oov in model.full_scores(norm, bos=True, eos=True) if is_oov)
    return 10 ** (-lp / n), lp, oov


def evaluate(model_path, recs):
    t_load = time.perf_counter()
    model = load_model(model_path)
    t_load = time.perf_counter() - t_load

    rows, n_scored, t_score = [], 0, 0.0
    for r in recs:
        scored = []
        for orig_idx, hyp in r["cands"]:
            norm = normalize(hyp)
            t = time.perf_counter()
            ppl, lp, oov = ppl_and_info(model, norm)
            t_score += time.perf_counter() - t
            n_scored += 1
            scored.append(dict(orig_idx=orig_idx, hyp=hyp, norm=norm,
                               ppl=ppl, logprob=lp, oov=oov,
                               correct=norm == r["ref_norm"]))
        order = sorted(range(len(scored)), key=lambda i: scored[i]["ppl"])  # stable -> shuffled order breaks ties
        best = scored[order[0]]
        tie = len({scored[i]["norm"] for i in order if scored[i]["ppl"] == best["ppl"]}) > 1
        ref_rank = 1 + next(k for k, i in enumerate(order) if scored[i]["correct"])
        rows.append(dict(utt_id=r["utt_id"], reference=r["reference"], ref_norm=r["ref_norm"],
                         selected=best["hyp"], selected_norm=best["norm"],
                         em_norm=best["correct"], em_raw=best["hyp"] == r["reference"],
                         ref_rank=ref_rank, tie=tie,
                         candidates=[scored[i] for i in order]))

    n = len(rows)
    refs = [r["ref_norm"] for r in rows]; hyps = [r["selected_norm"] for r in rows]
    summary = dict(
        model=Path(model_path).name, order=model.order,
        em_norm=sum(r["em_norm"] for r in rows) / n,
        em_raw=sum(r["em_raw"] for r in rows) / n,
        wer=jiwer.wer(refs, hyps), cer=jiwer.cer(refs, hyps),
        mean_ref_rank=sum(r["ref_rank"] for r in rows) / n,
        ties=sum(r["tie"] for r in rows),
        load_s=round(t_load, 3),
        ms_per_sentence=round(1000 * t_score / n_scored, 4),
        size_mb=round(Path(model_path).stat().st_size / 1e6, 1),
    )
    return summary, rows


def baselines(recs):
    """Chance-level and oracle numbers that do not depend on an LM."""
    rand_em = sum(sum(normalize(h) == r["ref_norm"] for _, h in r["cands"]) / len(r["cands"])
                  for r in recs) / len(recs)
    all_refs = [r["ref_norm"] for r in recs for _ in r["cands"]]
    all_hyps = [normalize(h) for r in recs for _, h in r["cands"]]
    return dict(random_em_norm=rand_em,
                random_wer=jiwer.wer(all_refs, all_hyps),
                first_candidate_em_unshuffled=1.0,
                oracle_em_norm=1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--dataset", default="data/ua_asr_hypotheses_500.jsonl")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(exist_ok=True)
    recs = load_dataset(args.dataset, args.seed)
    base = baselines(recs)
    (out / "baselines.json").write_text(json.dumps(base, indent=2))
    print("baselines:", json.dumps(base))

    summary_path = out / "summary.csv"
    fields = ["model", "order", "em_norm", "em_raw", "wer", "cer", "mean_ref_rank",
              "ties", "load_s", "ms_per_sentence", "size_mb"]
    existing = {}
    if summary_path.exists():
        existing = {row["model"]: row for row in csv.DictReader(open(summary_path, encoding="utf-8"))}

    pred_dir = out / "predictions"; pred_dir.mkdir(exist_ok=True)
    for mp in args.models:
        summary, rows = evaluate(mp, recs)
        existing[summary["model"]] = summary
        name = Path(mp).name.split(".")[0]
        with open(pred_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{summary['model']:<32} EM(norm)={summary['em_norm']:.3f} "
              f"EM(raw)={summary['em_raw']:.3f} WER={summary['wer']:.4f} "
              f"rank={summary['mean_ref_rank']:.2f} ties={summary['ties']}")

    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for k in sorted(existing):
            w.writerow({f: existing[k].get(f) for f in fields})


if __name__ == "__main__":
    main()
