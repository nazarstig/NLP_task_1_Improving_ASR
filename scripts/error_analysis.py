"""Error analysis of LM rescoring.

1. Every erroneous candidate is classified by the kind of ASR error it contains
   (word-level alignment of normalized candidate vs. reference).
2. Pairwise accuracy per error type and per model: how often the LM gives the
   reference a lower perplexity than that candidate (ties count 0.5).
   This is finer-grained than exact match: it tells WHICH errors an n-gram LM
   can and cannot detect.
3. Qualitative examples: failures of the best model, and records fixed by
   going from 1-gram to 2-gram / from small to large corpus.

Usage (inside container): python scripts/error_analysis.py
"""
import argparse, collections, difflib, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from score import UnigramARPA  # noqa: E402

FUNCTION_WORDS = set("""в у на з із зі до від для за про по під над при через без між і й та а але
що як чи не ні же ж б би то це його її їх він вона вони ми ви я ти свій своє своя свої""".split())

TYPE_NAMES = {
    "deletion_function": "missing function word",
    "deletion_content": "missing content word",
    "insertion_repeat": "inserted/repeated word",
    "insertion_other": "inserted word",
    "split_merge": "word split / merged",
    "ending": "wrong ending (morphology)",
    "spelling": "spelling / phonetic substitution",
    "multi": "multiple edits",
}


def classify(ref, hyp):
    r, h = ref.split(), hyp.split()
    if "".join(r) == "".join(h):
        return "split_merge"
    ops = [op for op in difflib.SequenceMatcher(a=r, b=h, autojunk=False).get_opcodes() if op[0] != "equal"]
    if len(ops) != 1:
        return "multi"
    tag, i1, i2, j1, j2 = ops[0]
    if tag == "delete" and i2 - i1 == 1:
        return "deletion_function" if r[i1] in FUNCTION_WORDS else "deletion_content"
    if tag == "insert" and j2 - j1 == 1:
        w = h[j1]
        neigh = r[max(0, i1 - 1):i1 + 1]
        similar = any(difflib.SequenceMatcher(a=w, b=x).ratio() >= 0.6 for x in neigh)
        return "insertion_repeat" if similar else "insertion_other"
    if tag == "replace" and i2 - i1 == 1 and j2 - j1 == 1:
        a, b = r[i1], h[j1]
        k = 0
        while k < min(len(a), len(b)) and a[k] == b[k]:
            k += 1
        # same stem, difference confined to the last 3 characters -> inflection
        return "ending" if k >= 3 and max(len(a), len(b)) - k <= 3 else "spelling"
    return "multi"


def changed_words(ref, hyp):
    r, h = ref.split(), hyp.split()
    out = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=r, b=h, autojunk=False).get_opcodes():
        if tag != "equal":
            out.append((" ".join(r[i1:i2]) or "∅", " ".join(h[j1:j2]) or "∅"))
    return out


def load_preds(path):
    return {json.loads(l)["utt_id"]: json.loads(l) for l in open(path, encoding="utf-8")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", default="results/predictions")
    ap.add_argument("--best", default="news_5M_3gram")
    ap.add_argument("--vocab", default="models/news_5M_1gram.unigram.arpa")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)

    vocab = set(UnigramARPA(args.vocab).logp)
    # n-gram models (news_*) and, if present, neural LMs from llm_score.py (llm_*)
    models = sorted(p.stem for p in Path(args.pred_dir).glob("*.jsonl")
                    if p.stem.startswith(("news_", "llm_")))
    preds = {m: load_preds(Path(args.pred_dir) / f"{m}.jsonl") for m in models}

    # --- 1+2: error types and pairwise accuracy -------------------------------
    any_pred = preds[args.best]
    type_counts = collections.Counter()
    pair = {m: collections.defaultdict(float) for m in models}
    pair_n = collections.Counter()
    oov_pair = {m: collections.defaultdict(float) for m in models}
    oov_n = collections.Counter()
    for uid, rec in any_pred.items():
        ref = rec["ref_norm"]
        for c in rec["candidates"]:
            if c["correct"]:
                continue
            t = classify(ref, c["norm"])
            type_counts[t] += 1; pair_n[t] += 1
            # is the error located on words unknown to the LM?
            words = [w for pair_ in changed_words(ref, c["norm"]) for w in " ".join(pair_).split()]
            oov_key = "OOV involved" if any(w not in vocab and w != "∅" for w in words) else "all in vocabulary"
            oov_n[oov_key] += 1
            for m in models:
                cands = preds[m][uid]["candidates"]
                ref_ppl = next(x["ppl"] for x in cands if x["correct"])
                c_ppl = next(x["ppl"] for x in cands if x["orig_idx"] == c["orig_idx"])
                win = 1.0 if ref_ppl < c_ppl else 0.5 if ref_ppl == c_ppl else 0.0
                pair[m][t] += win; oov_pair[m][oov_key] += win

    pairwise = {m: {t: pair[m][t] / pair_n[t] for t in pair_n} for m in models}
    pairwise_oov = {m: {k: oov_pair[m][k] / oov_n[k] for k in oov_n} for m in models}

    # --- 3: qualitative examples -------------------------------------------------
    best = preds[args.best]
    failures = []
    for uid, rec in best.items():
        if rec["em_norm"]:
            continue
        ref_c = next(x for x in rec["candidates"] if x["correct"])
        sel = rec["candidates"][0]
        failures.append(dict(
            utt_id=uid, reference=rec["reference"], selected=rec["selected"],
            type=classify(rec["ref_norm"], rec["selected_norm"]),
            diff=changed_words(rec["ref_norm"], rec["selected_norm"]),
            ppl_selected=round(sel["ppl"], 1), ppl_reference=round(ref_c["ppl"], 1),
            oov_selected=sel["oov"], oov_reference=ref_c["oov"], tie=rec["tie"]))

    def fixed(a, b):
        res = []
        for uid in preds[a]:
            if not preds[a][uid]["em_norm"] and preds[b][uid]["em_norm"]:
                ra = preds[a][uid]
                res.append(dict(utt_id=uid, reference=ra["reference"],
                                wrong_choice=ra["selected"],
                                diff=changed_words(ra["ref_norm"], ra["selected_norm"]),
                                type=classify(ra["ref_norm"], ra["selected_norm"])))
        return res

    fixed_by_order = fixed("news_5M_1gram", "news_5M_2gram")
    fixed_by_data = fixed("news_10K_3gram", "news_5M_3gram")
    broken_by_order = fixed("news_5M_2gram", "news_5M_1gram")

    report = dict(
        type_names=TYPE_NAMES,
        candidate_error_types=dict(type_counts.most_common()),
        pairwise_accuracy=pairwise,
        pairwise_accuracy_oov=pairwise_oov, oov_counts=dict(oov_n),
        best_model=args.best,
        failures=failures,
        failure_types=dict(collections.Counter(f["type"] for f in failures).most_common()),
        fixed_1gram_to_2gram=dict(n=len(fixed_by_order),
                                  types=dict(collections.Counter(x["type"] for x in fixed_by_order).most_common()),
                                  examples=fixed_by_order[:15]),
        broken_1gram_to_2gram=dict(n=len(broken_by_order), examples=broken_by_order[:10]),
        fixed_10K_to_5M=dict(n=len(fixed_by_data),
                             types=dict(collections.Counter(x["type"] for x in fixed_by_data).most_common()),
                             examples=fixed_by_data[:15]),
    )
    (out / "error_analysis.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # console summary
    print("candidate error types:", report["candidate_error_types"])
    order = [m for s in ("10K", "100K", "1M", "5M") for m in models if f"_{s}_" in m]
    order += [m for m in models if m.startswith("llm_")]
    print(f"\n{'pairwise acc.':<34}" + "".join(f"{m.replace('news_', '').replace('llm_', '')[:10]:>11}" for m in order))
    for t, _ in type_counts.most_common():
        print(f"{TYPE_NAMES[t]:<34}" + "".join(f"{pairwise[m][t]:>11.3f}" for m in order))
    for k in oov_n:
        print(f"{k + f' (n={oov_n[k]})':<34}" + "".join(f"{pairwise_oov[m][k]:>11.3f}" for m in order))
    print("\nbest-model failures:", report["failure_types"])
    for f in failures:
        print(f"  [{f['type']}] {f['diff']}  ppl sel/ref={f['ppl_selected']}/{f['ppl_reference']} "
              f"oov sel/ref={f['oov_selected']}/{f['oov_reference']} tie={f['tie']}")
    print("\nfixed 1g->2g:", report["fixed_1gram_to_2gram"]["n"], report["fixed_1gram_to_2gram"]["types"])
    print("broken 1g->2g:", report["broken_1gram_to_2gram"]["n"])
    print("fixed 10K->5M (3g):", report["fixed_10K_to_5M"]["n"], report["fixed_10K_to_5M"]["types"])


if __name__ == "__main__":
    main()
