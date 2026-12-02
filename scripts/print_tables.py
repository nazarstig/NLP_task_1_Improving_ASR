"""Print the two comparison tables required by the assignment from results/summary.csv.

  python scripts/print_tables.py
"""
import csv, json


rows = {r["model"].split(".")[0]: r for r in csv.DictReader(open("results/summary.csv", encoding="utf-8"))}
base = json.load(open("results/baselines.json"))
oov = {r["size"]: r for r in json.load(open("results/oov_rates.json"))}
corpus = json.load(open("results/corpus_stats.json"))["subsets"]  # copy of data/corpus/corpus_stats.json
SIZES = ["10K", "100K", "1M", "5M"]

print("Table A. N-gram order comparison (5M-sentence corpus)")
print(f"{'model':<14}{'EM norm':>9}{'EM raw':>9}{'WER %':>8}{'CER %':>8}{'rank':>7}{'ties':>6}{'MB':>8}")
print(f"{'random':<14}{base['random_em_norm']:>9.3f}{'':>9}{100 * base['random_wer']:>8.2f}")
for n in (1, 2, 3):
    r = rows[f"news_5M_{n}gram"]
    print(f"{n}-gram{'':<8}{float(r['em_norm']):>9.3f}{float(r['em_raw']):>9.3f}{100 * float(r['wer']):>8.2f}"
          f"{100 * float(r['cer']):>8.2f}{float(r['mean_ref_rank']):>7.2f}{r['ties']:>6}{float(r['size_mb']):>8.1f}")

print("\nTable B. Training corpus size vs. exact match (normalized)")
print(f"{'corpus':<8}{'sentences':>11}{'tokens':>12}{'ref OOV':>9}{'1-gram':>8}{'2-gram':>8}{'3-gram':>8}")
for s in SIZES:
    c = corpus.get(s, {})
    em = [float(rows[f"news_{s}_{n}gram"]["em_norm"]) for n in (1, 2, 3)]
    print(f"{s:<8}{c.get('sentences', 0):>11,}{c.get('tokens', 0):>12,}{oov[s]['ref_token_oov']:>9.2%}"
          + "".join(f"{e:>8.3f}" for e in em))