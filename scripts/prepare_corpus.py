"""Stream UberText 2.0 (news, tokenized), normalize, filter, de-leak, sample.

The bz2 archive (~3.5 GB) is never stored: it is decompressed on the fly.
Because the file is ordered by document, taking the first N sentences would
bias the corpus towards a few sources / time period. Instead each normalized
sentence is kept with probability --keep-prob, until --target sentences are
collected, i.e. the sample spans a window ~1/keep_prob times larger.

Outputs (data/corpus/):
  news_full.txt          shuffled sample of --target unique sentences
  news_{10K,100K,1M,5M}.txt  nested prefixes of the shuffled sample
  corpus_stats.json      counts for the report
"""
import argparse, bz2, json, random, sys, time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).parent))
from textnorm import normalize, is_good_sentence  # noqa: E402

URL = ("https://lang.org.ua/static/downloads/ubertext2.0/news/tokenized/"
       "ubertext.news.filter_rus_gcld+short.text_only.txt.bz2")
SIZES = {"10K": 10_000, "100K": 100_000, "1M": 1_000_000, "5M": 5_000_000}


def stream_lines(url):
    r = requests.get(url, stream=True, timeout=120)
    r.raise_for_status()
    dec, tail, nbytes = bz2.BZ2Decompressor(), b"", 0
    for chunk in r.iter_content(1 << 20):
        nbytes += len(chunk)
        data = tail + dec.decompress(chunk)
        *lines, tail = data.split(b"\n")
        for ln in lines:
            yield ln.decode("utf-8", "replace"), nbytes
        if dec.eof:
            break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data/ua_asr_hypotheses_500.jsonl")
    ap.add_argument("--out", default="data/corpus")
    ap.add_argument("--target", type=int, default=5_000_000)
    ap.add_argument("--keep-prob", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    # Leak protection: normalized references (and all candidates) of the test set
    test = [json.loads(l) for l in open(args.dataset, encoding="utf-8")]
    refs = {normalize(r["reference"]) for r in test}
    cands = {normalize(h) for r in test for h in r["hypotheses"]}

    st = dict(raw_lines=0, empty=0, filtered=0, duplicates=0,
              leaked_reference=0, leaked_candidate=0, sampled_out=0, kept=0)
    seen, kept = set(), []
    t0, last = time.time(), 0
    for line, nbytes in stream_lines(URL):
        st["raw_lines"] += 1
        if not line.strip():
            st["empty"] += 1; continue
        norm = normalize(line)
        if not is_good_sentence(norm):
            st["filtered"] += 1; continue
        if norm in refs:
            st["leaked_reference"] += 1; continue
        if norm in cands:
            st["leaked_candidate"] += 1; continue
        if rng.random() >= args.keep_prob:
            st["sampled_out"] += 1; continue
        h = hash(norm)  # de-duplicate among kept sentences only (bounded memory)
        if h in seen:
            st["duplicates"] += 1; continue
        seen.add(h)
        kept.append(norm)
        if len(kept) >= args.target:
            break
        if time.time() - last > 30:
            last = time.time()
            print(f"[{last - t0:6.0f}s] {nbytes / 1e6:8.0f} MB read, "
                  f"{st['raw_lines']:>11,} lines, kept {len(kept):>9,}", flush=True)

    st["kept"] = len(kept)
    st["compressed_mb_read"] = round(nbytes / 1e6, 1)
    st["seconds"] = round(time.time() - t0)
    rng.shuffle(kept)
    with open(out / "news_full.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(kept) + "\n")
    subsets = {}
    for name, n in SIZES.items():
        if n > len(kept):
            continue
        part = kept[:n]
        (out / f"news_{name}.txt").write_text("\n".join(part) + "\n", encoding="utf-8")
        subsets[name] = dict(sentences=n, tokens=sum(len(s.split()) for s in part))
    st["subsets"] = subsets
    st["keep_prob"], st["seed"], st["source"] = args.keep_prob, args.seed, URL
    (out / "corpus_stats.json").write_text(json.dumps(st, indent=2, ensure_ascii=False))
    print(json.dumps(st, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
