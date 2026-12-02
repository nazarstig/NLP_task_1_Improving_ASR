# ukr-asr-lm-rescoring

N-best ASR hypothesis rescoring for Ukrainian with KenLM n-gram language models.

Each of 500 Ukrainian news headlines has 8 ASR-like candidates. Every candidate is
scored with an n-gram LM, the candidate with the lowest perplexity is selected,
and the selection is compared with the reference.

| Model (5M-sentence UberText news corpus) | Exact match | WER of selected |
|---|---|---|
| random choice | 16.0% | 13.65% |
| 1-gram | 84.2% | 1.93% |
| 2-gram | 95.4% | 0.54% |
| 3-gram | **95.8%** | **0.52%** |
| *bonus:* gpt2-uk (124M, CPU) | 79.8% | 2.37% |
| *bonus:* Qwen2.5-0.5B (CPU) | 53.0% | 6.02% |

KenLM scores a sentence in ~2 µs; the transformers need 88–389 ms.

The full write-up is in [report/report.pdf](report/report.pdf).

## Layout

```
data/ua_asr_hypotheses_500.jsonl   test set (500 records x 8 hypotheses)
docker/Dockerfile                  KenLM (lmplz, build_binary) + Python bindings
docker/Dockerfile.llm              + PyTorch CPU / transformers (bonus experiment)
run.sh                             run any command inside the container
scripts/textnorm.py                normalization shared by corpus and hypotheses
scripts/prepare_corpus.py          stream + sample UberText 2.0 news, remove test leakage
scripts/train_lms.sh               train orders 1-3 on 10K / 100K / 1M / 5M sentences
scripts/score.py                   rescoring + evaluation (EM, WER/CER, ranks, ties)
scripts/error_analysis.py          error types, pairwise accuracy, examples
scripts/scoring_variants.py        effect of length normalization
scripts/significance.py            Wilson intervals, McNemar tests
scripts/oov_rates.py               test OOV rate per corpus size
scripts/print_tables.py            print the two comparison tables from results/
scripts/llm_score.py               bonus: neural LM rescoring on CPU
scripts/kenlm_resources.py         bonus: KenLM memory / latency
scripts/llm_latency.py             bonus: neural LM latency at 1/4/8 threads
scripts/make_figures.py            report figures
results/                           all metrics, per-record predictions, logs
report/                            report source (HTML), figures, PDF
```

Corpora (`data/corpus/`) and models (`models/`) are not in the repository (≈3.5 GB);
they are rebuilt by the pipeline below.

## Reproduce

Requires Docker. On Windows, use Git Bash for `run.sh`.

```bash
docker build -t ukr-kenlm docker                                  # ~3 min
./run.sh python scripts/prepare_corpus.py                         # ~20 min, streams 1.2 GB
./run.sh bash scripts/train_lms.sh                                # ~20 min, 12 models
./run.sh python scripts/score.py models/*.binary models/*.unigram.arpa
./run.sh python scripts/error_analysis.py
python scripts/scoring_variants.py && python scripts/significance.py
python scripts/oov_rates.py && python scripts/make_figures.py      # needs matplotlib
python scripts/print_tables.py          # n-gram order and corpus size tables

# bonus (optional)
docker build -t ukr-kenlm-llm -f docker/Dockerfile.llm docker
IMAGE=ukr-kenlm-llm ./run.sh python scripts/llm_score.py malteos/gpt2-uk
IMAGE=ukr-kenlm-llm ./run.sh python scripts/llm_score.py Qwen/Qwen2.5-0.5B
IMAGE=ukr-kenlm-llm ./run.sh python scripts/kenlm_resources.py
IMAGE=ukr-kenlm-llm ./run.sh python scripts/llm_latency.py Qwen/Qwen2.5-0.5B malteos/gpt2-uk
```

Random seeds: corpus sampling 13, candidate shuffling 42.

## Notes on the evaluation protocol

* In the raw file the reference is always hypothesis #0, so candidates are shuffled
  (fixed seed) and perplexity ties are broken by the shuffled order.
* Hypotheses write apostrophes, hyphens and quotes with surrounding spaces
  (`п ' ятирічний`, `нью - йорка`); the reference does not. The same normalization is
  applied to the training corpus and to every candidate, and exact match is computed
  on normalized text. Raw-string exact match is reported too.
* 16 test references occur verbatim in UberText and are removed from the training data.
