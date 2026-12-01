# swapsafe

**Know what an embedding-model swap will do to your search before your users do.**

Teams running semantic search or RAG swap embedding models every few months: a new model tops
the leaderboard, someone re-indexes, and nothing errors. Quality just shifts, usually up on
average and sometimes sharply down for one kind of query. Then, weeks later, a customer notices.

swapsafe answers the questions you need answered before cutting over, with statistics you can defend:

1. **Is B actually better than A on *our* queries?** An interval, not a vibe, from an LLM judge
   corrected by ~150 human labels. The interval stays valid even when the judge is biased.
2. **Who gets hurt?** Query slices where B is significantly worse, with false-discovery control,
   and side-by-side examples.
3. **Does it hold up on live traffic?** Shadow mode and interleaving, plus a pass/fail gate for CI.

![swapsafe report](docs/report.png)

*The demo report: B is +0.16 NDCG@10 better overall, but 46 points worse on warranty questions.
The LLM judge alone would have said B is slightly **worse** (−0.018): it was biased.*

```bash
pip install -e .
swapsafe demo ws/        # synthetic example with a known answer; no API key needed
open ws/report.html
```

---

## Why the obvious approaches fail

| Approach | Problem |
|---|---|
| Trust the leaderboard | Public benchmark rankings often don't carry over to a specific domain ([FinMTEB](https://arxiv.org/abs/2409.18511), [DisastIR](https://arxiv.org/abs/2505.15856), [MTEB-BR](https://arxiv.org/abs/2607.04581)). |
| Label a few hundred queries by hand | Unbiased, but with 150 queries the 95% interval on an NDCG@10 difference is about ±0.04: too wide to see most real changes. |
| Use an LLM as the judge | Narrow intervals, but systematically off. In the simulation below, even a merely *noisy* (unbiased per-label) judge produced intervals that missed the truth **99% of the time**, because grade noise biases rank metrics. |
| Compare averages | A swap can be better on average while breaking a slice of queries, such as one product area, one language or one customer tier. |

swapsafe combines the last three properly:

* **Prediction-powered inference (PPI++)** uses the human sample to measure and cancel the judge's
  bias, while keeping most of the judge's precision ([Angelopoulos et al., 2023](https://arxiv.org/abs/2311.01453);
  applied to IR by [Oosterhuis et al., KDD 2024](https://arxiv.org/abs/2407.02464) and to RAG by [ARES](https://arxiv.org/abs/2311.09476)).
  swapsafe uses it for **paired** system comparisons, **per slice**, with **stratified** sampling.
* **Slices** come from your own query segments (product area, locale, tier) or from k-means
  over queries. Each gets its own PPI interval; Benjamini-Hochberg controls false alarms across slices.
* **Labeling is designed for validity.** Queries are sampled uniformly within slices, every pooled
  result is graded, and results are shown blind and shuffled so annotators can't favor a system.
  Follow-up labeling can target one suspicious slice without breaking the estimates.

## Results so far: simulation (known ground truth)

`benchmarks/simulation_study.py`, 200 replications × 4 judge types × 4 label budgets, on the demo's
help-center problem (true Δ = +0.161 NDCG@10, warranty slice −0.50).

![simulation](results/simulation.png)

| Judge | Judge-only: covers truth | PPI, 100 labels: covers truth | PPI width at 100 labels | Human-only labels for the same width |
|---|---|---|---|---|
| good | 100% | 94% | 0.039 | ~520 |
| noisy (unbiased per label) | 0.5% | 96% | 0.052 | ~290 |
| lenient (biased) | 0% | 94% | 0.054 | ~270 |
| very lenient + noisy | 0% | 94% | 0.061 | ~210 |

* **An LLM judge on its own is confidently wrong** unless it is very good, and you can't tell which case you're in without human labels.
* **PPI with 100 human labels is as precise as 210–520 labels without the judge (2–5× fewer)**,
  and its intervals cover the truth 94–96% of the time with every judge tested (target: 95%).
* **Limitation found:** at 50 labels spread over 8 slices, PPI covers only ~90%; small strata make
  the variance estimates optimistic. Use ≥100 labels (the default sampling round is 150).
* The planted warranty regression was flagged in >99% of runs with zero false flags on healthy
  slices. It is a large effect, though; the real-data study below is the honest test of slice detection.

Raw numbers: [`results/`](results/).

## The real-data study (run it, then fill this in)

`benchmarks/beir_study.py` runs every pair of popular open embedding models on public BEIR datasets
and answers three questions people argue about without data:

1. **How often does the leaderboard pick the wrong model for a given dataset?**
2. **How often does a significant "upgrade" hide a significant regression on some slice of queries, and how big is that slice?**
3. **With a real LLM judge, do PPI intervals still cover the truth, and how many labels do they save?**

Findings 1 and 2 need only embeddings (an hour or two on a free Colab GPU). Finding 3 needs an LLM API key (a few dollars with a small model and `max_queries: 1000`).

```bash
pip install -e ".[st]"
# download e.g. scifact, fiqa, nfcorpus, arguana from https://github.com/beir-cellar/beir into data/beir/
# fill each model's leaderboard score in benchmarks/study.json (note the date)
python benchmarks/beir_study.py --config benchmarks/study.json --out results/beir
OPENAI_API_KEY=... python benchmarks/beir_study.py --config benchmarks/study.json --judge openai:gpt-4.1-mini
```

| Finding | Result |
|---|---|
| Leaderboard picks the wrong winner | _x of y significant pairs_ |
| Significant upgrades hiding a significant slice regression | _x%, affecting on average y% of queries_ |
| PPI coverage / label savings with a real LLM judge | _…_ |

Caveat to report alongside: BEIR's labels are incomplete (unlabeled results count as irrelevant),
which can favor models similar to those used to build the labels.

## Using it on your own search

```bash
# corpus: doc_id,text   queries: query_id,text[,segment]   (parquet / csv / jsonl, or --beir DIR)
swapsafe init ws/ --corpus docs.parquet --queries queries.parquet \
    --model-a st:BAAI/bge-small-en-v1.5 --model-b openai:text-embedding-3-small \
    --judge openai:gpt-4.1-mini
swapsafe run ws/        # embed + retrieve with both; label-free churn diagnostics
swapsafe judge ws/      # LLM grades every result either system shows in its top 10
swapsafe sample ws/ --n 150
swapsafe label ws/      # browser UI on :8765  (or: export-labels / import-labels for a spreadsheet)
swapsafe report ws/     # verdict, slices, examples -> ws/report.html + ws/estimate.json
swapsafe gate ws/ --max-regression-share 0   # exit 1 unless B is better and no slice regressed
```

Then, on live traffic:

```bash
swapsafe serve ws/ --mode shadow       # serve A, run B silently: latency + how often users would see different results
swapsafe serve ws/ --mode interleave   # team-draft interleaving: clicks credit the system that served the result
swapsafe online ws/
```

Models: `st:<sentence-transformers id>`, `openai:<model>` (any OpenAI-compatible endpoint via
`OPENAI_BASE_URL`, including vLLM and Ollama), `clip:<open_clip id>` for image search
(`--a-doc-field image --b-doc-field image`). Judges: `openai:<model>` or `anthropic:<model>`; image results are sent as images.
[`examples/ci_gate.yml`](examples/ci_gate.yml) blocks a PR that changes the embedding model unless the gate passes.

## How it works

```
corpus, queries ──► embed + retrieve top-k with A and B ──► pool = union of both top-k
                                    │                           │
                    label-free: overlap, RBO, top-1 churn       ├─► LLM judge grades every pooled pair
                    slices: your segments or k-means            └─► humans grade all pooled pairs of
                                                                    ~150 sampled queries (stratified)
per query: Δ = NDCG_B − NDCG_A  (judge Δ̂ for all, human Δ for the sample)
per slice: PPI++  θ = mean(Δ_L) + λ(mean(Δ̂_U) − mean(Δ̂_L)),  λ tuned for minimum variance
overall:   stratified combination;  slices: BH-adjusted p-values  ──► verdict, report, gate
```

Code map: `retrieval.py` (embedding, top-k, slicing) · `judge.py` (LLM judges, cached) ·
`labeling.py` (sampling design, labeling UI, CSV round trip) · `ppi.py` (PPI++, stratification,
power, BH) · `analysis.py` (verdict and slice statuses) · `report.py` (single-file HTML) ·
`online/` (shadow, interleaving, analysis) · `benchmarks/` (both studies).

## Limitations

* PPI's guarantee is asymptotic. With fewer than ~100 labels it under-covers (see above).
* Slices with only a handful of labeled queries get wide intervals. The report says how many more
  labels would confirm or clear a slice the judge is suspicious of.
* Metrics are computed on the pooled top-k, which answers "which system's results are better",
  not absolute recall over the whole corpus.
* Simulated clicks in the tests check the online pipeline only. Interleaving results need real users.

## Roadmap

- [ ] Run the BEIR study and publish the findings (blog post + this README)
- [ ] Active label allocation: spend the next labels where the judge disagrees most
- [ ] Judge calibration report (which query types the judge gets wrong)
- [ ] Multimodal study: CLIP vs SigLIP family on a product-image benchmark, with a vision LLM judge
