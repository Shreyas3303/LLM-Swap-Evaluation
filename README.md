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

## Real-data study: 4 open embedding models × 3 BEIR datasets

`benchmarks/beir_study.py`, run with [`notebooks/run_study.ipynb`](notebooks/run_study.ipynb) on a Colab T4
(December 2026). Models: all-MiniLM-L6-v2, bge-small-en-v1.5, e5-base-v2, gte-base. Datasets: SciFact
(science claims), NFCorpus (medical) and FiQA (finance), all test queries. That's 18 model pairs. Truth =
NDCG@10 from each dataset's human relevance labels; "significant" = paired 95% interval excludes 0.

| Finding | Result |
|---|---|
| **Leaderboard picks the wrong winner** | **2 of 13** significant pairs (15%): bge-small ranks above gte-base on the leaderboard (51.68 vs 51.14), yet gte-base won by **+0.049** NDCG@10 [+0.025, +0.072] on SciFact and **+0.056** [+0.029, +0.083] on NFCorpus |
| **"Upgrades" you can't tell apart** | **5 of 18** pairs (28%) had no detectable difference: bge-small vs e5-base on all three datasets, despite a 1.4-point leaderboard gap, and every pair among the top three models on FiQA |
| **Same pair, different answer by domain** | gte-base beat bge-small and e5-base clearly on SciFact and NFCorpus, but was indistinguishable from both on FiQA |
| **Hidden slice regressions** | **0 of 13** significant upgrades were significantly worse on any query cluster (BH, FDR 10%); the worst cluster-level change was −0.018 |

How to read this:

* **The leaderboard got the coarse ranking right.** MiniLM lost every comparison. **It was wrong or
  uninformative about the models people actually choose between**, those within about a point of each other,
  in 7 of the 9 comparisons among the top three. That held even though the leaderboard average
  *includes these three datasets*.
* **No hidden regressions here is a real result, with limited power.** These four models are similar
  general-purpose encoders, and each dataset has only 300–650 test queries, split into about 4 clusters,
  so a cluster-level drop smaller than roughly 0.05–0.10 NDCG@10 would likely go undetected. Swaps between more different
  systems (a domain-tuned model, a multilingual model, a different chunking) are where slice regressions are
  more likely. That is the next experiment.
* Leaderboard scores: MTEB "Retrieval (15)" averages from the
  [bge-small-en-v1.5 model card](https://huggingface.co/BAAI/bge-small-en-v1.5), retrieved 2026-12-05.
  all-MiniLM-L6-v2 isn't in that table; it lost every pair, so its exact score can't change the result.
* BEIR labels are incomplete (unlabeled results count as irrelevant), which can favor some models.
* Not yet run: finding 3 (a real LLM judge corrected by sampled labels). The notebook can run it for free with an open model (Qwen2.5 via Ollama) on the Colab GPU, or with a paid API judge.

Raw numbers: [`results/beir/`](results/beir/).

### Rerun it

**Easiest:** open [`notebooks/run_study.ipynb`](notebooks/run_study.ipynb) in
[Google Colab](https://colab.research.google.com/github/Shreyas3303/LLM-Swap-Evaluation/blob/main/notebooks/run_study.ipynb),
choose a T4 GPU, fill in the leaderboard scores, and run all cells (about an hour).

Or locally:

```bash
pip install -e ".[st]"
# put BEIR datasets (scifact, nfcorpus, fiqa) from https://github.com/beir-cellar/beir in data/beir/
python benchmarks/beir_study.py --config benchmarks/study.json --out results/beir
OPENAI_API_KEY=... python benchmarks/beir_study.py --config benchmarks/study.json --judge openai:gpt-4.1-mini
```

ArguAna is left out on purpose: its queries also appear in its corpus, so every model would retrieve the query itself.

## Related tools and research

swapsafe is not the first tool to evaluate retrieval with LLM judges, and it doesn't try to replace the
broader ones. It answers a single release decision, *should we switch from embedding model A to B?*, as
rigorously as possible.

* **RAG evaluation and LLM observability tools** (for example Ragas, DeepEval, TruLens, LangSmith, Arize Phoenix,
  Braintrust) score retrieval and generation with LLM judges, track metrics over time and manage test sets.
  They cover far more of the pipeline than swapsafe does, and they evolve quickly, so check their current
  docs for statistical features.
* **Prediction-powered inference** is published research with a reference library
  ([`ppi_py`](https://github.com/aangelopoulos/ppi_py)); it has been applied to IR evaluation
  ([Oosterhuis et al., KDD 2024](https://arxiv.org/abs/2407.02464)) and RAG evaluation ([ARES](https://arxiv.org/abs/2311.09476)).
* **Large search teams** run internal A/B and interleaving infrastructure that does the online half of this at scale.

What swapsafe puts together in one workflow:

| | swapsafe |
|---|---|
| Question it answers | Is B better than A on *our* queries, and for whom is it worse? |
| Statistical guarantee | Paired PPI++ intervals that stay valid however biased the LLM judge is |
| Label budget | Stratified human sampling, plus a power estimate of how many more labels a decision needs |
| Regressions | Per-slice intervals with Benjamini-Hochberg false-discovery control |
| Labeling | Blind, shuffled UI or spreadsheet round trip; follow-up rounds per slice without breaking validity |
| Rollout | Shadow mode, team-draft interleaving and a CI gate, from the same workspace |
| Evidence | A simulation with known ground truth, and a public-data study you can rerun |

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
(`--a-doc-field image --b-doc-field image`). Judges: `openai:<model>` or `anthropic:<model>`; image results are sent as images. For a free judge, serve an open model with [Ollama](https://ollama.com) or vLLM and set `OPENAI_BASE_URL=http://localhost:11434/v1`, e.g. `--judge openai:qwen2.5:7b --brief` (`--brief` = grade-only prompt, much faster on small GPUs).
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
`online/` (shadow, interleaving, analysis) · `benchmarks/` (both studies) · `notebooks/` (Colab runner for the real-data study).

## Limitations

* PPI's guarantee is asymptotic. With fewer than ~100 labels it under-covers (see above).
* Slices with only a handful of labeled queries get wide intervals. The report says how many more
  labels would confirm or clear a slice the judge is suspicious of.
* Metrics are computed on the pooled top-k, which answers "which system's results are better",
  not absolute recall over the whole corpus.
* Simulated clicks in the tests check the online pipeline only. Interleaving results need real users.

## Roadmap

- [x] Run the BEIR study (findings 1–2 above)
- [ ] Finding 3: real LLM judge + PPI on BEIR
- [ ] Slice regressions across more different systems (domain-tuned, multilingual, API models)
- [ ] Blog post
- [ ] Active label allocation: spend the next labels where the judge disagrees most
- [ ] Judge calibration report (which query types the judge gets wrong)
- [ ] Multimodal study: CLIP vs SigLIP family on a product-image benchmark, with a vision LLM judge
