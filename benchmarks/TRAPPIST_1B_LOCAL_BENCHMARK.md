# Local AstroBERT benchmark on TRAPPIST-1 b

Measured on 15 December 2026 on the project's Windows laptop with an Intel Core i5-1145G7 (4 cores, 8 logical processors) and 16 GB of installed RAM. The model was `NeuML/astrobert-small-embeddings` at revision `8da45d590d7a23cd1aa6bd0a92c45766c1743c00`. PyTorch 2.15.0+cpu ran with four intra-op threads and Sentence Transformers 5.7.0 used batches of eight. Each process cached one model. SQLite held normalized 384-dimensional vectors.

## Workload

The input was *Thermal emission from the Earth-sized exoplanet TRAPPIST-1 b using JWST*, file `2303.14849v2.pdf`, SHA-256 `8a50a24693bb8f497e62767cf8af527ddcf662ba0d6059e065d5f75fee146d43`. PyMuPDF produced 19 pages and 49 passages. The source was a user upload. External scholarly search was disabled.

> What was the measured secondary eclipse depth of TRAPPIST-1 b, and how does its observed brightness temperature compare with the temperature expected under uniform heat redistribution? What does this difference imply about the planet’s atmosphere?

## Timings

These are wall-clock measurements using Python's performance counter. Repeated measurements report medians. The first four rows isolate encoding from storage, retrieval and generation. Model downloads were excluded.

| Operation | Runs | Time | Observed range |
| --- | ---: | ---: | ---: |
| First query immediately after installing the libraries | 1 | 80.65 s | — |
| First query in a second process with cached model files | 1 | 8.16 s | — |
| Encode the 49 passages with a loaded model | 3 | 2.23 s | 2.16–2.34 s |
| Encode the question with a loaded model | 15 | 14.56 ms | 12.50–17.19 ms |
| SQLite cosine search using an existing question vector | 25 | 18.74 ms | 16.39–27.17 ms |
| SQLite BM25 for the original question | 25 | 11.83 ms | 10.43–37.13 ms |
| SQLite BM25 and vector rank fusion using an existing question vector | 25 | 24.90 ms | 21.87–35.33 ms |
| Full keyword retrieval, four planned queries and reranking | 10 | 52.38 ms | 43.64–66.82 ms |
| Full local hybrid retrieval including encoding and reranking | 10 | 171.53 ms | 161.78–216.92 ms |
| Live API retrieval with Neo4j and local hybrid search, warm model | 5 | 1.069 s | 0.972–1.146 s |
| Immediate repeat on the same route using the results cache | 5 | 5.36 ms | 4.39–8.15 ms |

For the live API, six pairs of requests used a limit of ten with 5.2 seconds between pairs to expire the five-second cache. The router chose different routes for one pair. Its local search took 184.68 ms and the subsequent graph search took 872.83 ms. That pair was excluded from the matched-route medians. The first live retrieval after restart, including model load, took 9.16 s.

## Indexing and memory

- The initial SQLite backfill encoded 538 distinct texts for 1,663 passages from 16 documents across 12 sessions. It took 31.98 s with the model loaded. A second pass updated zero rows. Checksums of document records, passage data excluding vectors, and audit records stayed unchanged. SQLite passed its integrity check.
- An additional upload through Garage and Redis in a separate session took 23.6 s including polling, the worker's first model load, parsing, indexing and Neo4j processing. All 49 passage texts matched the original. The minimum cosine similarity between corresponding vectors exceeded 0.9999998. The graph contained 20 entities and 86 distinct co-occurrence pairs.
- The isolated CPU benchmark process reached a peak working set of 649 MiB. After use the API and worker had working sets of approximately 600 and 639 MiB respectively. Working sets include Python, libraries and shared pages.

## Evidence coverage

Both the keyword and local hybrid routes returned the same ten passages in different orders. Both included the reported eclipse depth and dayside temperature on page 3 (chunk 7), the 400 K model and thin-atmosphere alternative on page 5 (chunk 10), and the redistribution comparison on page 5 (chunk 12). The graph-enhanced route also included those passages. This one question establishes coverage and latency. It cannot establish a general improvement in retrieval accuracy.

## Live answer and verification

The live draft took 47.33 s including 46.22 s in external model generation. The verification request took 241.32 s including decomposition and retries. The external free router returned the draft model for both verification batches on all three attempts each. The app marked all six claims unverified. A test-only retry with distinct free models stopped at the provider's daily quota (HTTP 429). No alternate provider settings were saved. These timings reflect the observed service behavior and include failed independence checks.

I separately repeated claim retrieval and inspected the source passages. These findings are a manual review of the measured run. They do not change the stored verdicts.

| Claim | Evidence returned on repeat retrieval | Assessment |
| --- | --- | --- |
| Eclipse depth | Page 3, chunk 7 and page 4, chunk 8 | Both report 861 ± 99 ppm. |
| Brightness temperature | Page 3, chunk 7 | The MIRI F1500W measurement gives 503 K with upper and lower uncertainties of 26 K and 27 K. |
| Uniform redistribution | Page 5, chunk 10 | The predicted equilibrium temperature is 400 K. |
| Comparison | Page 4, chunk 9 and page 5, chunk 10 | The observed value exceeds the prediction by 103 K. The draft's chunk 10 alone omits the measured value. |
| Atmospheric interpretation | Page 6, chunk 14 | The authors disfavor a substantial atmosphere. |
| Remaining alternative | Page 5, chunk 10 | A thin atmosphere with limited heat redistribution remains compatible with the observations. |

## Repeating the measurements

1. Start the stack with local embeddings enabled and open a session with only this PDF. Check that Metrics reports 49 embedded passages.
2. For CPU-only embedding timing, call `create_embeddings` with a one-element list containing the question, then with the 49 passage texts in chunk order. Time initialization separately. The CPU-only measurements here ran with `HF_HUB_OFFLINE=1` after downloading the model.
3. For local search timing, use `_retrieve_uncached` on the same session, with `Route("hybrid_rrf", "local benchmark")`. Compare the same path with the embedding backend disabled in an isolated process. Keep the result limit at ten.
4. For live latency, time `GET /sessions/{session_id}/retrieve` with the question as `q` and `limit=10`. Compare the first request after cache expiry with an immediate repeat. Group timings by the route named in `retrieval_method`.
5. Time the draft and verification separately. They rely on external models, and may vary considerably with service availability and independent verification retries.
