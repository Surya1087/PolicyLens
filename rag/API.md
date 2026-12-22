# RAG API

`rag.rag_pipeline.RAGPipeline` is the public entry point:

```python
pipeline = RAGPipeline(persist_directory=None)
policy = pipeline.ingest(pdf_bytes_or_path_or_binary_file, filename=None)
chunks = pipeline.retrieve(policy.policy_id, "Is renal dialysis covered?", k=6)
same_policy = pipeline.get_policy(policy.policy_id)
```

- `persist_directory=None` uses `<Settings.data_dir>/chroma`. Chroma telemetry is disabled.
- `ingest(...) -> PolicyDocument` uses a SHA-256 content ID and is safe to repeat.
- `retrieve(policy_id, query, k=6) -> list[Chunk]` always filters by `policy_id`.
- `get_policy(policy_id) -> PolicyDocument` reloads durable metadata without an LLM.
- `load_pdf(source, filename=None) -> list[Page]`; use `load_pdf_details` for scan warnings and source bytes.
- Page numbers are 1-based physical PDF pages. Empty pages remain in `PolicyDocument.pages`, but make no chunks.
- `SentenceTransformerEmbeddings` loads `all-MiniLM-L6-v2` only on first use and supports injected models/factories.

All domain objects are dataclasses and can be serialized with `dataclasses.asdict`.

## Retrieval modes

Use `pipeline.retrieve(policy_id, query, k=6, mode="hybrid")`. Without an explicit
k the pipeline uses Settings.retrieval_k (default 6). Existing agent-specific
budgets still apply. All modes expand configured clinical synonyms.

- `dense` returns the original Chroma cosine ranking.
- `bm25` searches the indexed policy manifest without embedding the query.
  Initial ingestion still requires embeddings. Unmatched words produce no hits.
- `hybrid` (default) combines up to 2k candidates from each ranking. Each chunk
  receives 1/(4 + dense rank) plus 0.7/(4 + BM25 rank), using one-based ranks
  and zero for absence. Ties preserve insertion order, with dense candidates
  first. For k of two or more, each nonempty ranking retains its top hit,
  replacing the lowest non-lead result if needed. Scores are ranking
  heuristics, not probabilities of coverage.

The BM25 index uses k1=1.5 and b=0.75. It preserves percentages, decimal
numbers and section identifiers, and removes digit grouping commas. Each
pipeline caches two policy indexes in memory. Re-ingesting a policy through
that pipeline invalidates its entry. No additional database or API is used.

## Embedding-aware ingestion

RAGPipeline.ingest validates the PDF before loading the encoder. With the default
SentenceTransformerEmbeddings provider it uses the loaded model's tokenizer and
max_seq_length. Counts include special tokens and disable truncation. Existing
character size and overlap settings still apply. Oversized passages are split
again inside their physical page near clause or word boundaries. Each new
substring is checked independently, including overlap. The overlap is an upper
bound and can shrink for short pieces. Providers exposing only encode or
embed_documents retain character splitting. Direct split_pages callers can
supply a TokenBudget(count, limit).

Re-index existing PDFs once to apply the new boundaries. Content-based policy
IDs stay the same, but passage ordinals and IDs can change. Existing indexes
are not rewritten on read. Keep exported source text with earlier reports.

Interactive generation uses short request-local excerpt identifiers. The app
maps them back to persistent IDs before checking quotes, comparing policy
labels or rendering results. The separate batched ambiguity evaluator keeps
its original candidate and passage identifiers. Prompt size limits are still
character and passage limits. The embedding token budget is specific to the
embedding model and does not predict hosted generation costs.
