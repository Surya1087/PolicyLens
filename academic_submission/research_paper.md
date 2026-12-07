# PolicyLens: A Retrieval-Augmented Prototype for Insurance Policy Comprehension and Claim Document Cross-Checking

**Draft for supervisor review — not submitted or accepted**

**Student:** [Student name]  
**Department / College:** [Department, College]  
**Supervisor:** [Supervisor name]  
**Date:** [Submission date]

## Abstract

Insurance policies and product brochures contain dense, condition-heavy language that can make it difficult for readers to locate a relevant benefit, limitation, or procedural requirement. This paper describes PolicyLens, a local-first prototype that indexes text-readable insurance PDFs and returns policy-grounded answers with physical-page evidence. The system extracts PDF text, preserves page numbers, divides pages into overlapping passages, embeds passages with a sentence-transformer model, and stores them in a policy-filtered Chroma vector database. A Groq-hosted language model is used for question answering, summaries, risk review, bill-field extraction, and constrained clause selection. Citation checks require generated citations to refer to retrieved passages and exact source text. The claim cross-check reports potentially relevant clauses but does not determine coverage or claim eligibility. The repository includes reference brochures, synthetic bills, labelled evaluation cases, and automated tests. Its validation record describes a small retrieval-only claim experiment with 10 of 10 labelled positive target clauses retrieved at six passages, alongside low measured precision under sparse labels. These results are preliminary and do not establish end-to-end answer accuracy: live Groq evaluation was blocked when no API key was configured. PolicyLens is therefore a prototype for evidence navigation, not a validated insurance decision system.

**Keywords:** retrieval-augmented generation, insurance documents, question answering, semantic retrieval, evidence-grounded systems, document processing

## 1. Introduction

Insurance documents combine benefits, exclusions, waiting periods, cost-sharing rules, deadlines, and definitions. Relevant information may be distributed across multiple pages, and brochures often omit binding terms that appear in the complete policy wording. A reader who searches only by exact keywords may also miss relevant passages that use different terminology.

Retrieval-augmented generation (RAG) addresses a related problem by retrieving external passages and supplying them to a language model when it produces an answer [1]. Dense passage retrieval and sentence embeddings provide methods for matching semantically related questions and passages [2, 3]. InsuranceQA provides a domain-specific precedent for studying insurance question answering [4]. However, a plausible generated answer is not sufficient for policy interpretation: users need to inspect the supporting document, page, and wording.

This paper presents PolicyLens, a final-year project prototype designed to help users locate and understand text in insurance documents. It emphasizes page-level provenance, constrained answer formats, source inspection, and a claim cross-check that explicitly avoids making a coverage decision. The work is an implementation and evaluation of a prototype; it does not claim a new retrieval algorithm or validated decision accuracy.

## 2. Problem statement and objectives

**Problem.** Readers may struggle to locate policy clauses relevant to a question or medical bill, while unrestricted language-model output can be unsupported, difficult to verify, or mistaken for a claim decision.

**Objectives.**

1. Ingest supported digital PDFs and retain physical page numbers through retrieval.
2. Retrieve passages relevant to a user question using local semantic embeddings and policy-filtered vector search.
3. Generate answers and summaries grounded in retrieved passages, with source evidence available for inspection.
4. Extract selected bill fields only when supported by page-specific evidence.
5. Present potentially relevant policy clauses without deciding whether a claim is covered, payable, approved, or eligible.
6. Evaluate retrieval and application behavior with labelled examples and report unavailable measurements as unmeasured rather than as successful results.

## 3. Related work

Lewis et al. introduced a RAG architecture that combines parametric generation with retrieved non-parametric knowledge [1]. PolicyLens follows this retrieve-then-generate pattern, but uses a document collection provided by the user rather than a general knowledge index. Dense Passage Retrieval studies dual-encoder retrieval for open-domain question answering [2]. Sentence-BERT provides sentence embeddings suitable for semantic similarity search [3]. These works motivate PolicyLens's embedding-based retrieval but do not validate its performance on insurance contracts.

InsuranceQA frames insurance-domain answer selection as a research task [4]. Its task is relevant to the application domain, while PolicyLens additionally ingests user-selected PDF documents and returns page-linked excerpts. BM25 is a classical lexical ranking method [5]; it is relevant as a potential complement to semantic retrieval, but the restored baseline implementation described in this paper uses Chroma vector retrieval and does **not** claim a BM25 or hybrid-ranking component. RAGAS describes automated evaluation measures for RAG systems [6], and the repository's evaluation design uses RAGAS for live agent output when provider access is available. The project validation record states that those live runs were blocked without a Groq key.

## 4. System design and implementation

### 4.1 Document ingestion and passage construction

The application is implemented in Python with a Streamlit interface. The loader uses pypdf to extract text from digital PDFs, applies input-size and page-count bounds, rejects encrypted or textless documents, and assigns physical page numbers. The splitter processes each page independently so a passage does not cross a page boundary. Its configured defaults are 1,000 characters per chunk and 180 characters of overlap. Each chunk retains a document identifier, page number, source filename, and best-effort section label.

Scanned-image OCR is not implemented. Brochures may not contain the complete contract; absence of a passage from a brochure is not evidence that a term is absent from the policy.

### 4.2 Retrieval

Passages are embedded with `sentence-transformers/all-MiniLM-L6-v2` and stored in a persistent local Chroma collection. A query is embedded with the same model and searches are filtered by policy identifier. A curated clinical synonym expansion can append related medical terminology to selected query types. The system returns up to six passages by default. In this restored version, retrieval is vector-based; BM25 fusion and a cross-encoder reranker are not included.

### 4.3 Language-model tasks and evidence validation

For AI analysis, the application calls Groq using the configured model (`llama-3.3-70b-versatile` by default). Tasks include policy Q&A, executive summaries, risk explanations, bill-field extraction, and clause-topic selection. Prompts request structured JSON. Pydantic models enforce expected output shapes. For generated fact statements, citations are checked against retrieved chunk IDs and normalized exact quote text; unsupported statements or numeric claims inconsistent with quoted evidence are removed.

These checks establish that a quoted string appears in a retrieved passage, not that every generated paraphrase is logically entailed by that passage. The interface therefore displays the source text for human review.

### 4.4 Claim document cross-check

For a bill, the system extracts a limited set of fields—procedure or diagnosis, treatment date, amount, currency, hospital, and explicitly stated network type—along with page and quote evidence. It uses the procedure or diagnosis to retrieve policy passages and asks the model to select from predefined clause topics. The application renders potentially relevant clauses from validated quotations. The result status remains `not_assessed`; no payout estimate or coverage decision is generated. The intended use is document navigation, not adjudication.

## 5. Evaluation method

The repository defines 15 agent tasks—10 Q&A, two summary, and three risk cases—over ten text-readable reference PDFs. It also provides 12 synthetic medical-bill fixtures with human-curated labels. The repository's `docs/evaluation.md` distinguishes retrieval-only claim evaluation, which supplies the labelled bill description, from full evaluation, which includes model-based field extraction and clause citation.

The validation record available in the repository reports a retrieval-only run with 12 cases. For the ten positive cases with labelled target clauses, the record reports 10/10 target passages retrieved at six returned chunks, macro recall of 1.00, and macro precision of 0.1667. Two insufficient-evidence cases have no target clause and are excluded from those means. The same record notes an earlier run recovered nine of ten targets. These figures are reported from the repository validation document; the corresponding CSV/raw-run files were not present in the checkout used to prepare this draft. They must be reproduced and archived before being presented as independently verified experimental results.

The validation document states that agent evaluation produced 15 blocked rows and full claim evaluation produced 12 blocked rows because no `GROQ_API_KEY` was configured. Accordingly, no live RAGAS answer-quality score, model-extracted bill-field accuracy, or generated-citation score is claimed here.

The current checkout's automated test run completed with **48 passed and 1 skipped**. This measures software checks, not answer quality or clinical/legal validity.

## 6. Results and discussion

The available repository record suggests that the retrieval configuration can locate the single labelled target clause in the small positive retrieval-only set. The reported low precision is expected to require further investigation: each positive case labels one target passage, while other potentially useful passages may be unlabelled. It must not be interpreted as a complete relevance judgment or as claim accuracy.

No evidence currently supports a claim that PolicyLens generates correct insurance explanations end to end. Live model evaluation was blocked, and the project documents explicitly distinguish this blocked state from a zero score or a successful result. The application should be presented as a prototype with tested software behavior and preliminary retrieval results, not as a validated insurer tool.

## 7. Limitations and ethical considerations

1. **Small evaluation set:** The labelled cases are development-time examples, not a representative sample of insurers, policies, or users.
2. **Brochure scope:** Product brochures may omit binding contract terms; source retrieval cannot establish a full-policy conclusion.
3. **No live generation results in the available record:** Groq-backed answer and claim metrics were blocked by missing credentials.
4. **Citation is not entailment:** Exact quote validation cannot prove semantic correctness of a paraphrase.
5. **PDF extraction:** Tables and multi-column layouts may be extracted in an incorrect order; OCR is absent.
6. **Privacy:** Selected policy or bill text is sent to Groq when a user requests AI analysis. Users should avoid uploading real personal/health information unless they have reviewed applicable privacy and provider terms.
7. **No decision authority:** The tool is not an insurer, legal service, or medical adviser and cannot determine coverage, claim eligibility, or payment.

## 8. Future work

Future work should first reproduce the retrieval evaluation and archive raw outputs. A larger, independently reviewed dataset should label multiple relevant and non-relevant clauses per query. Live answer evaluation should be run only with authorized provider access and report failures, blocked cases, and uncertainty. Retrieval extensions such as lexical BM25 fusion should be added only as an explicit versioned experiment with an ablation against the current vector baseline. Usability testing should determine whether page citations and warnings help readers find clauses without encouraging them to treat the prototype as a coverage decision.

## 9. Conclusion

PolicyLens is a document-grounded prototype for navigating insurance policy PDFs. It combines page-preserving PDF extraction, local semantic embeddings, policy-filtered vector retrieval, Groq-based structured generation, quote validation, and a constrained bill-to-policy cross-check. Its design prioritizes evidence inspection and avoids claim decisions. The available retrieval results are preliminary, and end-to-end language-model quality remains unmeasured in the documented validation because provider access was blocked. Further reproducible evaluation and supervisor review are required before academic submission or real-world use.

## References

[1] P. Lewis et al., “Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks,” *NeurIPS*, 2020. arXiv:2005.11401.  
[2] V. Karpukhin et al., “Dense Passage Retrieval for Open-Domain Question Answering,” *EMNLP*, 2020. arXiv:2004.04906.  
[3] N. Reimers and I. Gurevych, “Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks,” *EMNLP-IJCNLP*, 2019. arXiv:1908.10084.  
[4] M. Feng et al., “Applying Deep Learning to Answer Selection: A Study and an Open Task,” *IEEE ASRU*, 2015. arXiv:1508.01585.  
[5] S. Robertson and H. Zaragoza, “The Probabilistic Relevance Framework: BM25 and Beyond,” *Foundations and Trends in Information Retrieval*, 3(4), 333–389, 2009. DOI: 10.1561/1500000019.  
[6] S. Es et al., “RAGAS: Automated Evaluation of Retrieval Augmented Generation,” arXiv:2309.15217, 2023.

See `references.md` for records and full-text links. Verify all metadata against the live source records before submission.
