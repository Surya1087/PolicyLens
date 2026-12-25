# PolicyLens

**Read an insurance policy in plain language and check each answer against the PDF.**

[Open the Streamlit app](https://policylens-nhjd3xrtzoaubqwhytngcf.streamlit.app/) · [Download the latest source](https://github.com/Surya1087/PolicyLens/archive/refs/heads/main.zip) · [Sample documents](data/README.md)

PolicyLens helps you find limits, waiting periods and exclusions in insurance documents. You can compare two policies, look up a clause by page, or match a medical bill to relevant policy wording. The app shows its sources so you can check the details yourself.

The website runs in a browser and may require viewer access. The full source is on **main**. You can run the app on your own computer without an AI provider key.

## Try it with a sample

1. Select **Optima Lite · Health** and click **Use selected brochure**. No personal documents are needed.
2. In **Ask**, select **Room rent** and submit the question. The sample lists a daily limit of **1% of the basic sum insured** on PDF page 9.
3. Open **Pages** and select page 9 to inspect the wording. Search for `cataract` to find a treatment restriction on page 11.
4. In **Bill check**, select `health_cataract.pdf` and click **Check Claim**. Compare the extracted procedure with the cited policy clauses.

**Example calculation:** For a hypothetical basic sum insured of ₹5,00,000, a daily limit of 1% works out to ₹5,000. The brochure lists options. Your schedule identifies the amount you selected.

## What you can do

| Tab | What it shows |
| --- | --- |
| **Overview** | Key amounts, policy terms and practical explanations. With AI enabled, generate a broader summary backed by quotations. |
| **Ask** | A focused answer to a question, relevant conditions and page references. Expand the original wording to check the source. |
| **Risks** | Limits, waiting periods and wording that deserves attention. The app separates explicit terms from questions to ask your insurer. |
| **Bill check** | Labelled fields from a digital bill or treatment report, relevant clauses and optional timing relative to a policy start date you supply. |
| **Compare** | Two different documents side by side, with separate evidence for each policy. |
| **Pages** | A searchable page reader with formatted text, original extracted text and optional AI explanations for a selected page. |

Use **Download readable report** on a supported result to save an HTML report. Open it in a browser to print or save as PDF. Keep reports containing personal information private.

## Run locally

Use 64-bit Python 3.11 for the full desktop setup. If you downloaded the ZIP, extract it and open a terminal in the folder containing `requirements.txt`. Otherwise clone the repository:

```bash
git clone https://github.com/Surya1087/PolicyLens.git
cd PolicyLens
```

**macOS or Linux**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Install and start** in the activated environment:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app/ui/streamlit_app.py
```

Open [localhost:8501](http://localhost:8501). The first indexing run downloads the MiniLM search model and requires internet access. Allow time for that download before opening another document.

## Reading modes and privacy

| Mode | How it works |
| --- | --- |
| **Local reading** | Searches the document and extracts recognized terms using rules. No generation API key is required. On the hosted website, the Streamlit server processes the PDF. |
| **Groq explanations** | With consent, sends selected policy passages and the question to Groq. Bill checks can also include the procedure or diagnosis and elapsed days. Explaining a page sends text from that page. |
| **Gemini demo backup** | Optional fallback for eligible bundled examples when Groq is unavailable. Uploads and user-supplied dates are excluded. Only use non-sensitive demo questions. |

For optional AI explanations, copy [.env_example](.env_example) to `.env`, set `GROQ_API_KEY`, restart the app and enable Groq under **Privacy & AI**. The default model is `openai/gpt-oss-120b`. To enable demo backup, also configure `GEMINI_API_KEY` and opt in separately. Provider quotas and terms apply. Never commit credentials.

- **Desktop:** The app stores session indexes under `.local_data/` by default. Clearing the screen leaves disk indexes in place. Stop the app before removing any indexes you no longer need.
- **Hosted:** The app holds document indexes in server session memory. A restart or disconnected session can require a fresh upload. See the [private deployment guide](cloud/README.md) for access controls and Python 3.12 setup.
- **Sensitive documents:** Prefer running on your own computer with provider options disabled. Use the bundled examples for demonstrations.

## How answers are built

1. **Read and split.** pypdf extracts text by physical PDF page. Each passage retains its document identity and page number.
2. **Find evidence.** BM25 matches exact terms. MiniLM embeddings find similar meanings. Weighted reciprocal rank fusion combines the two result lists within the selected policy.
3. **Explain.** The app combines recognized schedule fields with retrieved clauses. Optional generation requests structured statements with source IDs and quotations.
4. **Validate.** The app checks quotations and quantities against the supplied passages. Unsupported statements can be omitted. Local reading remains available when a provider fails or hits a limit.

The desktop runtime uses PyTorch and Chroma. The hosted runtime uses ONNX Runtime and an in-memory index. Both serve the same Streamlit interface.

## Project structure

| Directory | Responsibility |
| --- | --- |
| [app/ui](app/ui) | Streamlit screens, PDF uploads, page reader and HTML reports |
| [app/agents](app/agents) | Question answering, summaries, risk review, bill checks, comparisons and evidence validation |
| [rag](rag) | PDF extraction, chunking, embeddings, indexing and retrieval |
| [llm](llm) and [prompts](prompts) | Provider clients and instructions for structured responses |
| [config](config) and [cloud](cloud) | Runtime settings and hosted entry point |
| [data](data) | 11 reference brochures, 12 synthetic medical bills and evaluation labels |
| [tests](tests) and [evaluation](evaluation) | Regression tests and retrieval and answer evaluation |

## Testing and evaluation

Run these from the repository root with the local environment activated:

```bash
python -m pytest -q
python -m evaluation.compare_retrieval
python -m evaluation.claim_evaluator --mode retrieval-only --output evaluation/results/claim-retrieval
```

The retrieval comparison measures how often labelled evidence appears in the top six results for keyword, semantic and hybrid search. Retrieval-only bill evaluation uses reference bill fields. It does not measure the accuracy of extracting a new bill or deciding a claim.

Optional end-to-end evaluations use provider credentials and can consume quota:

```bash
python -m evaluation.evaluator --mode agent --output evaluation/results/agent
python -m evaluation.claim_evaluator --mode full --output evaluation/results/claim-full
```

See the [evaluation guide](docs/evaluation.md) for methodology and [data provenance](data/README.md) for document sources. Third-party brochures belong to their issuers. The medical bills are fictional.

## Limitations and troubleshooting

- Use text-readable PDFs up to 25 MB and 500 pages. Additional extracted-text and hosted index limits apply. Scanned pages need OCR before upload.
- If an upload returns HTTP 400, wait for the connection to recover, choose **Use alternate upload (HTTP 400)** and select the PDF again.
- If an answer is incomplete, search **Pages** for the term and inspect the surrounding wording. Page numbers count from the first PDF page and can differ from printed numbers.
- A brochure can list multiple options. A schedule may omit exclusions or claim deadlines. Check the complete policy, endorsements and schedule together.

PolicyLens is a reading aid. It cannot determine claim eligibility, approve or reject claims, or guarantee reimbursement. Confirm important decisions with the insurer.
