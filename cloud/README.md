# Private PolicyLens on Streamlit Community Cloud

1. Sign in at [Community Cloud](https://share.streamlit.io/) and select **Create app**. Check that your account has a private app slot available.
2. Use repository `Surya1087/PolicyLens`, branch `policylens-local-first`, main file `cloud/private_ui.py` and Python 3.12. Leave secrets empty. Community Cloud uses the requirements file beside this entry point.
3. Deploy. The repository is public, so expect a public URL that displays only a locked notice. Do not enter policy data. Under **Settings → Sharing**, choose **Only specific people can view this app**. Keep access limited to your account. Check in a signed-out window that the provider requires authentication.
4. Only after verifying access, add the following top-level line in the app's **Secrets** settings and restart.

```toml
POLICYLENS_PRIVATE_READY = "yes"
```

This flag enables the UI. It does **not** authenticate viewers or check sharing settings. Remove it and restart before changing visibility. Never put provider keys in Git. Passage search needs no provider keys.

5. Confirm the signed-out window still cannot reach uploads. In the owner session select Optima Lite, show key details and search Pages for “cataract”. Clear the session under Privacy & AI.

## Resource limits

The first indexing operation fetches a pinned public MiniLM tokenizer and ONNX model. The process shares the encoder and serializes inference in batches of four. Each session holds separate float32 vectors and keyword indexes for the active pair. Documents above 1,000 chunks are rejected after splitting. PDF parsing can still consume substantial memory. Use small, non-sensitive examples. Session loss or a restart requires re-indexing. The server handles uploads in memory and the hosted index does not write policy manifests to disk.

The local app and command-line evaluation retain their existing PyTorch and Chroma setup. To run the optional model comparison test, set POLICYLENS_TEST_ONNX_DIR to a local MiniLM snapshot containing both the sentence-transformers files and onnx/model.onnx.

[Deployment documentation](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) · [Viewer access](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app)

## Upload recovery

Choose **Change policy** to pause the previous results. Wait for the app to reconnect before uploading a file. If the uploader reports HTTP 400, choose **Use alternate upload (HTTP 400)** and reselect the PDF. This sends the file over Streamlit's connected session instead of the separate HTTP uploader. Wait for the received filename and size, then select **Use uploaded policy**. **Reset upload** creates a fresh picker. Cancelling returns to the previous policy without its old answers. Neither method can work while disconnected. A lost session may require a reload and a fresh upload.

For local browser regression testing, install Playwright and its Chromium browser in a development environment. Run the hosted entry point on localhost port 8549 with the readiness flag enabled and no provider keys. Execute `python scripts/check_uploads.py` from the repository root. The test uses the public brochure and simulates a rejected HTTP upload.

## Optional provider checks

Keep the existing readiness setting. In the private app's Streamlit Secrets settings, add GROQ_API_KEY as a top-level TOML string. GEMINI_API_KEY is optional and restricted to approved public demos. Never paste credentials into chat or commit them. After restart, choose the built-in Optima Lite sample and enable Groq under **Privacy & AI**. Choose a provider and a sample question, then run the test. Testing Gemini also requires backup consent.

Each test uses one request, without retries or automatic fallback, and checks the expected number and citation for room rent on page 9 or cataract on page 11. A successful check is limited to that particular fact. It does not certify other answers or claim eligibility. For local-only use leave consent off.
