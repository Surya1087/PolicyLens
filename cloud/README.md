# Private PolicyLens on Streamlit Community Cloud

1. Sign in at [Community Cloud](https://share.streamlit.io/) and select **Create app**. Check that your account has a private app slot available.
2. Use repository `Surya1087/PolicyLens`, branch `policylens-local-first`, main file `cloud/private_ui.py` and Python 3.12. Leave secrets empty. Community Cloud uses the requirements file beside this entry point.
3. Deploy. The repository is public, so expect a public URL that displays only a locked notice. Do not enter policy data. Under **Settings → Sharing**, choose **Only specific people can view this app**. Keep access limited to your account. Check in a signed-out window that the provider requires authentication.
4. Only after verifying access, add the following top-level line in the app's **Secrets** settings and restart.

```toml
POLICYLENS_PRIVATE_READY = "yes"
```

This flag enables the UI. It does **not** authenticate viewers or check sharing settings. Remove it and restart before changing visibility. Never put provider keys in Git. Passage search needs no provider keys.

5. Confirm the signed-out window still cannot reach uploads. In the owner session select Optima Lite, find key passages and search Pages for “cataract”. Clear the session under Privacy & AI.

## Resource limits

The first indexing operation fetches a pinned public MiniLM tokenizer and ONNX model. The process shares the encoder and serializes inference in batches of four. Each session holds separate float32 vectors and keyword indexes for the active pair. Documents above 1,000 chunks are rejected after splitting. PDF parsing can still consume substantial memory. Use small, non-sensitive examples. Session loss or a restart requires re-indexing. The server handles uploads in memory and the hosted index does not write policy manifests to disk.

The local app and command-line evaluation retain their existing PyTorch and Chroma setup. To run the optional model comparison test, set POLICYLENS_TEST_ONNX_DIR to a local MiniLM snapshot containing both the sentence-transformers files and onnx/model.onnx.

[Deployment documentation](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) · [Viewer access](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app)
