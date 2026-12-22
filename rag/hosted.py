"""CPU MiniLM and per-session exact cosine search for the hosted UI."""
from pathlib import Path
from threading import Lock

import numpy as np

from config.constants import DEFAULT_EMBEDDING_MODEL
from .models import PolicyLensError
from .splitter import TokenBudget

REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


class MiniLM:
    """Share only immutable model assets. Serialize batches to bound peak RAM."""

    def __init__(self, directory=None):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        def asset(name):
            if directory:
                return str(Path(directory) / name)
            return hf_hub_download(DEFAULT_EMBEDDING_MODEL, name, revision=REVISION)

        self.lock = Lock()
        self.tokenizer = Tokenizer.from_file(asset("tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.enable_cpu_mem_arena = False
        self.session = ort.InferenceSession(asset("onnx/model.onnx"), options,
                                            providers=["CPUExecutionProvider"])

    def token_budget(self):
        return TokenBudget(lambda text: len(self.tokenizer.encode(text).ids), 256)

    def embed_documents(self, texts):
        result = []
        with self.lock:
            for start in range(0, len(texts), 4):
                rows = [self.tokenizer.encode(t).ids[:256] for t in texts[start:start + 4]]
                ids = np.zeros((len(rows), max(map(len, rows))), dtype=np.int64)
                mask = np.zeros_like(ids)
                for i, row in enumerate(rows):
                    ids[i, :len(row)] = row
                    mask[i, :len(row)] = 1
                hidden = self.session.run(None, dict(input_ids=ids, attention_mask=mask,
                                                     token_type_ids=np.zeros_like(ids)))[0]
                hidden *= mask[:, :, None]
                pooled = hidden.sum(axis=1)
                pooled /= np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
                result.extend(pooled.tolist())
        return result

    def embed_query(self, text):
        return self.embed_documents([text])[0]


class SessionStore:
    """Keep only the active policies. MiniLM returns unit vectors."""

    def __init__(self, embeddings):
        self.embeddings = embeddings
        self.documents = {}

    def index(self, policy):
        if not policy.chunks or any(c.policy_id != policy.policy_id for c in policy.chunks):
            raise PolicyLensError("Invalid policy chunks")
        if len(policy.chunks) > 1000:
            raise PolicyLensError("This policy exceeds the hosted limit of 1,000 passages.")
        vectors = np.asarray(self.embeddings.embed_documents([c.text for c in policy.chunks]),
                             dtype=np.float32)
        self.documents[policy.policy_id] = (policy, vectors)

    def retain(self, ids):
        self.documents = {k: v for k, v in self.documents.items() if k in ids}

    def get_policy(self, policy_id):
        if policy_id not in self.documents:
            raise PolicyLensError("Unknown policy ID")
        return self.documents[policy_id][0]

    def retrieve(self, policy_id, query, k):
        doc = self.get_policy(policy_id)
        scores = self.documents[policy_id][1] @ np.asarray(self.embeddings.embed_query(query), dtype=np.float32)
        return [doc.chunks[i] for i in np.argsort(-scores, kind="stable")[:max(0, k)]]
