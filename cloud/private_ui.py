"""Community Cloud entry point. Enable only after restricting viewer access."""
import os
import sys
from pathlib import Path

import streamlit as st

root = str(Path(__file__).resolve().parents[1])
if root not in sys.path:
    sys.path.insert(0, root)
st.info("PolicyLens is offline for migration.")
if os.getenv("POLICYLENS_PRIVATE_READY") == "yes" and os.getenv("GROQ_API_KEY"):
    st.caption("Waiting for private access.")
st.stop()
