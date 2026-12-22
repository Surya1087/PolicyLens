"""Community Cloud entry point. Enable only after restricting viewer access."""
import os
import sys
from pathlib import Path

import streamlit as st

root = str(Path(__file__).resolve().parents[1])
if root not in sys.path:
    sys.path.insert(0, root)
if os.getenv("POLICYLENS_PRIVATE_READY") != "yes":
    st.info("PolicyLens is locked while private access is being configured.")
    st.stop()

from app.ui.streamlit_app import main

main(hosted=True)
