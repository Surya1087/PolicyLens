"""PDF transfer with a second channel for inactive HTTP upload sessions."""
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import streamlit as st
from streamlit.components.v1 import declare_component

from config.settings import get_settings

_picker = declare_component("direct_pdf", path=str(Path(__file__).with_name("pdf_picker")))


def decode_pdf(packet, limit):
    if not isinstance(packet, bytes) or len(packet) < 3:
        raise ValueError
    size = int.from_bytes(packet[:2], "big")
    start = size + 2
    if not 1 <= size <= 1024 or not 0 < len(packet) - start <= limit:
        raise ValueError
    name = packet[2:start].decode("utf-8")
    if (not name.lower().endswith(".pdf") or any(c in name for c in "/\\")
            or not name.isprintable() or b"%PDF-" not in packet[start:start + 1024]):
        raise ValueError
    pdf = BytesIO(packet[start:])
    pdf.name = name
    return pdf


def upload(label, slot):
    state = st.session_state
    key = f"{slot}-{state.session_id}"
    direct = st.checkbox("Use alternate upload (HTTP 400)", key="method-" + key)
    widget_id = state.setdefault("picker-" + slot, uuid4().hex)
    widget_key = f"{key}-{direct}-{widget_id}"
    if direct:
        st.caption("Wait for the app to reconnect. Choose the PDF again to transfer it through the active session.")
        limit = min(get_settings().max_pdf_bytes, 25 * 1024 * 1024)
        packet = _picker(key=widget_key, limit=limit, default=None)
        file = None
        if packet is not None:
            try:
                file = decode_pdf(packet, limit)
            except ValueError:
                st.error("Invalid or incomplete PDF. Reset the upload and select a PDF within the size limit.")
    else:
        file = st.file_uploader(label, type=["pdf"], key=widget_key)
    if file is not None:
        st.text(f"Received {file.name} · {len(file.getbuffer()):,} bytes")
    if st.button("Reset upload", key="reset-" + key):
        state["picker-" + slot] = uuid4().hex
        st.rerun()
    return file
