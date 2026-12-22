from hashlib import sha256
from unittest.mock import Mock

import pytest

from app.agents.provider_check import SAMPLE, run_check
from app.ui.uploads import decode_pdf
from rag.models import Chunk, PolicyLensError


def packet(name, data=b"%PDF-1.7"):
    encoded = name.encode()
    return len(encoded).to_bytes(2, "big") + encoded + data


def test_alternate_preserves_filename_and_bytes():
    data = SAMPLE.read_bytes()
    file = decode_pdf(packet("demo policy.PDF", data), len(data))
    assert file.name == "demo policy.PDF" and file.getvalue() == data


@pytest.mark.parametrize("bad", [None, b"", b"\x00\x08x", packet("x.pdf", b"invalid"),
                                 packet("../policy.pdf"), packet("a.htm"), packet("big.pdf", b"%PDF-1234")])
def test_invalid_upload_never_accepted(bad):
    with pytest.raises(ValueError):
        decode_pdf(bad, 8)


def test_provider_check_blocks_untrusted_document():
    provider = Mock()
    with pytest.raises(PolicyLensError):
        run_check(Mock(), "different-policy", provider, "Room rent")
    provider.complete_json.assert_not_called()


@pytest.mark.parametrize("page,expected", [(9, True), (8, False)])
def test_provider_check_requires_supported_number_on_expected_page(page, expected):
    pid = sha256(SAMPLE.read_bytes()).hexdigest()
    text = "Room rent is limited to 1% of basic sum insured per day."
    index = Mock()
    index.retrieve.return_value = [Chunk("abc", pid, text, page, "", SAMPLE.name)]
    client = Mock()
    client.complete_json.return_value = {"items": [
        {"statement": text, "citations": [{"id": "E1", "quote": text}]}]}
    assert run_check(index, pid, client, "Room rent")[0] is expected
    client.complete_json.assert_called_once()
