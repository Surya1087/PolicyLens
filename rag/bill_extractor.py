from __future__ import annotations

from datetime import date, datetime
import math
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from llm import GroqClient
from prompts.prompt import BILL_SYSTEM, BILL_TASK
from rag.models import Page, PolicyLensError

MAX_BILL_PAGES = 40
MAX_BILL_CHARS = 120_000
MAX_PAGE_CHARS = 12_000


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    page: int = Field(ge=1)
    quote: str = Field(min_length=1, max_length=500)


class TextField(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    value: str | None
    evidence: Evidence | None


class DateField(TextField):
    pass


class AmountField(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    value: float | None = Field(default=None, ge=0)
    evidence: Evidence | None


class CurrencyField(TextField):
    pass


class NetworkField(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    value: Literal["in_network", "out_of_network"] | None
    evidence: Evidence | None


class BillExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    procedure_or_diagnosis: TextField
    treatment_date: DateField
    amount: AmountField
    currency: CurrencyField
    hospital: TextField
    network_type: NetworkField


class BillExtractor:
    def __init__(self, llm=None):
        self.llm = llm if llm is not None else GroqClient()
        self.last_warnings: list[str] = []

    def extract(self, source: Any, filename: str | None = None) -> dict:
        pages, warnings = _load_pages(source, filename)
        self.last_warnings = list(warnings)
        if not pages or not any(page.text.strip() for page in pages):
            raise PolicyLensError("No readable text was extracted from the bill.")
        if len(pages) > MAX_BILL_PAGES:
            raise PolicyLensError(f"Bill exceeds the {MAX_BILL_PAGES}-page processing limit.")
        total_chars = sum(len(page.text) for page in pages)
        if total_chars > MAX_BILL_CHARS or any(len(page.text) > MAX_PAGE_CHARS for page in pages):
            raise PolicyLensError("Bill text exceeds the bounded extraction limit.")
        payload = "\n\n".join(f'<bill_page number="{p.page}">\n{p.text}\n</bill_page>' for p in pages)
        raw = self.llm.complete_json(BILL_SYSTEM, BILL_TASK + "\n" + payload, BillExtraction.model_json_schema())
        try:
            extraction = BillExtraction.model_validate(raw)
        except ValidationError as exc:
            raise PolicyLensError("Bill extraction did not match the required structure.") from exc
        page_map = {page.page: page.text for page in pages}
        result: dict[str, dict] = {}
        for name, field in extraction.model_dump().items():
            value, evidence = field["value"], field["evidence"]
            if value is None or not _valid_field(name, value, evidence, page_map):
                result[name] = {"value": None, "page": None, "evidence": None}
            else:
                result[name] = {"value": value, "page": evidence["page"], "evidence": evidence["quote"]}
        result["_warnings"] = list(warnings)
        return result


def _valid_field(name: str, value: Any, evidence: dict | None, pages: dict[int, str]) -> bool:
    if not evidence or evidence["page"] not in pages:
        return False
    quote = evidence["quote"]
    if _norm(quote) not in _norm(pages[evidence["page"]]):
        return False
    if name in {"procedure_or_diagnosis", "hospital"}:
        return bool(str(value).strip()) and _norm(str(value)) in _norm(quote)
    if name == "currency":
        currency = str(value).strip().upper()
        return bool(re.fullmatch(r"[A-Z]{3}", currency)) and currency.casefold() in quote.casefold()
    if name == "treatment_date":
        try:
            parsed = date.fromisoformat(str(value))
        except ValueError:
            return False
        candidates = _dates_in(quote)
        return parsed in candidates
    if name == "amount":
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value < 0:
            return False
        amounts = list(MONEY.finditer(quote))
        return len(amounts) == 1 and float(amounts[0]["number"].replace(",", "")) == value
    if name == "network_type":
        normalized = _norm(quote).replace("-", " ")
        if re.search(r"\b(not|no|never|unknown|unconfirmed)\b", normalized):
            return False
        if value == "in_network" and re.search(r"\b(non network|out of network)\b", normalized):
            return False
        signals = {
            "in_network": ("in network", "network hospital", "cashless network"),
            "out_of_network": ("out of network", "non network", "non-network"),
        }
        return any(signal in normalized for signal in signals[str(value)])
    return False


def _dates_in(text: str) -> set[date]:
    found: set[date] = set()
    for year, month, day in re.findall(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b", text):
        try:
            found.add(date(int(year), int(month), int(day)))
        except ValueError:
            pass
    for day, month, year in re.findall(r"\b(\d{1,2})[-/](\d{1,2})[-/](\d{4})\b", text):
        try:
            found.add(date(int(year), int(month), int(day)))
        except ValueError:
            pass
    for token in re.findall(r"\b(?:\d{1,2}[- ](?:[A-Za-z]{3,9})[- ]\d{4}|(?:[A-Za-z]{3,9}) \d{1,2},? \d{4})\b", text):
        for format_string in ("%d-%b-%Y", "%d-%B-%Y", "%d %b %Y", "%d %B %Y", "%b %d, %Y", "%B %d, %Y", "%b %d %Y", "%B %d %Y"):
            try:
                found.add(datetime.strptime(token, format_string).date())
                break
            except ValueError:
                continue
    return found


def _load_pages(source: Any, filename: str | None) -> tuple[list[Page], list[str]]:
    """Delegate all parsing to rag.loader and retain its scan warnings."""
    from rag import loader

    if hasattr(loader, "load_pdf_details"):
        loaded = loader.load_pdf_details(source, filename=filename)
        return list(loaded.pages), list(loaded.warnings)
    if not hasattr(loader, "load_pdf"):
        raise PolicyLensError("rag.loader does not expose a supported PDF loading API.")
    pages = loader.load_pdf(source, filename=filename)
    return list(pages), []


def _norm(text: str) -> str:
    return " ".join(text.split()).casefold()


MONEY = re.compile(
    r"(?<!\w)(?:(?:amount|total|amount due|grand total)\s*[:=]\s*(?:(?:INR|USD|EUR|GBP|₹|\$)\s*)?"
    r"|(?:INR|USD|EUR|GBP|₹|\$)\s*)"
    r"(?P<number>(?:\d{1,3}(?:,\d{2})*,\d{3}|\d+)(?:\.\d{1,2})?)(?![\w,./%\-])",
    re.I,
)

LABELS = {
    "procedure_or_diagnosis": ("procedure", "diagnosis", "description", "treatment"),
    "hospital": ("provider", "hospital", "facility"),
    "treatment_date": ("service date", "treatment date", "date of service"),
    "amount": ("amount", "total", "grand total", "amount due"),
    "network_type": ("network", "network status", "network type"),
}


def extract_local(source):
    """Accept a single labelled line per field. Never guess across multiple services."""
    pages, warnings = _load_pages(source, None)
    if len(pages) > MAX_BILL_PAGES or sum(len(p.text) for p in pages) > MAX_BILL_CHARS or any(
        len(p.text) > MAX_PAGE_CHARS for p in pages
    ):
        raise PolicyLensError("Bill exceeds the local extraction limits.")
    lines = {key: [] for key in LABELS}
    for page in pages:
        for line in page.text.splitlines():
            label, sep, value = line.partition(":")
            for key, aliases in LABELS.items():
                if sep and _norm(label) in aliases:
                    lines[key].append((page.page, line.strip(), value.strip()))
    result = {key: dict(value=None, page=None, evidence=None) for key in BillExtraction.model_fields}
    for key, matches in lines.items():
        if len(matches) != 1:
            if matches:
                warnings.append(f"Multiple entries for {key}. Review the original bill.")
            continue
        number, quote, value = matches[0]
        if not value or len(quote) > 500:
            continue
        if key == "amount":
            match = MONEY.fullmatch(quote)
            if not match:
                continue
            currency = re.search(r"\b(INR|USD|GBP|EUR)\b", quote, re.I)
            if currency:
                result["currency"] = dict(value=currency[0].upper(), page=number, evidence=quote)
            value = float(match["number"].replace(",", ""))
        elif key == "treatment_date":
            try:
                value = date.fromisoformat(value).isoformat()
            except ValueError:
                continue
        elif key == "network_type":
            value = {"in network": "in_network", "out of network": "out_of_network",
                     "non network": "out_of_network"}.get(_norm(value).replace("-", " "))
            if not value:
                continue
        if _valid_field(key, value, dict(page=number, quote=quote), {number: quote}):
            result[key] = dict(value=value, page=number, evidence=quote)
    result["_warnings"] = list(warnings)
    return result
