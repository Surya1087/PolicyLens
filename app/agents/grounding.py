"""Conservative local checks. They do not prove entailment or decide coverage."""
from __future__ import annotations

import re
from decimal import Decimal


def normalize(text: str) -> str:
    return " ".join(text.casefold().split())


_CURRENCY = {"₹": "inr", "rs": "inr", "rupee": "inr", "rupees": "inr",
             "€": "eur", "£": "gbp", "percent": "%", "per cent": "%"}
_QUANTITY = re.compile(
    r"(?P<currency>₹|\$|€|£|\b(?:inr|usd|eur|gbp|rs\.?))?\s*"
    r"(?P<number>\d+(?:,\d+)*(?:\.\d+)?)"
    r"(?:\s*[-–]?\s*(?P<scale>lakhs?|lacs?|crores?|million|thousand)\b)?"
    r"(?:\s*[-–]?\s*(?P<unit>%|(?:per cent|percent|days?|months?|years?|weeks?|hours?|rupees?|inr|usd|eur|gbp)\b))?"
    r"(?:\s*(?:per\s+|/\s*)(?P<period>day|year|month|claim|visit|hospitalization|admission)\b)?"
)


def quantities(text):
    for match in _QUANTITY.finditer(normalize(text)):
        currency = (match["currency"] or "").rstrip(".")
        unit = match["unit"] or ""
        if unit in ("rupees", "rupee", "inr", "usd", "eur", "gbp") and not currency:
            currency, unit = unit, ""
        scale = (match["scale"] or "").rstrip("s").replace("lac", "lakh")
        yield (Decimal(match["number"].replace(",", "")),
               _CURRENCY.get(currency, currency), scale,
               _CURRENCY.get(unit, unit.rstrip("s")), match["period"])


_NEGATION = re.compile(r"\b(?:no|not|never|without|non|doesn't|isn't|aren't|won't)\s+(?:be\s+)?$")
_CONDITION = re.compile(r"\b(?:only|except|unless|subject to|provided that|after|if|up to|at most|at least)\b")
_VERDICT = re.compile(
    r"\b(?:your|this|the|my)\s+(?:claim|bill|treatment|procedure)\b[^.;!?]{0,48}"
    r"\b(?:approved|accepted|denied|rejected|payable|eligible|admissible|covered|reimbursed|paid)\b"
    r"|\b(?:you (?:are|qualify|will receive)|insurer (?:will|must|shall)|we will)\b[^.;!?]{0,32}"
    r"\b(?:eligible|covered|pay|reimburse|approve|reject|receive|reimbursement|payment)\b"
    r"|\bclaim (?:approved|denied|rejected|accepted)\b"
)


def quote_supported(quote: str, source: str) -> bool:
    """Reject partial words, clipped numbers and immediately omitted qualifiers."""
    needle, text = normalize(quote), normalize(source)
    if not needle or not re.search(r"\w", needle):
        return False
    for m in re.finditer(re.escape(needle), text):
        before, after = text[:m.start()], text[m.end():]
        if before and before[-1].isalnum() and needle[0].isalnum():
            continue
        if after and after[0].isalnum() and needle[-1].isalnum():
            continue
        if needle[0].isdigit() and re.search(r"\d[,.]$", before):
            continue
        if needle[-1].isdigit() and re.match(r"[,.]\d|\s*%", after):
            continue
        if re.search(r"\b(?:non|not)[-‑]$", before):
            continue
        if _NEGATION.search(before) or _CONDITION.match(after.lstrip(" ,")):
            continue
        if re.search(r"\b(?:up to|at least|at most|minimum|maximum|not an?)\s+$", before):
            continue
        return True
    return False


def _polarity(text):
    text = re.sub(r"\bnot excluded\b", "included", text)
    negative = re.search(r"\b(?:excluded|excludes?|not (?:be )?(?:covered|included|payable)|does not cover|no coverage)\b", text)
    if negative:
        return "negative"
    if re.search(r"\b(?:covered|included|payable|covers|includes)\b", text):
        return "positive"
    return None


def conflict(statement: str, quotes: list[str]) -> str | None:
    """Return a user-facing reason to withhold a generated statement."""
    text = normalize(statement)
    evidence = [normalize(q) for q in quotes]
    if _VERDICT.search(text):
        return "A possible claim decision was withheld."
    supported = {value for quote in evidence for value in quantities(quote)}
    if set(quantities(text)) - supported:
        return "A number, currency, unit or payment frequency could not be verified."
    for pair in (("at least", "up to"), ("at least", "at most"),
                 ("minimum", "maximum"), ("before", "after")):
        stated = {term for term in pair if term in text}
        cited = {term for term in pair if any(term in q for q in evidence)}
        if stated and cited and not stated.issubset(cited):
            return "The direction of a limit or time condition could not be verified."
    polarity = _polarity(text)
    if polarity:
        matches = [q for q in evidence if _polarity(q) == polarity]
        if not matches:
            return "The cited wording did not support the coverage statement."
        if all(re.search(r"\b(?:may|might|could|can)\b", q) for q in matches) and not re.search(
            r"\b(?:may|might|could|can)\b", text
        ):
            return "An uncertain benefit was presented as definite."
        if all(_CONDITION.search(q) for q in matches) and not _CONDITION.search(text):
            return "A coverage condition was omitted."
        for subject in ("dental", "vision", "cataract", "maternity", "dialysis", "ambulance", "surgery"):
            if subject in text and not any(subject in q for q in matches):
                return "The cited passage did not confirm the named service."
    for term in ("waiting period", "deductible", "co-payment", "copay", "sub-limit"):
        if term in text:
            absent = re.compile(r"\b(?:no|without|zero|waived)\s+(?:a\s+)?" + term + r"|" + term + r" (?:is waived|does not apply)")
            if bool(absent.search(text)) != any(absent.search(q) for q in evidence):
                return "A restriction or waiver could not be verified."
    return None


_TOPIC_SIGNALS = {
    "waiting_period": r"\b(?:waiting|wait|moratorium|initial exclusion|months?|years?)\b",
    "cost_limit": r"₹|\$|\b(?:inr|usd|rs|limit|cap|maximum|sum insured|up to|sub-?limit)\b",
    "deductible_or_copay": r"\b(?:deductibles?|co[- ]?pay(?:ments?)?|excess|cost sharing)\b",
    "network_requirement": r"\b(?:network|empanelled|cashless|preferred provider)\b",
    "exclusion": r"\b(?:exclu\w+|except|not (?:covered|payable|included)|no cover)\b",
    "documentation": r"\b(?:documents?|records?|receipts?|reports?|certificates?|invoices?|proof|bills?)\b",
    "timing_requirement": r"\b(?:within|before|after|prior|days?|hours?|deadline|notice|notify)\b",
    "definition": r"\b(?:means?|defined|definition|refers to)\b",
    "other_limitation": r"\b(?:limit\w*|only|unless|subject to|conditions?|restrictions?|must|shall)\b",
}


def clause_supported(topic: str, quote: str, source: str) -> bool:
    text = normalize(quote)
    return (quote_supported(quote, source) and not _VERDICT.search(text)
            and bool(re.search(_TOPIC_SIGNALS[topic], text)))


def comparison_supported(statement: str, by_policy: dict[str, list[str]]) -> bool:
    """Check each explicitly labelled side against only that policy's quotes."""
    if not all(by_policy.get(label) for label in ("A", "B")):
        return False
    labels = list(re.finditer(r"\b(?:policy|plan|document)\s+([AB])\b", statement, re.I))
    if not labels:
        return not any(quantities(statement))
    if any(quantities(statement[:labels[0].start()])):
        return False
    for index, label in enumerate(labels):
        end = labels[index + 1].start() if index + 1 < len(labels) else len(statement)
        if conflict(statement[label.end():end], by_policy[label[1].upper()]):
            return False
    return True
