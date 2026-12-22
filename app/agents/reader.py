"""Conservative, page-cited reading aids for use without a generation provider."""
import re
import unicodedata
from dataclasses import dataclass


@dataclass(frozen=True)
class Detail:
    topic: str
    answer: str
    page: int
    quote: str


# Only whole schedule rows are accepted. Do not turn examples in prose into limits.
MONEY = r"(?:Rs\.?|INR|₹)\s*([\d,]+(?:\.\d+)?)(?:\s*/-)?"
COVER_ROW = r"(?:basic |base )?(floater )?sum insured\s*:\s*" + MONEY
ROWS = [
    ("Basic cover", COVER_ROW,
     lambda m: "₹" + m[2] + (" shared by the covered family members." if m[1] else " in basic cover.")),
    ("Policy type", r"policy type\s*:\s*(?:family )?floater",
     lambda m: "Family floater. Covered members share the basic limit."),
    ("Deductible", r"(?:optional cover\s*\(deductible\)\s*:\s*no\s+)?deductible\s*:\s*" + MONEY,
     lambda m: "The listed deductible is ₹" + m[1] + ". Other out-of-pocket costs may still apply."),
    ("Bonus", r"bonus\s*:\s*" + MONEY, lambda m: "The listed bonus is ₹" + m[1] + "."),
    ("Premium", r"(?:annual |total )?premium(?: amount)?\s*:\s*" + MONEY,
     lambda m: "The listed premium is ₹" + m[1] + "."),
    ("Waiting period", r"waiting period\s*(?:is|:)\s*(\d+ (?:days?|months?|years?))\.?",
     lambda m: "The listed waiting period is " + m[1] + "."),
    ("Room rent", r"room rent(?: limit)?\s*:\s*(?:up to )?" + MONEY + r" per day",
     lambda m: "The daily room rent limit is ₹" + m[1] + "."),
    ("Room rent", r"room rent[°*]?\s*:\s*up to (\d+(?:\.\d+)?)% of (?:BSI|base sum insured) per day",
     lambda m: "Daily room rent is limited to " + m[1] + "% of the basic sum insured."),
    ("Basic cover", r"basic sum insured \(BSI\)\s+([\d.]+L(?:\s*\|\s*[\d.]+L)+)",
     lambda m: "Options shown are " + m[1].replace("L", " lakh").replace("|", "or") + ". Check your schedule for your amount."),
]
RULES = [
    ("Payment frequency", r"premium payment frequency\s*:\s*(annual|monthly|quarterly|half[- ]yearly)\b",
     lambda m: "Premiums are paid " + {"annual": "once a year", "monthly": "monthly", "quarterly": "every three months"}.get(m[1].lower(), "twice a year") + "."),
    ("Waiting period", r"\bpre[- ]existing diseases/\s*conditions will be covered after a waiting period of (\d+ (?:years?|months?))\b",
     lambda m: "The listed wait for pre-existing conditions is " + m[1] + "."),
    ("Waiting period", r"\b(\d+ years?) exclusion for certain diseases like ([\w ,\-]+?),? etc\.",
     lambda m: "The document lists a " + m[1].split()[0] + "-year exclusion for conditions including " + m[2].rstrip(",") + "."),
    ("Waiting period", r"\bany treatment within the first (\d+ days) of cover except any accidental injury\b",
     lambda m: "The first " + m[1] + " have a treatment restriction with an exception for accidental injury."),
]
TOPICS = {
    "Room rent": r"room (?:rent|limit|charges?)",
    "Deductible": r"deductible",
    "Payment frequency": r"payment frequency|frequency|how often",
    "Premium": r"premium",
    "Bonus": r"bonus",
    "Policy type": r"floater|policy type|type of policy",
    "Basic cover": r"sum insured|basic cover|coverage amount|my coverage|total coverage|how much (?:is my |am i )?cover|insurance amount",
    "Waiting period": r"waiting period|wait\b|pre[- ]existing|how long (?:do i )?have to wait",
}
# A phrase locates wording for review. It does not prove a restriction applies.
RISKS = [
    ("Premium payment", r"dishonou?r(?:ed)?|dishonou?r of (?:the )?cheque|cheque.{0,60}returned unpaid",
     "If a premium payment fails, cover may be affected. Confirm that the insurer received the payment and that the policy is active."),
    ("Claim deadlines", r"(?:notif[yi]|intimat|submit|inform|report).{0,90}within \d+ (?:working )?(?:hours?|days?)",
     "A deadline can affect how a claim is handled. Confirm when the clock starts and keep proof of when you sent the notice or documents."),
    ("Your share of costs", r"co[- ]?pay(?:ment)?s?",
     "A co-payment means you pay part of an eligible bill. Look for the percentage and any exceptions for your hospital or treatment."),
    ("Treatment limits", r"sub[- ]?limits?",
     "A treatment can have a smaller limit than the overall cover. Compare the hospital estimate with the limit for that treatment."),
    ("Exclusions", r"not (?:be )?covered|excluded from cover|permanent exclusions?|shall not be liable",
     "An exclusion can put a particular expense outside the policy. Check the exact situation described and any exceptions before relying on cover."),
    ("Waiting periods", r"waiting periods?",
     "Some treatments have a separate start date. Confirm which waiting period applies and whether previous continuous cover counts."),
    ("Hospital charges", r"(?:reasonable|usual) and customary",
     "The insurer may compare the bill with typical local charges. Ask which rates it uses and how you can document a higher charge."),
    ("Medical evidence", r"medically necessary|medical necessity",
     "The insurer may need a medical reason for treatment. Ask what records or doctor’s notes are needed."),
    ("Insurer discretion", r"discretion",
     "This wording leaves a decision to someone. Ask who decides, what criteria they use and whether you can request a review."),
    ("Conditions", r"subject to",
     "The words after this phrase explain what else must be checked. Ask whether the listed conditions apply to your plan."),
]


def details(pages):
    seen = set()
    for page in pages:
        text = unicodedata.normalize("NFKC", page.text)
        for line in text.splitlines():
            line = " ".join(line.split())
            for topic, pattern, explain in ROWS:
                match = re.fullmatch(pattern, line, re.I)
                if match and (topic, line) not in seen:
                    seen.add((topic, line))
                    yield Detail(topic, explain(match), page.page, line)
        flat = " ".join(text.split())
        for topic, pattern, explain in RULES:
            for match in re.finditer(pattern, flat, re.I):
                if (topic, match[0]) not in seen:
                    seen.add((topic, match[0]))
                    yield Detail(topic, explain(match), page.page, match[0])


def focused(query, items):
    """Match a named benefit and keep any condition in the question as a constraint."""
    query = " ".join(query.casefold().split())
    query = re.sub(r"phacoemulsification(?: with intraocular lens)?", "cataract", query)
    topics = {name for name, pattern in TOPICS.items() if re.search(pattern, query)}
    if "Room rent" in topics and " and " not in query:
        topics.discard("Basic cover")
    if "Payment frequency" in topics and " and " not in query:
        topics.discard("Premium")
    if "Basic cover" in topics and "floater" in query:
        topics.discard("Policy type")
    if re.search(r"cataract|hernia|joint replacement|exclusion", query):
        topics.add("Waiting period")
    if not topics:
        return []
    ignore = set("""
        what how much many the my for me i is are a an there this that do does have can you tell
        please show in of on under to and or it with which apply applies insurance policy plan
        amount total basic coverage cover covered limit maximum period periods listed exclusions
        treatment surgery benefits paid pay often long details about give per day family type
        waiting wait floater conditions condition disease diseases will be get any
    """.split())
    for topic in topics:
        for phrase in re.findall(TOPICS[topic], query):
            ignore.update(phrase.split())
    terms = set(re.findall(r"[a-z]+", query)) - ignore
    if re.search(r"pre[- ]existing", query):
        terms.add("existing")
    matches = []
    for d in items:
        if d.topic not in topics:
            continue
        quote = d.quote.lower()
        if "exclusion" in query and "exclusion" not in quote:
            continue
        if not all(re.search(r"\b" + t + r"s?\b", quote) for t in terms):
            continue
        # A named procedure needs only its own duration, not the entire example list.
        if "exclusion for certain diseases" in quote:
            name = next((n for n in ("cataract", "hernia", "joint replacement") if n in query), None)
            if name:
                d = Detail(d.topic, f"The document lists a {quote.split()[0]}-year exclusion for {name}.",
                           d.page, d.quote)
        matches.append(d)
    return list({(d.topic, d.answer): d for d in matches}.values())


def related(query, sources):
    """Only show a short literal match, never infer a decision from similarity."""
    skip = set("what when where which who how does this that there have with about policy insurance under from will covered cover need submit listed apply treatment surgery much please tell period periods".split())
    terms = {w for w in re.findall(r"[a-z]{3,}", query.lower()) if w not in skip}
    candidates = []
    for source in sources:
        for line in source["text"].splitlines():
            line = " ".join(line.split())
            if not 12 <= len(line) <= 210 or re.search(r"@|entered by|approved by|signatory", line, re.I):
                continue
            score = sum(bool(re.search(r"\b" + t.removesuffix("s") + r"s?\b", line, re.I)) for t in terms)
            if score and score == len(terms):
                candidates.append((score, Detail("Related wording", "I found related wording, but couldn't verify a direct answer.", source["page"], line)))
    return [max(candidates, key=lambda c: c[0])[1]] if candidates else []


def review(items, pages):
    """Keep precise terms separate from prompts for the reader, even without AI."""
    terms = [d for d in items if d.topic in {"Room rent", "Waiting period", "Deductible"}
             and not re.search(r"₹0+(?:\.0+)?\.", d.answer)]
    prompts = []
    seen = {d.quote.casefold() for d in terms}
    covered = {"Waiting periods"} if any(d.topic == "Waiting period" for d in terms) else set()
    for page in pages:
        # Join wrapped clauses, keeping the next heading or schedule row separate.
        text = unicodedata.normalize("NFKC", page.text)
        text = re.sub(r"(?<![.!?])\n[ \t]*(?=[a-z]|\d+ (?:hours?|days?|months?|years?)\b)", " ", text)
        for line in text.splitlines():
            for clause in re.split(r"(?<=[.!?])\s+", " ".join(line.split())):
                if not 16 <= len(clause) <= 350 or "@" in clause or clause.casefold() in seen:
                    continue
                if "subject to the policy terms" in clause.casefold():
                    continue
                for topic, pattern, advice in RISKS:
                    if topic in covered:
                        continue
                    if re.search(r"\b(?:" + pattern + r")\b", clause, re.I):
                        prompts.append(Detail(topic, advice, page.page, clause))
                        covered.add(topic)
                        seen.add(clause.casefold())
                        break
    return terms, prompts


# A definition locates a concept. It doesn't establish that a benefit applies.
GUIDE = [
    ("Basic cover", r"sum (?:insured|assured)", "Check the schedule for the amount selected for this policy."),
    ("Room rent", r"room rent", "Check how much the policy allows for a hospital room each day."),
    ("Waiting period", r"waiting periods?", "Some benefits may start later. Check which treatments have a delay."),
    ("Deductible", r"deductibles?", "Check how much you must pay before the insurer contributes."),
    ("Exclusions", r"exclusions?|not covered", "Look here for situations where the insurer may decline payment."),
    ("Claim documents", r"documents required|claim documents|documents to be submitted", "Check the paperwork needed to make a claim."),
    ("Vehicle value", r"insured['’]?s declared value|insured declared value", "Check the vehicle value used for a theft or total loss claim."),
    ("Premium", r"premium", "Check the cost of the policy and when payment is due."),
    ("Claim process", r"claim procedure|claims? process|claim intimation", "Check when and how to notify the insurer about a loss."),
    ("Cancellation", r"cancellation", "Check the notice period and whether you can get a refund."),
]


def overview(items, pages):
    """Use a short reading guide when the PDF has no recognised schedule."""
    if items:
        return items
    found = []
    for topic, pattern, explanation in GUIDE:
        for page in pages:
            match = re.search(r"\b(?:" + pattern + r")\b", page.text, re.I)
            if match:
                found.append(Detail(topic, explanation, page.page, match[0]))
                break
        if len(found) == 4:
            break
    return found


def cited_detail(row, facts):
    def normalize(value):
        return re.sub(r"\s+", "", value.casefold()).replace("/-", "")

    pattern = re.escape(normalize(row.quote)) + r"(?![\d,]|\.\d)"
    return any(re.search(pattern, normalize(c["quote"])) for f in facts for c in f["citations"])


def extra_details(items, facts):
    """Supplement a generated overview only with independently matched schedule rows."""
    seen = set()
    for row in items:
        key = (row.topic, row.answer)
        if key in seen or cited_detail(row, facts):
            continue
        seen.add(key)
        yield row


def rupees(amount):
    digits = str(amount)
    groups = [digits[-3:]]
    digits = digits[:-3]
    while digits:
        groups.insert(0, digits[-2:])
        digits = digits[:-2]
    return "₹" + ",".join(groups)


def reading_notes(rows):
    """Separate educational examples from quoted facts. Skip ambiguous amounts."""
    topics = {row.topic for row in rows}
    covers = {row.quote for row in rows if row.topic == "Basic cover"}
    if len(covers) == 1:
        match = re.fullmatch(COVER_ROW, next(iter(covers)), re.I)
        if match and match[1]:
            yield "How family cover works", (
                "Everyone listed under the floater draws from one shared amount. "
                "A payment for one member can reduce what remains for the others."
            )
            digits = match[2].replace(",", "")
            if digits.isascii() and digits.isdigit() and 5 <= len(digits) <= 12:
                total = int(digits)
                paid = total * 2 // 5
                if paid:
                    yield "Example only", (
                        f"If the full {rupees(total)} were available and the insurer paid "
                        f"{rupees(paid)} for one member, {rupees(total - paid)} would remain "
                        "for everyone together, assuming no other claims or extra cover. "
                        "Check your current balance with the insurer."
                    )
        elif match:
            yield "Understanding the amount", (
                "This is the starting limit. Check whether it applies per person or across the family "
                "and whether previous claims have reduced the available amount."
            )
        else:
            yield "Choosing the right figure", (
                "The brochure lists possible cover amounts. Look for the sum insured on your own "
                "policy schedule to see which option was selected."
            )
    if "Room rent" in topics:
        yield "Before booking a room", (
            "Compare the hospital’s daily room charge with the daily limit. Ask whether a higher room "
            "category would also affect how much the insurer pays for other hospital charges."
        )
        rates = {r.answer for r in rows if r.topic == "Room rent"}
        if rates == {"Daily room rent is limited to 1% of the basic sum insured."}:
            yield "Example only", (
                "With a hypothetical basic cover of ₹5,00,000, 1% works out to ₹5,000 a day. "
                "A ₹6,000 room would be ₹1,000 above that daily limit."
            )
    if "Waiting period" in topics:
        yield "Checking a treatment date", (
            "Find the waiting period for the specific treatment and confirm when it starts. "
            "Ask whether earlier continuous coverage counts towards that wait."
        )
    if "Deductible" in topics:
        yield "What you may pay", (
            "A deductible is the amount you pay before the insurer starts contributing. "
            "Check whether it applies to each claim or across the policy year."
        )
