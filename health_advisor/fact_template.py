"""Closed, Python-owned facts and safe template rendering for the ask path.

The model is allowed to choose words and placeholder locations only.  This
module publishes facts from the current call's result ledger, keeps the
ordinary ledger's ``(metric, period, field)`` or attachment table identity in
every key, and interpolates the already-published presentation string without
reformatting it.
"""
from __future__ import annotations

import copy
import json
import math
import re
from datetime import date, timedelta
from urllib.parse import quote, unquote

from . import claim_contract as _CLAIM_CONTRACT
from . import deepdive_verify as _verify
from . import metrics
from . import normalize
from . import subjective as _subjective
from .numeric_tokens import normalise_model_prose


_KEY_SEPARATOR = "|"
_KEY_PART_RE = re.compile(r"^(metric|period|field)=(.*)$")
_ATTACHMENT_KEY_PART_RE = re.compile(r"^(table|column|row|trend)=(.*)$")
_WORKOUT_KEY_PART_RE = re.compile(r"^(workout|field)=(.*)$")
_PLACEHOLDER_RE = re.compile(r"\{([^{}]+)\}")
_ADVICE_PREFIX = "advice:"
_CITE_PREFIX = "cite:"
_COLD_START_FIELDS = frozenset({
    "status_text", "starts_on_day", "day_now", "starts_on_date", "status",
})
_COLD_START_REFUSAL_STATUSES = frozenset({
    "establishing_baseline", "insufficient_history", "insufficient_data",
    "partial", "nothing_moved",
})
_COLD_START_PATH_RE = re.compile(
    r"^\$\.result\.([^.]+)\.cold_start\.([^\.]+)$"
)


def _advice_metric_names(facts: dict[str, dict] | None) -> list[str]:
    """Return metric spellings that an advice slot must not smuggle through."""
    names = set(normalize.known_metrics())
    for key in (facts or {}):
        parsed = parse_fact_key(key)
        if parsed is not None:
            names.add(parsed[0])
    return sorted(names, key=len, reverse=True)


def _advice_violation(content: str, facts: dict[str, dict] | None) -> str:
    """Reject advice text that turns the coaching exemption into a data claim.

    The test is whether the span ASSERTS something about the user's data, not
    whether it says "your". This is #69's rule applied to advice spans, and it
    is the same rule for the same reason: a claim is a subject plus a
    predicate, not a pronoun and not a noun.

    The previous rule refused any span containing ``\byour\b``. Measured
    through ``scan_template`` on a six-admit/five-refuse oracle
    (health_advisor#483), that rule scored 3/6 and 3/5 and was wrong in both
    directions at once. It refused "Ease back your mileage for 1 week and see
    if the ache settles." -- advice is naturally second-person, and this is
    the kind of sentence a coach exists to produce -- while admitting "You ran
    30 miles last week.", an unverified claim about the user's data with no
    "your" in it, which is precisely what the exemption must not carry.
    ``conversational_assertion`` scores 6/6 and 5/5 on the same oracle.

    Live consequence of the old rule: a general question about foot pain was
    withheld after five model calls and 70.5 s, with both attempts refused as
    "advice slot references the user's own data" (health_advisor#483).
    """
    return conversational_assertion(content, facts)


# --- Number words (#49) -------------------------------------------------------
#
# A digit outside a placeholder is refused, so a model told twice that digits
# are forbidden has one obvious evasion: spell the figure. "You ran twelve
# miles" and "fifty-two beats per minute" carry exactly the claim "12" and
# "52" would, and nothing grounds them. This closed, Python-owned list gives
# the spelled forms the digit treatment, in prose outside slots only.
#
# What is deliberately NOT in it, and why:
#   * "one" alone. It is a pronoun far more often than a count ("one of the
#     best", "the one you asked about", "no one"). It counts only when a unit
#     or count noun follows it ("one mile", "one more run").
#   * "first" and "second". "First," opens sentences and "second" is a unit
#     and a rank; both are overwhelmingly non-quantitative. "third" onwards
#     carry a count or a date ("your third run", "on the twelfth").
#   * "once", "a couple", "a few", "several". Vague quantifiers state no
#     figure a reader could check.
#   * "half" alone ("half-marathon" is an event, "the second half of the
#     week" a window). It counts in "and a half" and "half a/an <noun>".
# Known metric spellings are removed before the scan, as the shared numeric
# tokenizer's contract requires of callers with a closed name vocabulary:
# "six minute walk test distance" names a metric, it does not state a six.
_CARDINAL_WORDS = (
    "zero", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen", "twenty", "thirty", "forty",
    "fifty", "sixty", "seventy", "eighty", "ninety", "hundred", "hundreds",
    "thousand", "thousands", "million", "dozen", "dozens", "twice", "thrice",
)
_ORDINAL_WORDS = (
    "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth",
    "tenth", "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth",
    "sixteenth", "seventeenth", "eighteenth", "nineteenth", "twentieth",
    "thirtieth", "fortieth", "fiftieth", "sixtieth", "seventieth",
    "eightieth", "ninetieth", "hundredth", "thousandth",
)
_COUNT_NOUNS = (
    r"(?:mile|kilometer|kilometre|km|minute|min|hour|hr|second|sec|day|"
    r"night|week|month|year|run|jog|walk|ride|session|workout|rep|set|lap|"
    r"step|beat|bpm|pound|lb|kilogram|kg|percent|point|time)s?"
)
_NUMBER_WORD_RE = re.compile(
    r"(?<![\w-])(?:"
    + "|".join(sorted(_CARDINAL_WORDS + _ORDINAL_WORDS, key=len,
                      reverse=True))
    + r")(?![\w])"
    r"|(?<![\w-])one\s+(?:(?:more|extra|full|whole|single|hard|easy|long|"
    r"short|quick|rest|last)\s+)?" + _COUNT_NOUNS + r"(?![\w])"
    r"|\band\s+a\s+half\b|(?<![\w-])half\s+an?\s+[a-z]+",
    re.IGNORECASE)
_ZERO_IN_RE = re.compile(r"\bzero\s+in\b", re.IGNORECASE)


def _metric_spelling_patterns(facts: dict[str, dict] | None) -> list[str]:
    """Regex spellings of every metric name, ``_`` matching space or hyphen."""
    return [re.escape(metric).replace(r"_", r"(?:[_ -]+)")
            for metric in _advice_metric_names(facts)]


def number_words(text: str, facts: dict[str, dict] | None = None) -> list[str]:
    """Return the spelled-number spans in *text*, in order (#49).

    Callers pass prose with placeholders already removed. Public so the
    repair prompt can name the offending spans, exactly as it does digits.
    """
    scan = text or ""
    for words in _metric_spelling_patterns(facts):
        scan = re.sub(r"(?<![\w])" + words + r"(?![\w])", " ", scan,
                      flags=re.IGNORECASE)
    scan = _ZERO_IN_RE.sub(" ", scan)
    return [match.group(0) for match in _NUMBER_WORD_RE.finditer(scan)]


# --- Conversational assertions (#69 item 3) -------------------------------------
#
# A conversational reply (no ledger, no tool call, allowlisted message) is
# exempt from numeric verification because it states nothing about the vault.
# The rule that enforced that used to refuse any canonical metric spelling.
# Measured on the deployed shape (#69, 36 samples) it refused 7 replies and
# all 7 were capability menus ("ask me about sleep, heart rate, training
# load"), while "You ran twelve miles on Saturday." passed because it named no
# canonical spelling. Naming a metric is not the risk; asserting a fact about
# the user's data is. A claim needs a subject and a predicate, so this rule
# refuses the three shapes a claim about the user takes:
#
#   1. The user's data is the SUBJECT of a statement: "your", a metric
#      spelling, a data noun ("sleep", "training") or a recent-time reference
#      ("last night", "this week"), then up to five words with no punctuation,
#      then a stative, change or reporting verb ("is", "has", "looks",
#      "dropped", "improving"). "Your sleep was better" is refused; "ask me
#      about your sleep, heart rate or runs" is admitted, because the comma
#      ends the phrase before any verb arrives: the metric is a topic on
#      offer, not a subject.
#   2. The user is the subject of a past, perfect, habitual or progressive
#      verb: "you ran", "you've been running", "you usually", "you're
#      recovering". "You're welcome", "would you like" and "if you want" are
#      admitted; a conditional or wh- lead ("if you slept badly", "what you
#      decided") states a hypothetical, not a fact. A progressive aimed at a
#      goal ("a goal you're working toward") is an intention and is admitted.
#   3. Praise for a recorded result: "great job", "well done", "personal
#      best", "new record". Congratulation presupposes the result happened.
#
# Shapes 1 and 2 are read one CLAUSE at a time (split at . ! ? ; : , brackets,
# line breaks and dashes), and a clause that OPENS with how/what/whether/if/
# when/which/why/where is an indirect question or a hypothetical and is
# skipped: "- How your recent training load is trending" and "what would you
# like to know — how your training's been going" offer a topic. Measured
# 2026-09-22 on the live battery: all four replies still refused after the
# first version of this rule were capability menus, three of them this shape.
# The lead must open the clause (after and/or/but), or follow a base-form
# verb of looking or helping (see _CAPABILITY_QUESTION_RE); "I noticed how
# your sleep improved" is still refused. A second live round (n=72) left
# four menus refused on exactly those two gaps plus "your data whenever you
# are", which is why subordinators also open a clause. Quoted example questions and sentences ending in "?" are NOT
# exempt: neither fired on the recorded set, and "Did you know your resting
# heart rate dropped?" is a claim in question form.
#
# Digits and number words stay refused unconditionally, through
# ``scan_template`` and ``number_words``, before any of this runs. This is a
# closed pattern list and it fails open on shapes it does not name ("You run
# more on weekends"); the bias is toward refusing, because a refused greeting
# costs a fallback card and a fabricated claim costs the user's trust. It is
# used on the conversational path ONLY: ledger-backed narration asserts facts by design, through
# placeholders, and is governed by ``scan_template`` alone.
_ASSERT_VERBS = (
    r"(?:is|was|are|were|has|have|had|looks?|looked|looking|seems?|seemed|"
    r"appears?|appeared|remains?|remained|stays?|stayed|improved|improves|"
    r"improving|dropped|drops|dropping|rose|rises|rising|fell|falls|falling|"
    r"increased|increasing|decreased|decreasing|declined|declining|climbed|"
    r"climbing|dipped|spiked|jumped|trended|trending|went\s+(?:up|down)|"
    r"came\s+(?:up|down|in)|shows?|showed|suggests?|suggested|indicates?|"
    r"indicated|averaged|peaked|hit|reached|topped|got|gets|getting)"
)
_DATA_NOUNS = (
    r"sleep|recovery|training|readiness|fitness|progress|pace|mileage|"
    r"volume|hrv|last\s+night|yesterday|today|this\s+(?:week|morning|month)"
)
_HYPOTHETICAL_LEADS = frozenset({
    "if", "when", "whenever", "whether", "what", "whatever", "unless", "once",
    "how",
})
_NOT_PAST = r"(?!(?:need|feed|seed|speed|proceed|exceed|succeed)\b)"
_USER_ACTION_RE = re.compile(
    r"(?:\b(?P<lead>[a-z]+)\s+)?\byou(?:"
    # perfect: you've been / you have logged / you had run
    r"(?:['’]ve|\s+have|\s+had|['’]d)\s+(?:been|done|gone|got|gotten|had|"
    r"made|run|slept|hit|set|kept|" + _NOT_PAST + r"[a-z]{2,}ed)"
    # simple past or habitual, with an optional frequency/stance adverb
    r"|\s+(?:(?:usually|often|always|typically|generally|consistently|"
    r"regularly|rarely|never|clearly|really|just|also|definitely)\s+)?"
    r"(?:ran|slept|hit|did|were|was|went|got|rode|swam|beat|made|took|kept|"
    r"felt|held|lost|won|tend|seem|" + _NOT_PAST + r"[a-z]{2,}ed)"
    # progressive or state: you're recovering / you are on track
    r"|(?:['’]re|\s+are)\s+(?:(?:really|clearly|definitely|still|now)\s+)?"
    # An -ing verb aimed at a goal ("a goal you're working toward", "what
    # you're training for") states an intention, not a measurement.
    r"(?:[a-z]+ing(?![\w])(?!\s+(?:toward|towards|for|to|at|on)\b)|"
    r"on\s+track|ahead|behind|in\s+(?:good|great|solid)\s+shape|"
    r"recovered|fitter|faster|stronger)"
    r")(?![\w])",
    re.IGNORECASE)
_CLAUSE_SPLIT_RE = re.compile(r"[.!?;:,()\n\u2014\u2013]+|\s-\s")
_CLAUSE_MARKUP_RE = re.compile(r"^[\s*#>\"'\u201c\u201d\u2022-]+")
# A subordinator with its own subject opens a new clause: "your data
# whenever you are" is not "your data ... are". It must be followed by
# you/I/we, so "your sleep when traveling was worse" is still one clause.
# "as" is left out: "as good as" and "as of" are not subordinators.
_SUBORDINATOR_SPLIT_RE = re.compile(
    r"\s+(?=(?:whenever|when|because|while|until|once|since|although|"
    r"though)\s+(?:you|i|we)\b)", re.IGNORECASE)
_LEADING_CONJUNCTION_RE = re.compile(r"^(?:(?:and|or|but|so|plus)\s+)+",
                                     re.IGNORECASE)
# An indirect question offered as a capability: a BASE-FORM verb of looking
# or helping, then how/what/whether/which ("I could check how your training
# has been going", "want to check in on how training's been going"). Only
# the words before the wh-word are then read. Base forms only, so "I checked
# how your sleep has been" is not an offer; and no "see"/"notice"/"show"/
# "tell": "I noticed how your sleep improved" is an observation, and "I can
# show you how your sleep improved" presupposes the improvement.
_CAPABILITY_QUESTION_RE = re.compile(
    r"\b(?:check|look|explore|review|dig|find|understand|help|compare|"
    r"track|know|ask)\b[^.?!]*?"
    r"\b(?P<wh>how|what|whether|which)\b", re.IGNORECASE)
_INDIRECT_QUESTION_LEADS = frozenset({
    "how", "what", "whether", "if", "when", "whenever", "which", "why",
    "where", "whatever", "unless",
})
_PRAISE_RE = re.compile(
    r"\b(?:(?:great|good|nice|awesome|amazing|excellent)\s+job|well\s+done|"
    r"congrat\w*|personal\s+(?:best|record)|new\s+(?:best|record|pb|pr))\b",
    re.IGNORECASE)


def _data_subject_re(facts: dict[str, dict] | None) -> re.Pattern:
    heads = "|".join(["your", _DATA_NOUNS] + _metric_spelling_patterns(facts))
    return re.compile(
        r"(?<![\w])(?:" + heads + r")(?![\w])"
        r"(?:\s+\w[\w-]*){0,5}?"
        r"(?:\s+" + _ASSERT_VERBS + r"|['’]s\s+(?:been|looking|trending|"
        r"improving|dropping|getting|up|down))(?![\w])",
        re.IGNORECASE)


def conversational_assertion(text: str,
                             facts: dict[str, dict] | None = None) -> str:
    """Return why *text* asserts something about the user's data, or ``""``.

    The three refused shapes and the reasoning are in the comment block above
    ``_ASSERT_VERBS``. In short: a metric named as a topic on offer is
    admitted; the user or the user's data as the subject of a statement is
    refused.
    """
    text = (text if isinstance(text, str) else "").replace("\u2019", "'")
    subject_re = _data_subject_re(facts)
    clauses = [part for chunk in _CLAUSE_SPLIT_RE.split(text)
               for part in _SUBORDINATOR_SPLIT_RE.split(chunk)]
    for clause in clauses:
        clause = _LEADING_CONJUNCTION_RE.sub(
            "", _CLAUSE_MARKUP_RE.sub("", clause))
        first = re.match(r"[a-z]+", clause, re.IGNORECASE)
        if first and first.group(0).lower() in _INDIRECT_QUESTION_LEADS:
            continue
        offer = _CAPABILITY_QUESTION_RE.search(clause)
        if offer:
            clause = clause[:offer.start("wh")]
        if subject_re.search(clause):
            return ("conversational answer makes the user data the subject "
                    "of a statement")
        for match in _USER_ACTION_RE.finditer(clause):
            if (match.group("lead") or "").lower() not in _HYPOTHETICAL_LEADS:
                return "conversational answer states something the user did"
    if _PRAISE_RE.search(text):
        return "conversational answer praises a recorded result"
    return ""


def _period_token(period) -> str:
    if isinstance(period, str):
        return "s:" + period
    return "j:" + json.dumps(period, sort_keys=True, separators=(",", ":"),
                               ensure_ascii=False, default=str)


def _period_from_token(token: str):
    if token.startswith("s:"):
        return token[2:]
    if token.startswith("j:"):
        try:
            return json.loads(token[2:])
        except (TypeError, ValueError, json.JSONDecodeError):
            return None
    return None


def _period_identity(period) -> str:
    """Canonical identity used to compare period objects without guessing."""
    return _period_token(period)


_PERIOD_DAY_RE = re.compile(r"\d{4}-\d{2}-\d{2}\Z")
_MONTH_ABBREVIATIONS = (
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
)
_MONTH_NAMES = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)


def _period_date(value: object) -> date | None:
    """Parse only the ISO day spelling accepted as a period component."""
    if not isinstance(value, str) or not _PERIOD_DAY_RE.fullmatch(value):
        return None
    try:
        parsed = date.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.isoformat() == value else None


def _short_period_day(value: date) -> str:
    weekdays = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
    return f"{weekdays[value.weekday()]} {_MONTH_ABBREVIATIONS[value.month - 1]} {value.day}"


def _full_period_day(value: date) -> str:
    return f"{_MONTH_NAMES[value.month - 1]} {value.day}"


# A span this long (inclusive days) forces the year onto both endpoints even
# when they share a calendar year, so a multi-year block can never collide
# with a same-year one of similar length.
_LONG_SPAN_DAYS = 300


def _short_period_day_with_year(value: date) -> str:
    weekdays = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
    return (f"{weekdays[value.weekday()]} "
            f"{_MONTH_ABBREVIATIONS[value.month - 1]} {value.day} {value.year}")


def _range_endpoint_texts(start: date, end: date) -> tuple[str, str]:
    """Render two endpoints, adding the year to both when it is needed to
    keep the label from reading as a single day or from hiding a decade."""
    span_days = (end - start).days
    if start.year != end.year or span_days > _LONG_SPAN_DAYS:
        return _short_period_day_with_year(start), _short_period_day_with_year(end)
    return _short_period_day(start), _short_period_day(end)


def _date_range_period_label(start: date, end: date) -> str | None:
    """Name a validated inclusive range without inferring its metric."""
    if end < start:
        return None
    if end == start:
        # One day is a day, not "from Mon Aug 31 to Mon Aug 31": the range
        # form read as "on from Mon Aug 31 to Mon Aug 31" in live answers
        # (health_advisor#558, class C).
        return _short_period_day(start)
    if end - start == timedelta(days=6):
        return f"the week of {_full_period_day(start)}"
    start_text, end_text = _range_endpoint_texts(start, end)
    return f"from {start_text} to {end_text}"


def _period_starts_label(starts: list[date], row_end: date | None = None) -> str | None:
    """Name a run of regularly-spaced bucket starts by its real span.

    Never says ``last`` — the function has no notion of "now", only the
    spacing between the starts it was given, so naming a recency claim would
    be unfounded. Two different spans of the same cadence and count always
    render different text, because the span's own endpoints are in the label.

    ``row_end`` overrides the trailing week's end (``starts[-1] + 6``) when
    the caller has found the block's own ``weeks`` row for that start already
    clamped to a partial trailing week (#77 last edge) -- otherwise a block
    whose last week is short is labelled past the data it actually covers.
    """
    if len(starts) < 2:
        return None
    steps = [(right - left).days for left, right in zip(starts, starts[1:])]
    if all(step == 7 for step in steps):
        span_end = row_end if row_end is not None else starts[-1] + timedelta(days=6)
        start_text, end_text = _range_endpoint_texts(starts[0], span_end)
        return f"the {len(starts)} weeks from {start_text} to {end_text}"
    if all(step == 1 for step in steps):
        span_end = starts[-1]
        start_text, end_text = _range_endpoint_texts(starts[0], span_end)
        return f"the {len(starts)} days from {start_text} to {end_text}"
    return None


def _period_label(period, row_end: date | None = None) -> str | None:
    """Return a human label only for period shapes with explicit date meaning.

    Weekly block periods carry their bucket starts, so their count and cadence
    can be named directly by the span they actually cover (for example, ``the
    4 weeks from Mon Dec 2 to Sun Dec 29``) rather than by an unfounded
    recency claim like "the last 4 weeks" — the function has no notion of
    "now", only the spacing between the starts it was given. Other shapes are
    labelled from their explicit day or inclusive date range. Unknown or
    malformed shapes return ``None`` rather than turning arbitrary structure
    into a guessed date.

    ``row_end`` (see ``_period_starts_label``) is only meaningful for the
    ``period_starts`` dict shape below; it is ignored for every other shape.
    """
    if isinstance(period, str):
        day = _period_date(period)
        if day is not None:
            return _short_period_day(day)
        match = re.fullmatch(
            r"(\d{4}-\d{2}-\d{2}):(\d{4}-\d{2}-\d{2})", period)
        if not match:
            return None
        start, end = (_period_date(match.group(index)) for index in (1, 2))
        if start is None or end is None:
            return None
        return _date_range_period_label(start, end)

    if isinstance(period, dict):
        starts_raw = period.get("period_starts")
        if starts_raw is not None:
            if not isinstance(starts_raw, list) or not starts_raw:
                return None
            starts = [_period_date(value) for value in starts_raw]
            if any(value is None for value in starts):
                return None
            starts = [value for value in starts if value is not None]
            if len(starts) > 1:
                return _period_starts_label(starts, row_end=row_end)

        start = _period_date(period.get("start"))
        end = _period_date(period.get("end"))
        if start is None or end is None:
            return None
        return _date_range_period_label(start, end)

    if isinstance(period, (list, tuple)) and period:
        starts = [_period_date(value) for value in period]
        if any(value is None for value in starts):
            return None
        starts = [value for value in starts if value is not None]
        return _period_starts_label(starts)
    return None


def _block_row_end_overrides(ledger: list[dict]) -> dict[tuple[str, str], date]:
    """Find each block node's own trailing-week row end (#77 last edge).

    A block node (see ``mcp_server._impact_block_comparison``'s ``block()``)
    publishes ``period`` as bucket *starts* only -- ``period_starts[-1]`` is a
    start, not the block's real end -- beside a ``weeks`` list whose rows are
    already clamped to the days present, so the last row can be a partial
    week. Walking the raw ledger (rather than the flattened facts) is what
    lets this see both siblings on the *same* node at once; the flattened
    entries used elsewhere only carry the period, never the node it came from.
    """
    overrides: dict[tuple[str, str], date] = {}

    def walk(node: object) -> None:
        if isinstance(node, dict):
            period = node.get("period")
            weeks = node.get("weeks")
            starts = period.get("period_starts") if isinstance(period, dict) else None
            if (isinstance(starts, list) and starts
                    and isinstance(weeks, list) and weeks
                    and isinstance(weeks[-1], dict)
                    and node.get("metric") is not None):
                last_start = starts[-1]
                row_period = weeks[-1].get("period")
                if (isinstance(row_period, str) and ":" in row_period
                        and row_period.split(":", 1)[0] == str(last_start)):
                    row_end = _period_date(row_period.split(":", 1)[1])
                    if row_end is not None:
                        overrides[(str(node["metric"]),
                                   _period_identity(period))] = row_end
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    for record in ledger:
        if isinstance(record, dict) and not record.get("result_elided"):
            walk(record.get("result"))
    return overrides


def _add_period_label_facts(
        facts: dict[str, dict],
        row_end_overrides: dict[tuple[str, str], date] | None = None) -> None:
    """Add one Python-owned label leaf for each closed metric/period pair."""
    seen: set[tuple[str, str]] = set()
    for fact in list(facts.values()):
        metric = fact.get("metric")
        period = fact.get("period")
        if _CLAIM_CONTRACT.is_metricless_metric(metric) or period is None:
            continue
        identity = (str(metric), _period_identity(period))
        if identity in seen:
            continue
        seen.add(identity)
        row_end = (row_end_overrides or {}).get(identity)
        label = _period_label(period, row_end=row_end)
        if label is None:
            continue
        key = fact_key(metric, period, "period_label")
        if key in facts:
            continue
        facts[key] = {
            "key": key,
            "metric": metric,
            "period": copy.deepcopy(period),
            "field": "period_label",
            "value": label,
            "unit": None,
            "display": label,
            "source": {"sequence": (fact.get("source") or {}).get("sequence"),
                        "period": copy.deepcopy(period)},
        }


def fact_key(metric: str, period, field: str) -> str:
    """Return an unambiguous key derived only from a ledger identity tuple.

    Components are labeled and percent-escaped.  Strings stay readable (for
    example, a date period remains visible); structured periods retain their
    complete JSON, so parsing a key cannot collapse two ledger periods into
    one.  The ``fact`` prefix makes accidental ordinary prose placeholders
    distinguishable from published keys.
    """
    if not str(metric).strip() or not str(field).strip() or period is None:
        raise ValueError("metric, period, and field are required")
    enc = lambda value: quote(str(value), safe="-_.~:")
    return (_KEY_SEPARATOR.join(("fact", "metric=" + enc(metric),
                                 "period=" + enc(_period_token(period)),
                                 "field=" + enc(field))))


def parse_fact_key(key: str) -> tuple[str, object, str] | None:
    """Parse a key made by :func:`fact_key`, or return ``None``."""
    if not isinstance(key, str):
        return None
    parts = key.split(_KEY_SEPARATOR)
    if len(parts) != 4 or parts[0] != "fact":
        return None
    values = {}
    for part in parts[1:]:
        match = _KEY_PART_RE.match(part)
        if not match:
            return None
        values[match.group(1)] = unquote(match.group(2))
    if set(values) != {"metric", "period", "field"}:
        return None
    period = _period_from_token(values["period"])
    if period is None:
        return None
    return values["metric"], period, values["field"]


def attachment_fact_key(table: str, column: str, row_key) -> str:
    """Return a key for one verbatim cell in an analyst result table."""
    if not str(table).strip() or not str(column).strip():
        raise ValueError("table and column are required")
    enc = lambda value: quote(str(value), safe="-_.~:")
    return _KEY_SEPARATOR.join((
        "fact", "table=" + enc(table), "column=" + enc(column),
        "row=" + enc(row_key),
    ))


def parse_attachment_fact_key(key: str) -> tuple[str, str, str] | None:
    """Parse a key made by :func:`attachment_fact_key`, or return ``None``."""
    if not isinstance(key, str):
        return None
    parts = key.split(_KEY_SEPARATOR)
    if len(parts) != 4 or parts[0] != "fact":
        return None
    values = {}
    for part in parts[1:]:
        match = _ATTACHMENT_KEY_PART_RE.match(part)
        if not match:
            return None
        values[match.group(1)] = unquote(match.group(2))
    if set(values) != {"table", "column", "row"}:
        return None
    return values["table"], values["column"], values["row"]


def attachment_trend_key(table: str, column: str, stat: str) -> str:
    """Return a key for a Python-computed table trend statistic.

    ``stat`` is one of ``first``, ``last``, ``delta``, or ``direction``.
    Direction facts use ``increased``, ``decreased``, or ``unchanged`` based
    only on the sign of ``last - first``.
    """
    if not str(table).strip() or not str(column).strip():
        raise ValueError("table and column are required")
    if stat not in {"first", "last", "delta", "direction"}:
        raise ValueError("unknown trend statistic")
    enc = lambda value: quote(str(value), safe="-_.~:")
    return _KEY_SEPARATOR.join((
        "fact", "table=" + enc(table), "column=" + enc(column),
        "trend=" + enc(stat),
    ))


def parse_attachment_trend_key(key: str) -> tuple[str, str, str] | None:
    """Parse a key made by :func:`attachment_trend_key`, or return ``None``."""
    if not isinstance(key, str):
        return None
    parts = key.split(_KEY_SEPARATOR)
    if len(parts) != 4 or parts[0] != "fact":
        return None
    values = {}
    for part in parts[1:]:
        match = _ATTACHMENT_KEY_PART_RE.match(part)
        if not match:
            return None
        values[match.group(1)] = unquote(match.group(2))
    if set(values) != {"table", "column", "trend"}:
        return None
    if values["trend"] not in {"first", "last", "delta", "direction"}:
        return None
    return values["table"], values["column"], values["trend"]


def workout_fact_key(workout: str, field: str) -> str:
    """Return a key for one field of a single workout session.

    A workout is not a metric series (it has no ``metric``/``period`` pair to
    key on), so its identity is the tool-reported session date instead --
    the one identifier every run-answering tool already returns.
    """
    if not str(workout).strip() or not str(field).strip():
        raise ValueError("workout and field are required")
    enc = lambda value: quote(str(value), safe="-_.~:")
    return _KEY_SEPARATOR.join((
        "fact", "workout=" + enc(workout), "field=" + enc(field),
    ))


def parse_workout_fact_key(key: str) -> tuple[str, str] | None:
    """Parse a key made by :func:`workout_fact_key`, or return ``None``."""
    if not isinstance(key, str):
        return None
    parts = key.split(_KEY_SEPARATOR)
    if len(parts) != 3 or parts[0] != "fact":
        return None
    values = {}
    for part in parts[1:]:
        match = _WORKOUT_KEY_PART_RE.match(part)
        if not match:
            return None
        values[match.group(1)] = unquote(match.group(2))
    if set(values) != {"workout", "field"}:
        return None
    return values["workout"], values["field"]


def _path_parts(path: str) -> list[str | int]:
    """Parse the JSON path form emitted by ``_ledger_scopes``."""
    if not isinstance(path, str) or not path.startswith("$.result"):
        return []
    parts: list[str | int] = []
    for token in re.finditer(r"\.([^.\[]+)|\[(\d+)\]", path[len("$.result"):]):
        parts.append(token.group(1) if token.group(1) is not None
                    else int(token.group(2)))
    return parts


def _unit_by_path(record: dict) -> dict[str, str]:
    """Collect payload units without deriving or converting a measurement."""
    result = record.get("result")
    found: dict[str, str] = {}

    def walk(node, path: tuple[str | int, ...], inherited: str | None = None):
        unit = node.get("unit", inherited) if isinstance(node, dict) else inherited
        if isinstance(unit, str) and unit:
            found[_json_path(path)] = unit
        if isinstance(node, dict):
            for key, child in node.items():
                walk(child, path + (key,), unit)
        elif isinstance(node, list):
            for index, child in enumerate(node):
                walk(child, path + (index,), unit)

    walk(result, ())
    return found


def _json_path(parts: tuple[str | int, ...]) -> str:
    rendered = "$.result"
    for part in parts:
        rendered += f"[{part}]" if isinstance(part, int) else "." + str(part)
    return rendered


def _unit_for(entry: dict, units: dict[str, str]) -> str:
    parts = _path_parts(entry.get("path", ""))
    for length in range(len(parts), -1, -1):
        unit = units.get(_json_path(tuple(parts[:length])))
        if unit:
            return unit
    return normalize.canonical_unit(str(entry["metric"]), None)


def _display_value(value, *, metric: str | None = None,
                   unit: str | None = None, field: str | None = None,
                   signed: bool = False) -> str:
    """Return the one published display string for a numeric fact.

    Metric facts use the canonical renderer. Attachment facts have explicit
    table units but no canonical metric, so they use the shared unit renderer.
    A non-unit-preserving metric field deliberately remains unitless. Numeric
    values with no applicable renderer still get deterministic rounding rather
    than Python's float repr; the owned ``value`` is never changed.
    """
    if metric is not None:
        rendered = metrics.format_presentation(metric, value, field=field or "value")
        if rendered is not None:
            return rendered
        signed = signed or field in metrics._SIGNED_UNIT_PRESERVING_FIELDS
    elif unit:
        rendered = metrics.format_unit_value(value, unit, signed=signed)
        if rendered is not None:
            return rendered
    rendered = metrics.format_numeric(value, signed=signed)
    return rendered if rendered is not None else str(value)


def _same_scope(left: dict, right: dict) -> bool:
    return (left.get("metric") == right.get("metric")
            and _period_identity(left.get("period"))
            == _period_identity(right.get("period")))


def _renders_another_field(raw: dict, presentation: dict,
                           siblings: list[dict]) -> bool:
    """Whether ``presentation`` is another raw field's rendering, not ``raw``'s.

    A result row carries ONE ``presentation`` leaf, rendered from one of its
    fields (a weekly row's ``mean``), beside other metric-owned fields of the
    same metric and period (the same row's ``total``). Matched by path or by
    scope alone, that leaf used to be paired with every one of them, so a
    week's total of 26,387 steps was published with the display "6,597", its
    daily mean, and "a total of {that fact}" rendered the average as the
    total. The leaf belongs to ``raw`` unless ``raw``'s own rendering differs
    from it AND another field's rendering is exactly it. A hand-written
    display that renders no field at all keeps the old pairing.
    """
    metric, shown = raw.get("metric"), presentation.get("value")
    if not isinstance(metric, str) or not isinstance(shown, str):
        return False
    if metrics.format_presentation(metric, raw.get("value"),
                                   field=raw.get("field") or "value") == shown:
        return False
    return any(
        other is not raw
        and other.get("metric") == metric
        and _same_row_or_scope(raw, other)
        and other.get("field") not in (None, "presentation")
        and other.get("value") is not None
        and other.get("value") != raw.get("value")
        and metrics.format_presentation(
            metric, other.get("value"),
            field=other.get("field") or "value") == shown
        for other in siblings)


def _same_row_or_scope(left: dict, right: dict) -> bool:
    """Two raw entries of one result row (same parent path), or of one
    explicit (metric, period) scope."""
    def parent(entry):
        return str(entry.get("path") or "").rsplit(".", 1)[0]
    if parent(left) and parent(left) == parent(right):
        return True
    return (left.get("period") is not None and right.get("period") is not None
            and _same_scope(left, right))


def _presentation_for(raw: dict, presentations: list[dict],
                      siblings: list[dict] = ()) -> dict | None:
    """Find the exact sibling presentation leaf for one raw field.

    ``siblings`` are the record's raw result entries; a presentation that is
    another of them's rendering is not this field's
    (``_renders_another_field``). A field-specific ``presentations`` map
    entry is always this field's own.
    """
    found = _presentation_lookup(raw, presentations)
    if (found is not None and siblings
            and not str(found.get("path") or "").endswith(
                ".presentations." + str(raw.get("field") or "") + ".value")
            and _renders_another_field(raw, found, list(siblings))):
        return None
    return found


def _presentation_lookup(raw: dict, presentations: list[dict]) -> dict | None:
    raw_path = str(raw.get("path") or "")
    raw_parent = raw_path.rsplit(".", 1)[0]
    field = str(raw.get("field") or "")
    candidates = [entry for entry in presentations
                  if entry.get("metric") == raw.get("metric")
                  and (raw.get("period") is None or _same_scope(raw, entry))
                  and isinstance(entry.get("value"), str)]
    exact = []
    for entry in candidates:
        path = str(entry.get("path") or "")
        if (path == raw_parent + ".presentation.value"
                or path == raw_parent + ".presentations." + field + ".value"):
            exact.append(entry)
    if len(exact) == 1:
        return exact[0]
    # A result may publish one canonical presentation for a metric/period
    # without a field-specific presentations map.  A sole candidate is safe;
    # multiple candidates are intentionally not guessed across.
    return candidates[0] if len(candidates) == 1 else None


def _weekly_period_for_entry(record: dict, entry: dict) -> str | None:
    """Recover a weekly mean's period from its enclosing ``week_start``."""
    if entry.get("field") != "mean":
        return None
    week_start = entry.get("week_start")
    if _period_date(week_start) is not None:
        return week_start
    path = _path_parts(entry.get("path", ""))
    node = record.get("result")
    try:
        for part in path[:-1]:
            node = node[part]
    except (KeyError, IndexError, TypeError):
        return None
    week_start = node.get("week_start") if isinstance(node, dict) else None
    return week_start if _period_date(week_start) is not None else None


def _publish_unambiguous(candidates: list[tuple[str, dict]]) -> dict[str, dict]:
    """Collapse duplicate keys when, and only when, their values agree.

    ``value`` is the fact's owned measurement. Presentation, units, source,
    and all other record metadata are intentionally excluded from identity.
    Equality is evaluated on the owned values themselves, not on their
    surrounding records.

    When the values agree but their presentations differ, the **first
    candidate's** record is published -- first by ledger order. That choice is
    user-visible: it decides which display string reaches the model, so two
    tool calls returning one value in different units would otherwise make the
    narrated string depend on call order. It is pinned by test rather than left
    implicit, so a later reordering of candidates fails loudly instead of
    quietly changing what a user reads.
    """
    grouped: dict[str, list[dict]] = {}
    for key, fact in candidates:
        grouped.setdefault(key, []).append(fact)

    published: dict[str, dict] = {}
    for key, facts in grouped.items():
        value = facts[0].get("value")
        if all(fact.get("value") == value for fact in facts[1:]):
            published[key] = facts[0]
    return published


def _cold_start_entries(entries: list[dict], *, sequence=None) -> list[tuple[str, dict]]:
    """Return refusal-only cold-start leaves as exact JSON-path facts.

    Cold-start values are structural facts, not metric-series values: they have
    no metric or period identity. Their ledger JSON path is nevertheless a
    stable, source-backed identity and is the spelling the template can copy.
    Only the five public leaves needed to explain a refusal enter the closed
    set; nearby ``reason`` and ``as_of`` context remains out of the narration
    vocabulary.
    """
    by_path = {
        str(entry.get("path")): entry for entry in entries
        if isinstance(entry, dict)
    }
    candidates: list[tuple[str, dict]] = []
    for path, status_entry in by_path.items():
        match = _COLD_START_PATH_RE.fullmatch(path)
        if not match or match.group(2) != "status":
            continue
        if status_entry.get("value") not in _COLD_START_REFUSAL_STATUSES:
            continue
        surface = match.group(1)
        prefix = f"$.result.{surface}.cold_start."
        for field in _COLD_START_FIELDS:
            leaf_path = prefix + field
            entry = by_path.get(leaf_path)
            if entry is None or entry.get("value") is None:
                continue
            candidates.append((leaf_path, {
                "key": leaf_path,
                "path": leaf_path,
                "surface": surface,
                "field": field,
                "metric": None,
                "period": None,
                "value": entry["value"],
                "unit": None,
                "display": _display_value(entry["value"]),
                "source": {"sequence": sequence,
                           "path": leaf_path},
            }))
    return candidates


def _weekly_period_for_eligibility(record: dict, entry: dict) -> str | None:
    """Recover a weekly mean period without reading the publisher helpers."""
    if entry.get("field") != "mean":
        return None
    path = _path_parts(entry.get("path", ""))
    node = record.get("result")
    try:
        for part in path[:-1]:
            node = node[part]
    except (KeyError, IndexError, TypeError):
        return None
    period = node.get("week_start") if isinstance(node, dict) else None
    return period if _period_date(period) is not None else None


def _presentation_period_for_eligibility(entry: dict,
                                         presentations: list[dict]):
    """Resolve a raw leaf's period from its one unambiguous sibling."""
    candidates = [candidate for candidate in presentations
                  if candidate.get("metric") == entry.get("metric")
                  and isinstance(candidate.get("value"), str)]
    raw_path = str(entry.get("path") or "")
    raw_parent = raw_path.rsplit(".", 1)[0]
    exact = [candidate for candidate in candidates
             if candidate.get("path") in {
                 raw_parent + ".presentation.value",
                 raw_parent + ".presentations."
                 + str(entry.get("field") or "") + ".value",
             }]
    if len(exact) == 1:
        return exact[0].get("period")
    return candidates[0].get("period") if len(candidates) == 1 else None


def eligible_fact_keys(ledger: list[dict]) -> set[str]:
    """Return independently re-derived metric keys eligible for publication.

    This walk is intentionally independent of :func:`build_fact_set`'s
    candidate grouping and publishing helpers. It reads result entries and
    re-derives eligibility from their metric, value, period, and constructible
    key. That independence is the instrument: two readers that can disagree
    can expose a publisher that is broken instead of checking itself. It is
    also required for historical validation: ``_publish_unambiguous`` did not
    exist before #42, so a check written against that helper could never run
    against the code state where the bug lived.

    Duplicate identities are eligible only when every owned value agrees.
    A conflicting identity is ambiguous evidence, not a withholding event.
    """
    if not isinstance(ledger, list):
        return set()

    values_by_key: dict[str, list[object]] = {}
    cold_values_by_path: dict[str, list[object]] = {}
    for record in ledger:
        if not isinstance(record, dict) or record.get("result_elided"):
            continue
        try:
            entries = _verify._ledger_scopes(record)
        except (AttributeError, TypeError, ValueError):
            continue
        # Cold-start facts are deliberately checked separately from metric
        # ownership: they have no metric/period identity, but their paths are
        # still eligible, source-backed publication keys.
        by_path = {str(entry.get("path")): entry for entry in entries}
        for path, status_entry in by_path.items():
            match = _COLD_START_PATH_RE.fullmatch(path)
            if not match or match.group(2) != "status":
                continue
            if status_entry.get("value") not in _COLD_START_REFUSAL_STATUSES:
                continue
            prefix = f"$.result.{match.group(1)}.cold_start."
            for field in _COLD_START_FIELDS:
                leaf = by_path.get(prefix + field)
                if leaf is not None and leaf.get("value") is not None:
                    cold_values_by_path[prefix + field] = (
                        cold_values_by_path.get(prefix + field, [])
                        + [leaf.get("value")])
        presentations = [entry for entry in entries
                         if entry.get("field") == "presentation"]
        for entry in entries:
            if (entry.get("kind") != "result"
                    or entry.get("field") == "presentation"):
                continue
            metric = entry.get("metric")
            if metric is None or not str(metric).strip():
                continue
            value = entry.get("value")
            if value is None:
                continue
            period = entry.get("period")
            if period is None:
                period = _presentation_period_for_eligibility(
                    entry, presentations)
            if period is None:
                period = _weekly_period_for_eligibility(record, entry)
            if period is None:
                continue
            try:
                key = fact_key(metric, period, entry.get("field"))
            except (TypeError, ValueError):
                continue
            values_by_key.setdefault(key, []).append(value)

    return {
        key for key, values in values_by_key.items()
        if all(value == values[0] for value in values[1:])
    } | {
        path for path, values in cold_values_by_path.items()
        if all(value == values[0] for value in values[1:])
    }


def publish_completeness(ledger: list[dict], published_facts) -> set[str]:
    """Return eligible keys missing from the fact set actually published.

    ``published_facts`` is supplied by the caller so this check can compare
    the real publisher output with the independent eligibility walk. A
    returned key is a withholding event; an empty set means the two readers
    agree for this ledger.
    """
    published_keys = set(published_facts) if isinstance(published_facts, dict) \
        else set(published_facts or ())
    return eligible_fact_keys(ledger) - published_keys


def _is_percent_change_field(field: str | None) -> bool:
    """Whether a leaf field name is a percent-change statistic.

    Matches ``delta_pct``, ``mean_delta_pct``, ``total_delta_pct``, and any
    future sibling that follows the same ``..._pct`` naming this codebase
    already uses for every percent-change leaf (see ``_SERIES_FIELDS`` and
    ``_INHERITED_SERIES_FIELDS`` in ``deepdive_verify.py``). A metric's own
    native percent reading (e.g. ``blood_oxygen_saturation``'s ``mean``, or
    ``sleep_timing_interval_regularity``'s own score) is never named this way
    -- its field is ``mean``/``last``/etc, not one ending in ``_pct`` -- so
    this cannot accidentally withhold a metric's primary value.
    """
    return isinstance(field, str) and field.endswith("_pct")


def _publishes_clock_time(metric: str | None) -> bool:
    """Whether a metric is a time-of-day reading, for which a percentage
    change is meaningless: -5.86% of a bedtime expressed in hours depends on
    an arbitrary zero point, not a real magnitude.

    The set is the one ``metrics`` already uses to render these as clock
    times. Not normalize's ``sleep_timing`` group, which also holds durations
    and counts (time in bed, latency, awakenings) whose percent change is
    meaningful.
    """
    return metric in (metrics._PREVIOUS_NOON_CLOCK_METRICS
                      | metrics._MIDNIGHT_CLOCK_METRICS)


def build_fact_set(ledger: list[dict]) -> dict[str, dict]:
    """Build the closed fact set from result leaves in this call's ledger.

    Only metric-owned result leaves with an explicit period participate;
    weekly mean leaves may use their enclosing ``week_start``.
    Arguments, context fields, elided results, and metricless workout rows are
    excluded because they cannot round-trip through the natural identity tuple.
    Duplicate identities publish when their owned values **agree**, and are
    withheld only when they disagree (#42). A key never chooses between two
    different values -- but two calls returning the same value, which a retry
    routinely produces, no longer silence it. Where the values agree and their
    presentations differ, the first candidate by ledger order is published;
    ``_publish_unambiguous`` states why that choice is user-visible and pins it.

    This sentence used to state the pre-#42 rule -- that duplicates were simply
    removed -- two lines above code doing the opposite (#45). It was not an
    ordinary stale comment: health_advisor#272's diagnosis turned on an empty
    fact set, and a reader auditing that path was told here that the emptying
    was deliberate policy.
    """
    if not isinstance(ledger, list):
        return {}
    candidates: list[tuple[dict, dict, list[dict], dict[str, str],
                           list[dict]]] = []
    for record in ledger:
        if not isinstance(record, dict) or record.get("result_elided"):
            continue
        try:
            entries = [entry for entry in _verify._ledger_scopes(record)
                       if entry.get("kind") == "result"]
        except (AttributeError, TypeError, ValueError):
            continue
        presentations = [entry for entry in entries
                         if entry.get("field") == "presentation"]
        units = _unit_by_path(record)
        for entry in entries:
            if (_CLAIM_CONTRACT.is_metricless_metric(entry.get("metric"))
                    or entry.get("field") == "presentation"
                    or entry.get("value") is None):
                continue
            if (_is_percent_change_field(entry.get("field"))
                    and _publishes_clock_time(entry.get("metric"))):
                # A percentage change of a clock time is meaningless (#C):
                # "(a change of -5.86 percent)" for a bedtime shift. The
                # metric's absolute delta (e.g. mean_delta) is unaffected --
                # only fields recognized as percent-change are withheld.
                continue
            presentation = _presentation_for(entry, presentations, entries)
            period = (entry["period"] if entry["period"] is not None
                      else (presentation or {}).get("period"))
            if period is None:
                period = _weekly_period_for_entry(record, entry)
            if period is None:
                continue
            entry = {**entry, "period": period,
                     "_presentation": presentation}
            try:
                fact_key(entry["metric"], entry["period"], entry["field"])
            except (TypeError, ValueError):
                continue
            candidates.append((entry, {"sequence": record.get("sequence"),
                                       "path": entry.get("path")},
                               presentations, units, entries))

    resolved_candidates: list[tuple[str, dict]] = []
    for entry, source, presentations, units, entries in candidates:
        key = fact_key(entry["metric"], entry["period"], entry["field"])
        presentation = entry.get("_presentation")
        if presentation is None:
            presentation = _presentation_for(entry, presentations, entries)
        if presentation is None:
            display = _display_value(
                entry["value"], metric=entry["metric"],
                unit=_unit_for(entry, units), field=entry["field"])
        else:
            display = presentation["value"]
        resolved_candidates.append((key, {
                "key": key,
                "metric": entry["metric"],
                "period": copy.deepcopy(entry["period"]),
                "field": entry["field"],
                "value": entry["value"],
                # A percent-change field is a percentage, not the unit of the
                # series it describes: ``delta_pct`` of body weight is "%".
                "unit": ("%" if _is_percent_change_field(entry["field"])
                         else _unit_for(entry, units)),
                "display": display,
                "source": source,
            }))
    facts = _publish_unambiguous(resolved_candidates)
    cold_candidates: list[tuple[str, dict]] = []
    for record in ledger:
        if not isinstance(record, dict) or record.get("result_elided"):
            continue
        try:
            entries = [entry for entry in _verify._ledger_scopes(record)
                       if entry.get("kind") == "result"]
        except (AttributeError, TypeError, ValueError):
            continue
        cold_candidates.extend(_cold_start_entries(
            entries, sequence=record.get("sequence")))
    facts.update(_publish_unambiguous(cold_candidates))
    _add_period_label_facts(facts, _block_row_end_overrides(ledger))
    return facts


def _key_order(rows) -> str | None:
    """``ascending``/``descending`` if the key column is strictly monotonic.

    Trend facts are meaningful only over a time-ordered series, and the table
    arrives in whatever row order the analyst's code emitted. The key column
    decides: strictly monotonic one way or the other names the chronology (a
    descending table is read newest-first, and its trend facts are computed
    oldest-to-newest regardless); anything else — duplicate keys, mixed
    types, an unordered categorical key — yields ``None`` and the table gets
    cell facts but no trend facts. Without this, a newest-first table would
    flip ``direction`` and narrate an increase over a chronological decline,
    with every value verbatim and no gate able to see it.
    """
    keys = [row[0] for row in rows]
    numeric = all(isinstance(k, (int, float)) and not isinstance(k, bool)
                  for k in keys)
    stringy = all(isinstance(k, str) for k in keys)
    if not (numeric or stringy):
        return None
    if all(a < b for a, b in zip(keys, keys[1:])):
        return "ascending"
    if all(a > b for a, b in zip(keys, keys[1:])):
        return "descending"
    return None


def build_attachment_facts(ledger: list[dict]) -> dict[str, dict]:
    """Build closed facts for analyst table cells and deterministic trends.

    Cell values and units are copied from the table. Numeric displays use the
    shared unit renderer. For numeric
    columns with at least two rows and a strictly monotonic key column,
    ``first``, ``last``, and ``delta`` are Python-owned values computed
    oldest-to-newest, while ``direction`` is the constant ``increased``,
    ``decreased``, or ``unchanged`` selected by the sign of ``delta``.
    Ambiguous duplicate keys are omitted rather than choosing a candidate,
    and a table whose key column is not strictly monotonic publishes cells
    but no trends.
    """
    if not isinstance(ledger, list):
        return {}

    candidates: list[tuple[str, dict]] = []
    for record in ledger:
        # Keep "analyst_query" synchronized with llm.ANALYST_QUERY_NAME
        # without adding a dependency from this module to llm. "run_audit"
        # is chat.run_audit's deterministic battery — its flag table rides
        # the same attachment-fact channel under its own honest name.
        if (not isinstance(record, dict)
                or record.get("tool_name") not in ("analyst_query", "run_audit")):
            continue
        result = record.get("result")
        if not isinstance(result, dict) or not isinstance(result.get("tables"), list):
            continue

        for table_index, table in enumerate(result["tables"]):
            required = ("name", "columns", "units", "rows")
            if (not isinstance(table, dict)
                    or any(field not in table for field in required)):
                continue
            name = table["name"]
            columns = table["columns"]
            units = table["units"]
            rows = table["rows"]
            if (not isinstance(columns, (list, tuple))
                    or not isinstance(units, (list, tuple))
                    or not isinstance(rows, (list, tuple))
                    or len(columns) < 2
                    or len(units) < len(columns)
                    or any(not isinstance(row, (list, tuple))
                           or len(row) < len(columns) for row in rows)):
                continue
            if (not str(name).strip()
                    or any(not str(column).strip() for column in columns)):
                continue

            key_order = _key_order(rows)
            for column_index in range(1, len(columns)):
                column = columns[column_index]
                for row_index, row in enumerate(rows):
                    key = attachment_fact_key(name, column, row[0])
                    path = (f"$.result.tables[{table_index}].rows["
                            f"{row_index}][{column_index}]")
                    candidates.append((key, {
                        "key": key,
                        "table": name,
                        "column": column,
                        "row": row[0],
                        "value": row[column_index],
                        "unit": units[column_index],
                        "display": _display_value(
                            row[column_index], unit=units[column_index]),
                        "source": {"sequence": record.get("sequence"),
                                   "path": path},
                    }))

                numeric = (len(rows) >= 2 and all(
                    isinstance(row[column_index], (int, float))
                    and not isinstance(row[column_index], bool)
                    for row in rows))
                if not numeric or key_order is None:
                    continue
                first_row = 0 if key_order == "ascending" else len(rows) - 1
                last_row = len(rows) - 1 if key_order == "ascending" else 0
                first = rows[first_row][column_index]
                last = rows[last_row][column_index]
                delta = last - first
                direction = ("increased" if delta > 0 else
                             "decreased" if delta < 0 else "unchanged")
                first_path = (f"$.result.tables[{table_index}].rows["
                              f"{first_row}][{column_index}]")
                last_path = (f"$.result.tables[{table_index}].rows["
                             f"{last_row}][{column_index}]")
                trend_source = {
                    "sequence": record.get("sequence"),
                    "paths": [first_path, last_path],
                }
                trend_values = {
                    "first": (first, units[column_index]),
                    "last": (last, units[column_index]),
                    "delta": (delta, units[column_index]),
                    "direction": (direction, None),
                }
                for stat, (value, unit) in trend_values.items():
                    key = attachment_trend_key(name, column, stat)
                    candidates.append((key, {
                        "key": key,
                        "table": name,
                        "column": column,
                        "trend": stat,
                        "value": value,
                        "unit": unit,
                        "display": _display_value(
                            value, unit=unit, signed=(stat == "delta")),
                        "source": trend_source,
                    }))

    return _publish_unambiguous(candidates)


# Tools that answer "how was my run/workout" questions but return
# per-session rows with no metric/period identity (health_advisor#469). Each
# entry below maps a raw JSON field on that tool's result to the published
# workout-fact field name and the unit Python recorded for it.
#
# Two fields deliberately do NOT come from every tool that could name them:
#
# * ``avg_heart_rate`` comes only from ``get_block_structure``'s per-session
#   ``avg_hr_session`` (one decimal place, computed by
#   ``metrics.session_hr_figures`` from the same stored value
#   ``list_workouts`` also reports, but rounded to zero decimals there). Two
#   tools naming the same physical reading at different rounding depths are
#   not "the same value" to :func:`_publish_unambiguous` -- they read as a
#   conflict and the fact is withheld entirely. Picking the one precise
#   source avoids manufacturing that conflict.
# * ``get_briefing``'s ``workout_focus`` restates ``duration_min`` and
#   distance at a coarser rounding than ``list_workouts`` for the same
#   reason, so this module does not republish them from there -- doing so
#   would withhold the more precise ``list_workouts`` figure whenever both
#   tools ran. ``workout_focus`` is kept in the allowlist below (a caller
#   that only ran that one tool should still be able to extend this table)
#   but contributes nothing today.
_WORKOUT_TOOLS = frozenset({
    "list_workouts", "get_run_form", "get_block_structure", "get_briefing",
})
_WORKOUT_ROW_FIELDS: tuple[tuple[str, str, str], ...] = (
    ("duration_min", "duration_min", "min"),
    ("max_heart_rate", "max_heart_rate", "bpm"),
    ("distance_mi", "distance_mi", "mi"),
    ("distance_km", "distance_km", "km"),
    # A swim's distance, whole metres in every unit system.
    ("distance_m", "distance_m", "m"),
    # Only list_workouts rows carry energy, in the vault's declared unit; no
    # other workout tool restates it, so no rounding conflict can withhold it
    # (downstream issue #578).
    ("energy_kcal", "energy_kcal", "kcal"),
    ("energy_kj", "energy_kj", "kJ"),
)
# A row's pace is computed by ``list_workouts`` from the stored duration and
# distance (never from the rounded ones the row shows) and published here as
# ``pace``, unit "min/mi" or "min/km", displayed the way pace is read: "9:03
# min/mi" (#558, class E).
_WORKOUT_PACE_FIELDS: tuple[tuple[str, str], ...] = (
    ("pace_min_per_mi", "min/mi"),
    ("pace_min_per_km", "min/km"),
)


# Where a session was recorded, published as Python-authored labels (consumer
# #590). They are words, not figures: only a row that STATES a value gets one,
# so a session whose device did not say (``is_indoor`` null) publishes no
# setting at all -- absence is not "outdoors". A machine kind Apple adds later
# is published as a generic phrase; the stored text never reaches the model
# through a fact.
WORKOUT_LABEL_FIELDS = frozenset({
    "date", "setting", "fitness_machine", "climb_source"})
_FITNESS_MACHINE_PHRASES = {
    "treadmill": "a treadmill",
    "indoor_bike": "an indoor bike",
    "elliptical": "an elliptical",
    "stair_stepper": "a stair stepper",
    "rower": "a rowing machine",
}
_UNKNOWN_MACHINE_PHRASE = "a connected fitness machine"
_CLIMB_SOURCE_PHRASE = "the machine's own climb figure"


def _workout_label(workout: str, field: str, value: str, display: str, *,
                   sequence, path: str) -> tuple[str, dict]:
    key = workout_fact_key(workout, field)
    return key, {
        "key": key, "workout": workout, "field": field, "value": value,
        "unit": None, "display": display,
        "source": {"sequence": sequence, "path": path},
    }


def _workout_context_candidates(row: dict, workout: str | None, *, sequence,
                                path_prefix: str) -> list[tuple[str, dict]]:
    """Setting, machine, and average-grade facts for one ``list_workouts`` row.

    The average grade is the session's climb over its distance, computed by
    ``list_workouts`` from the stored values. It is published only for a row
    that names a fitness machine, and the ``climb_source`` label says the climb
    behind it is that machine's own figure. A row without a machine never
    yields a grade here, whatever else it carries.
    """
    if not isinstance(row, dict) or workout is None:
        return []
    out: list[tuple[str, dict]] = []
    indoor = row.get("is_indoor")
    # HealthKit's flag only means something for travel-type workouts; for any
    # other type it is stored and listed but never narrated as a setting.
    if (isinstance(indoor, bool)
            and str(row.get("type") or "").lower()
            in normalize.SETTING_WORKOUT_TYPES):
        out.append(_workout_label(
            workout, "setting", "indoor" if indoor else "outdoor",
            "indoors" if indoor else "outdoors",
            sequence=sequence, path=f"{path_prefix}.is_indoor"))
    machine = row.get("fitness_machine")
    if isinstance(machine, str) and machine.strip():
        out.append(_workout_label(
            workout, "fitness_machine",
            machine if machine in _FITNESS_MACHINE_PHRASES else "other",
            _FITNESS_MACHINE_PHRASES.get(machine, _UNKNOWN_MACHINE_PHRASE),
            sequence=sequence, path=f"{path_prefix}.fitness_machine"))
        grade = row.get("average_grade_pct")
        candidate = _workout_candidate(
            workout, "average_grade_pct", grade, "%", sequence=sequence,
            path=f"{path_prefix}.average_grade_pct")
        if candidate is not None and math.isfinite(grade):
            out.append(candidate)
            out.append(_workout_label(
                workout, "climb_source", "fitness_machine",
                _CLIMB_SOURCE_PHRASE, sequence=sequence,
                path=f"{path_prefix}.average_grade_pct"))
    return out


def _pace_display(value: float, unit: str) -> str:
    total = int(round(value * 60))
    return f"{total // 60}:{total % 60:02d} {unit}"


def _workout_identity(date, workout_type, start_time=None) -> str | None:
    """One workout's identity: its date and type, plus its start time only
    when that is needed to tell two same-type sessions on the same date
    apart (health_advisor#469 follow-up).

    A day is routinely a run AND a walk (or a ride) -- 14 of 17 run days in
    one measured stretch also carried another workout -- so ``date`` alone
    collides constantly and :func:`_publish_unambiguous` would then withhold
    every field on that day as an unresolved conflict. ``date + type`` is
    the floor. It is also what every one of the four run-answering tools can
    name: ``get_run_form`` only ever describes a running session,
    ``get_block_structure``'s ``sessions`` and ``get_briefing``'s
    ``workout_focus`` each carry their own ``workout_type`` -- so two tools
    naming the SAME single workout of a type on a day publish under the SAME
    key without needing a start time at all, and duration from one tool
    joins heart rate from another. Only ``list_workouts`` can return more
    than one workout of the same type on the same date (two walks, or two
    runs); only there is a start time added, and only for the rows that
    actually collide -- see the ambiguity check in the ``list_workouts``
    branch below.
    """
    if not date or not workout_type:
        return None
    parts = [str(date), str(workout_type)]
    if start_time:
        parts.append(str(start_time))
    return "|".join(parts)


# A "longest continuous running block" or a running-only session's jog-minute
# count is only meaningful for a running workout. get_block_structure's
# longest_block_min/qualified_block_min are computed for whichever session
# type happens to be alone that day (health_advisor#469 follow-up's solo-day
# fields, above), so a walk with no jogging inside it publishes a genuine 0 --
# narrated live as "each run had a longest continuous running block of 0
# minutes" for a vault of walks, which asserts a run that never happened.
# session_jog_minutes (get_run_form) is hardcoded to workout type "running" at
# its source (mcp_server.get_run_form's query is WHERE workout_type =
# 'running'), so this gate is a no-op for it today; it is included so the
# rule holds if that ever changes, per the task's field list. A NON-zero
# value stays for every type: a walk that contained real jogging bursts is a
# true and meaningful reading, only the false "zero run" is suppressed. A
# zero for an actual running workout also stays, since a run can genuinely
# have no continuous block above the qualifying pace.
_RUNNING_ONLY_ZERO_GATED_FIELDS = frozenset({
    "longest_block_min", "qualified_block_min", "session_jog_minutes",
})


def _workout_type_from_identity(workout: str) -> str | None:
    parts = str(workout).split("|")
    return parts[1] if len(parts) > 1 else None


def _workout_candidate(workout: str | None, field: str, value, unit: str, *,
                       sequence, path: str) -> tuple[str, dict] | None:
    if workout is None or not str(workout).strip():
        return None
    if value is None or isinstance(value, bool) or not isinstance(
            value, (int, float)):
        return None
    if (field in _RUNNING_ONLY_ZERO_GATED_FIELDS and value == 0
            and _workout_type_from_identity(workout) != "running"):
        return None
    key = workout_fact_key(workout, field)
    return key, {
        "key": key,
        "workout": workout,
        "field": field,
        "value": value,
        "unit": unit,
        "display": _display_value(value, unit=unit),
        "source": {"sequence": sequence, "path": path},
    }


def _workout_row_candidates(row: dict, workout: str | None, *, sequence,
                            path_prefix: str) -> list[tuple[str, dict]]:
    """Duration/distance/max-heart-rate fields shared by workout rows."""
    if not isinstance(row, dict) or workout is None:
        return []
    out = []
    for raw_field, out_field, unit in _WORKOUT_ROW_FIELDS:
        candidate = _workout_candidate(
            workout, out_field, row.get(raw_field), unit,
            sequence=sequence, path=f"{path_prefix}.{raw_field}")
        if candidate is not None:
            out.append(candidate)
    for raw_field, unit in _WORKOUT_PACE_FIELDS:
        value = row.get(raw_field)
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value <= 0):
            continue
        key = workout_fact_key(workout, "pace")
        out.append((key, {
            "key": key, "workout": workout, "field": "pace",
            "value": value, "unit": unit,
            "display": _pace_display(value, unit),
            "source": {"sequence": sequence,
                       "path": f"{path_prefix}.{raw_field}"},
        }))
    return out


# --- the qualifying block line, and blocks that cannot be graded -----------
#
# get_block_structure returns ``hr_ceiling_for_qualifying``: the block-mean
# heart-rate line in force on the day asked about, the one that day's blocks
# were graded by. Nothing published it, so a turn that had it in context had
# no placeholder for it, and the answer to "what heart rate do I need to stay
# under for a block to count" said the records hold no ceiling (absence is
# not a fact). It is published here as a metric-shaped fact: a pseudo-metric
# that no vault table carries, keyed by the span of asked-about days the line
# held over, with the ordinary period-label leaf beside it. Across several
# calls a run of consecutive asked-about days with one value is one fact, so
# a line that moved gives one fact per line, each dated from the first day
# it was seen. A day two calls disagree on publishes nothing and breaks the
# run around it.
#
# When the stored line history is invalid the tool marks the day and its
# sessions ``block_line: "invalid"``, returns no line and nulls the qualified
# figures. That status is published as its own status fact (below, beside
# the samples statuses); here, such a day publishes no qualified figure even
# if one were present, and its longest block carries a label saying it is
# the longest continuous block and was not graded, so it cannot stand in for
# a qualified length.
BLOCK_LINE_METRIC = "block_qualify_hr_max"
BLOCK_LINE_FIELD = "hr_ceiling_for_qualifying"
BLOCK_LINE_INVALID_VALUE = "invalid"
_BLOCK_LINE_LABEL = (
    "the qualifying heart-rate line: a block counts when its own mean heart "
    "rate is at or below this")
_UNGRADED_LONGEST_LABEL = (
    "the longest continuous block, not a qualified one: the blocks cannot be "
    "graded, so no block is judged as qualifying or not")


def _leaf_block_line_invalid(value) -> bool:
    """Whether any ``block_line`` leaf under ``value`` says ``invalid``."""
    if isinstance(value, dict):
        return any(
            (child == BLOCK_LINE_INVALID_VALUE if key == "block_line"
             else _leaf_block_line_invalid(child))
            for key, child in value.items())
    if isinstance(value, list):
        return any(_leaf_block_line_invalid(child) for child in value)
    return False


def block_line_invalid(result) -> bool:
    """Whether a tool result says its blocks cannot be graded."""
    return _leaf_block_line_invalid(result)


def _note_block_line(block_lines: dict, result: dict, *, sequence) -> None:
    """Record the line a get_block_structure result states for its day."""
    day = _period_date(result.get("day"))
    value = result.get(BLOCK_LINE_FIELD)
    if (day is None or isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value) or value <= 0):
        return
    block_lines.setdefault(day, []).append((value, sequence))


def _block_line_facts(block_lines: dict) -> dict[str, dict]:
    """One line fact per run of asked-about days holding one line value."""
    runs: list[list | None] = []
    for day in sorted(block_lines):
        values = {value for value, _ in block_lines[day]}
        if len(values) != 1:
            runs.append(None)
            continue
        value = values.pop()
        last = runs[-1] if runs else None
        if last is not None and last[2] == value:
            last[1] = day
        else:
            runs.append([day, day, value, block_lines[day][0][1]])
    facts: dict[str, dict] = {}
    for run in runs:
        if run is None:
            continue
        start, end, value, sequence = run
        period = (start.isoformat() if start == end
                  else f"{start.isoformat()}:{end.isoformat()}")
        key = fact_key(BLOCK_LINE_METRIC, period, BLOCK_LINE_FIELD)
        facts[key] = {
            "key": key, "metric": BLOCK_LINE_METRIC, "period": period,
            "field": BLOCK_LINE_FIELD, "value": value, "unit": "bpm",
            "display": _display_value(value, unit="bpm"),
            "label": _BLOCK_LINE_LABEL,
            "source": {"sequence": sequence,
                       "path": f"$.result.{BLOCK_LINE_FIELD}"},
        }
    _add_period_label_facts(facts)
    return facts


def build_workout_facts(ledger: list[dict]) -> dict[str, dict]:
    """Build closed facts for the run-answering tools' per-session numbers.

    ``list_workouts``, ``get_run_form``, ``get_block_structure``, and
    ``get_briefing``'s workout focus each describe one workout session, not a
    metric series, so their numbers cannot carry a ``(metric, period)``
    identity and :func:`build_fact_set` excludes them by design. This
    publishes an allowlisted set of their fields instead, keyed by the
    workout's own identity (:func:`_workout_identity` --
    date, type, and a start time only where two sessions of one type share a
    date) -- duration, distance, energy, max heart rate, the session's own
    jog-minute count, and the longest continuous running block, wherever a
    call actually returned one. A field a tool did not return for a session
    is simply absent, never invented. Duplicate reports of the same
    workout/field publish only when their values agree, exactly as
    :func:`build_fact_set` handles duplicates -- see the module-level
    comment above ``_WORKOUT_TOOLS`` for the two fields this withholds by
    deliberate design, not by accident.

    Keying by date alone made any day with a second workout -- a walk beside
    the run, most days -- collide every field on that day into one withheld
    identity (health_advisor#469 follow-up). Type is what tells them apart.

    ``session_jog_minutes`` (from ``get_run_form``) is named apart from the
    vault's canonical ``jog_minutes`` metric on purpose: it counts jog
    buckets under ``running_form``'s own halves-comparison rule, which is a
    different classification from the one behind the published metric
    series (``get_impact_volume``), and the two can disagree. Publishing it
    under the metric's name would assert an agreement Python has not
    checked.

    ``get_block_structure``'s qualifying line is published here too, as the
    line facts described above ``_block_line_facts``; a day whose blocks
    cannot be graded publishes no qualified figure.
    """
    if not isinstance(ledger, list):
        return {}

    candidates: list[tuple[str, dict]] = []
    context_candidates: list[tuple[str, dict]] = []
    block_lines: dict[date, list[tuple[object, object]]] = {}
    for record in ledger:
        if (not isinstance(record, dict) or record.get("result_elided")
                or record.get("tool_name") not in _WORKOUT_TOOLS):
            continue
        result = record.get("result")
        if not isinstance(result, dict):
            continue
        tool_name = record["tool_name"]
        sequence = record.get("sequence")

        if tool_name == "list_workouts":
            rows = result.get("workouts")
            if not isinstance(rows, list):
                continue
            # Only list_workouts can return more than one session of the
            # same type on the same date (two walks, two runs); add a start
            # time to break that tie, and only for the rows that need it, so
            # a day's single run still keys identically to what
            # get_run_form/get_block_structure/get_briefing publish for it.
            type_counts: dict[tuple, int] = {}
            for row in rows:
                if isinstance(row, dict):
                    dkey = (row.get("date"), row.get("type"))
                    type_counts[dkey] = type_counts.get(dkey, 0) + 1
            for row_index, row in enumerate(rows):
                if not isinstance(row, dict):
                    continue
                dkey = (row.get("date"), row.get("type"))
                start_time = (row.get("start_time_local")
                             if type_counts.get(dkey, 0) > 1 else None)
                workout = _workout_identity(
                    row.get("date"), row.get("type"), start_time)
                candidates.extend(_workout_row_candidates(
                    row, workout, sequence=sequence,
                    path_prefix=f"$.result.workouts[{row_index}]"))
                context_candidates.extend(_workout_context_candidates(
                    row, workout, sequence=sequence,
                    path_prefix=f"$.result.workouts[{row_index}]"))

        elif tool_name == "get_run_form":
            if result.get("mode") != "session" or not result.get("found"):
                continue
            # get_run_form only ever describes a running session.
            workout = _workout_identity(result.get("date"), "running")
            efficiency = result.get("efficiency_change")
            if isinstance(efficiency, dict) and efficiency.get("status") == "ok":
                candidate = _workout_candidate(
                    workout, "session_jog_minutes",
                    efficiency.get("jog_minutes"), "min", sequence=sequence,
                    path="$.result.efficiency_change.jog_minutes")
                if candidate is not None:
                    candidates.append(candidate)

        elif tool_name == "get_block_structure":
            day = result.get("day")
            sessions = result.get("sessions")
            sessions = sessions if isinstance(sessions, list) else []
            ungraded = block_line_invalid(result)
            _note_block_line(block_lines, result, sequence=sequence)
            # The day-level "best across sessions" fields belong to exactly
            # one session's type; only safe to name when that is unambiguous
            # (one session that day). A multi-session day withholds these
            # two rather than guessing whose block it was.
            if len(sessions) == 1 and isinstance(sessions[0], dict):
                solo_workout = _workout_identity(
                    day, sessions[0].get("workout_type"))
                for raw_field, unit in (("longest_block_min", "min"),
                                        ("qualified_block_min", "min")):
                    # Blocks that cannot be graded publish no qualified
                    # figure at all, whatever the result carries.
                    if ungraded and raw_field == "qualified_block_min":
                        continue
                    candidate = _workout_candidate(
                        solo_workout, raw_field, result.get(raw_field), unit,
                        sequence=sequence, path=f"$.result.{raw_field}")
                    if candidate is not None:
                        if ungraded:
                            candidate[1]["label"] = _UNGRADED_LONGEST_LABEL
                        candidates.append(candidate)
            for session_index, session in enumerate(sessions):
                if not isinstance(session, dict):
                    continue
                workout = _workout_identity(day, session.get("workout_type"))
                candidate = _workout_candidate(
                    workout, "avg_heart_rate",
                    session.get("avg_hr_session"), "bpm",
                    sequence=sequence,
                    path=f"$.result.sessions[{session_index}]"
                         ".avg_hr_session")
                if candidate is not None:
                    candidates.append(candidate)

        elif tool_name == "get_briefing":
            # See the module-level comment above _WORKOUT_TOOLS: this tool's
            # only numeric fields duplicate list_workouts at a coarser
            # rounding, so nothing from it is republished here today.
            continue

    published = _publish_unambiguous(candidates)
    # Context describes a workout the closed set already speaks about; it never
    # makes a workout appear on its own.
    named = {fact.get("workout") for fact in published.values()}
    published.update({
        key: fact
        for key, fact in _publish_unambiguous(context_candidates).items()
        if fact.get("workout") in named})
    published.update(_workout_date_facts(published))
    published.update(_block_line_facts(block_lines))
    return published


def _workout_date_facts(published: dict[str, dict]) -> dict[str, dict]:
    """One ``date`` fact per published workout: the day it happened.

    A workout is named by its date and type, and the model has no metric
    period label for it, so a sentence about a run ("On Aug 25 you ran 6.08
    miles") had no slot for the date and lost it ("On  6.08 miles", census
    class E). The date is already in the workout's identity; Python publishes
    it in the form every other date on the ask path takes ("Tue Aug 25").
    """
    out: dict[str, dict] = {}
    for fact in published.values():
        workout = fact.get("workout")
        day = _period_date(str(workout).split("|")[0]) if workout else None
        if day is None:
            continue
        key = workout_fact_key(workout, "date")
        if key in out:
            continue
        label = _short_period_day(day)
        out[key] = {
            "key": key, "workout": workout, "field": "date",
            "value": day.isoformat(), "unit": None, "display": label,
            "source": {"sequence": (fact.get("source") or {}).get("sequence"),
                       "workout": workout},
        }
    return out


# --- get_briefing's own figures (health_advisor#525) ------------------------
#
# get_briefing is the natural first tool for a broad question ("tell me
# about my health"), and its rich payload (highlights, readiness, long_term,
# movers, talking_points...) published nothing at all before this: a
# briefing-only turn had an empty fact set, and the model narrated the
# emptiness as "you have no recorded health data" while every gate passed (0
# figures, 0 claims, nothing to contradict) -- "absence is not a fact" again.
#
# Two leaves are published here, each keyed through the ordinary
# (metric, period, field) identity so they flow through the same
# ``_publish_unambiguous`` agreement/conflict machinery as every other fact:
#
# * ``highlights`` -- a real catalogue metric's all-time-high value, on the
#   single day it happened. No other tool publishes this exact field for a
#   single-day period, so this can never collide with (or be withheld
#   against) a range-scoped figure for the same metric.
# * ``long_term``'s ``this_month_avg`` -- a metric's rolling 30-day mean. The
#   window is recomputed independently here from ``as_of`` via
#   ``metrics.parse_period("30d", ...)``, the same spec ``analysis.long_term``
#   itself uses (kept in sync by ``_BRIEFING_LONGTERM_WINDOW_SPEC`` below --
#   if that tool's window ever changes, this must too). The field name
#   (``briefing_month_avg``) is distinct from any other tool's field name for
#   the same metric (e.g. ``summarize_metric``'s ``mean``), so even a
#   coincidentally identical window can never collide with, or be silently
#   withheld against, a sibling tool's figure.
#
# Deliberately NOT published, and not merely left for later:
#
# * ``readiness.score``/``band`` -- the daily 0-100 composite that
#   ``get_weekly_readiness`` explicitly retired at the Week 7 review ("both
#   reachable bands licensed the same session"); publishing it here would put
#   the retired headline number back as a citable fact through a different
#   door.
# * ``readiness.components`` (the per-input hrv/rhr/sleep 0-100 subscores) --
#   tried in an earlier version of this fix and reverted after a live
#   rendering: a distinctive pseudo-metric label (``briefing_readiness_rhr``)
#   stops a KEY collision, but does not stop the MODEL reading a bare number
#   next to "resting heart rate" as the physiological reading. A live sample
#   narrated "a resting heart rate of {fact|metric=briefing_readiness_rhr|...}"
#   -- rendering a 0-100 subscore, e.g. 54, as if it were a bpm figure. There
#   is no field name that changes what the surrounding PROSE claims once the
#   model chooses the sentence; excluding the leaf is the only fix that holds.
# * ``long_term``'s ``vs_3mo``/``vs_6mo``/``vs_12mo`` -- two problems, not
#   one. First, semantics: ``analysis.long_term`` (~line 1689 there) compares
#   this month's mean against the single 30-day window ending 90/180/365 days
#   ago -- one comparator month, not a 3/6/12-month AVERAGE -- but a live
#   sample narrated it as "above your three-month average" regardless, and
#   nothing in the raw figure makes the comparison window visible for a
#   template to phrase correctly. Second, display: the value is a bare
#   percent-change number with no sign convention or ``%`` marker recorded
#   anywhere in the payload, so it rendered as bare digits ("59.18 above your
#   three-month average") -- inventing a display convention for it here,
#   with no percent-change rendering precedent to match (``summarize_metric``'s
#   own ``delta_pct`` isn't unit-rendered either -- see ``_is_percent_change_field``
#   and its callers), would be guessing rather than following an existing
#   convention. Left unpublished until ``analysis.long_term`` itself names the
#   comparator window and a percent display convention exists to follow.
# * ``movers``/``talking_points`` -- left for a follow-up issue; not needed to
#   resolve any of the four sample denials in #525.
_BRIEFING_HIGHLIGHT_FIELD = "all_time_high"
_BRIEFING_LONGTERM_WINDOW_SPEC = "30d"
_BRIEFING_LONGTERM_FIELD = "briefing_month_avg"


def _briefing_highlight_candidates(result: dict, *,
                                   sequence) -> list[tuple[str, dict]]:
    highlights = result.get("highlights")
    if not isinstance(highlights, list):
        return []
    out: list[tuple[str, dict]] = []
    for index, item in enumerate(highlights):
        if not isinstance(item, dict):
            continue
        metric, value, day = (item.get("metric"), item.get("value"),
                              item.get("date"))
        if (not isinstance(metric, str) or not metric.strip()
                or not isinstance(value, (int, float))
                or isinstance(value, bool) or _period_date(day) is None):
            continue
        try:
            key = fact_key(metric, day, _BRIEFING_HIGHLIGHT_FIELD)
        except (TypeError, ValueError):
            continue
        unit = normalize.canonical_unit(metric, None)
        out.append((key, {
            "key": key, "metric": metric, "period": day,
            "field": _BRIEFING_HIGHLIGHT_FIELD, "value": value, "unit": unit,
            "display": _display_value(value, unit=unit),
            "source": {"sequence": sequence,
                       "path": f"$.result.highlights[{index}].value"},
        }))
    return out


def _briefing_longterm_candidates(result: dict, *,
                                  sequence) -> list[tuple[str, dict]]:
    """``this_month_avg`` only -- see the module comment above for why the
    ``vs_3mo``/``vs_6mo``/``vs_12mo`` comparison fields stay unpublished."""
    rows = result.get("long_term")
    as_of = result.get("as_of")
    if not isinstance(rows, list) or _period_date(as_of) is None:
        return []
    window_start, window_end = metrics.parse_period(
        _BRIEFING_LONGTERM_WINDOW_SPEC, as_of)
    period = f"{window_start}:{window_end}"
    out: list[tuple[str, dict]] = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        metric = row.get("metric")
        value = row.get("this_month_avg")
        if (not isinstance(metric, str) or not metric.strip()
                or not isinstance(value, (int, float))
                or isinstance(value, bool)):
            continue
        unit = row.get("unit") or normalize.canonical_unit(metric, None)
        try:
            key = fact_key(metric, period, _BRIEFING_LONGTERM_FIELD)
        except (TypeError, ValueError):
            continue
        out.append((key, {
            "key": key, "metric": metric, "period": period,
            "field": _BRIEFING_LONGTERM_FIELD, "value": value, "unit": unit,
            "display": _display_value(value, unit=unit),
            "source": {"sequence": sequence,
                       "path": f"$.result.long_term[{index}].this_month_avg"},
        }))
    return out


def build_briefing_facts(ledger: list[dict]) -> dict[str, dict]:
    """Publish ``get_briefing``'s own citable figures (health_advisor#525).

    See the module comment above this function for exactly which leaves
    publish and why the excluded ones (the daily composite readiness score,
    and every ``workout_focus`` field) stay out. Duplicate reports of the
    same key publish only when their values agree, exactly like every other
    builder in this module.
    """
    if not isinstance(ledger, list):
        return {}
    candidates: list[tuple[str, dict]] = []
    for record in ledger:
        if (not isinstance(record, dict) or record.get("result_elided")
                or record.get("tool_name") != "get_briefing"):
            continue
        result = record.get("result")
        if not isinstance(result, dict):
            continue
        sequence = record.get("sequence")
        candidates.extend(_briefing_highlight_candidates(
            result, sequence=sequence))
        candidates.extend(_briefing_longterm_candidates(
            result, sequence=sequence))
    return _publish_unambiguous(candidates)


# --- declared facts: a tool result names its own publishable leaves --------
#
# (health_advisor#557.) ``build_fact_set`` publishes only metric-owned leaves,
# ``build_briefing_facts`` and ``build_workout_facts`` each name one tool's
# fields, and both skip a leaf with no metric identity. A tool the engine has
# never heard of -- a host tool registered through ``llm.register_tools`` --
# therefore publishes nothing, however citable its result is, and its answer
# degrades to "nothing I can quote" (a fitness plan's session titles and
# minute targets were exactly this).
#
# The convention is deliberately dumb: a tool result may carry a top-level
# ``publishable_facts`` list, and every well-formed entry becomes one fact.
# The engine knows nothing about what the entry means. The TOOL, which is
# Python and owns the truth, decides what is worth publishing and states what
# each entry is in its ``label``; the engine only enforces shape:
#
#   {"id": <stable string, unique within the tool's own vocabulary>,
#    "label": <one plain sentence saying what the value is>,
#    "value": <a non-empty string, or a finite number>,
#    "unit": <optional unit for a number>}
#
# The fact key is ``pub:<id>``. Duplicate ids publish only when their values
# agree, like every other builder here (:func:`_publish_unambiguous`). A
# malformed entry is skipped, never repaired, and an oversized string is
# skipped rather than truncated: a clipped title would be a wrong fact.
#
# A numeric entry may also carry ``"display"``: the tool's own rendering of
# the number (a metric's change as "-18 min" rather than "-0.3" hours). It
# must be a non-empty string under the label limit; any other display makes
# the entry malformed. Without it the engine renders the number from its unit.
#
# An entry may also name ``"restates": "$.result.<path>"`` (or a list of up
# to four): the leaves of the SAME result whose figure it publishes (a tool
# states a count once in its rows and once here). The builder resolves each
# path itself and keeps the entry only when a numeric leaf holds exactly the
# declared number and a string leaf (the tool's presentation of it) equals
# the fact's display exactly; the paths then join the fact's
# ``source.paths``, so provenance names the leaves a reader sees, not only
# the list entry. A path that does not resolve, or a leaf that disagrees,
# makes the entry malformed and it is skipped (consumer #578): the engine
# never trusts a tool's claim about its own result.
DECLARED_FACTS_RESULT_KEY = "publishable_facts"
_DECLARED_KEY_PREFIX = "pub:"
_DECLARED_MAX_PER_RESULT = 400
_DECLARED_MAX_ID = 200
_DECLARED_MAX_TEXT = 320
_DECLARED_PACE_UNITS = frozenset({"min/mi", "min/km"})


def declared_fact_key(fact_id: str) -> str:
    """The exact placeholder key for one declared fact id."""
    return _DECLARED_KEY_PREFIX + quote(str(fact_id), safe="-_.~:/")


_DECLARED_MAX_RESTATES = 4
_MISSING = object()


def _declared_leaf(result, path):
    """The leaf ``path`` names in ``result``, or ``_MISSING``."""
    if not isinstance(path, str) or len(path) > _DECLARED_MAX_TEXT:
        return _MISSING
    parts = _path_parts(path)
    # The parse must account for every character, or a path such as
    # "$.result.a b" would resolve to a prefix of what it names.
    if not parts or _json_path(tuple(parts)) != path:
        return _MISSING
    node = result
    for part in parts:
        if isinstance(part, int) and isinstance(node, list) \
                and 0 <= part < len(node):
            node = node[part]
        elif isinstance(part, str) and isinstance(node, dict) and part in node:
            node = node[part]
        else:
            return _MISSING
    return node


def _declared_restated_paths(item: dict, result,
                             display: str) -> list[str] | None | bool:
    """The verified ``restates`` paths of one numeric entry.

    ``restates`` is one path or a list of up to four. A numeric leaf must hold
    exactly the declared number; a string leaf (a tool's presentation of that
    number) must equal the fact's display exactly. Returns ``None`` when the
    entry names none, the paths when every one verifies, and ``False`` when
    any is malformed, unresolvable or disagreeing.
    """
    named = item.get("restates")
    if named is None:
        return None
    value = item.get("value")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    paths = [named] if isinstance(named, str) else named
    if (not isinstance(paths, list) or not paths
            or len(paths) > _DECLARED_MAX_RESTATES
            or len(set(map(str, paths))) != len(paths)):
        return False
    for path in paths:
        leaf = _declared_leaf(result, path)
        if isinstance(leaf, str):
            if leaf != display:
                return False
        elif (isinstance(leaf, bool) or not isinstance(leaf, (int, float))
                or leaf != value):
            return False
    return list(paths)


def _declared_candidate(item, *, index: int, sequence,
                        result=None) -> tuple[str, dict] | None:
    if not isinstance(item, dict):
        return None
    fact_id, label = item.get("id"), item.get("label")
    value, unit = item.get("value"), item.get("unit")
    for text, limit in ((fact_id, _DECLARED_MAX_ID),
                        (label, _DECLARED_MAX_TEXT)):
        if (not isinstance(text, str) or not text.strip()
                or len(text) > limit
                or any(ord(char) < 32 for char in text)):
            return None
    if unit is not None and (not isinstance(unit, str) or not unit.strip()):
        return None
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, str):
        if (not value.strip() or len(value) > _DECLARED_MAX_TEXT
                or any(ord(char) < 32 for char in value)):
            return None
        display = value
    elif isinstance(value, (int, float)):
        if not math.isfinite(value):
            return None
        # A pace in minutes per distance reads as a clock-style pace
        # ("10:36 min/mi"); "10.6" would read as ten minutes six seconds.
        display = (_pace_display(value, unit)
                   if unit in _DECLARED_PACE_UNITS and value > 0
                   else _display_value(value, unit=unit))
        given = item.get("display")
        if given is not None:
            if (not isinstance(given, str) or not given.strip()
                    or len(given) > _DECLARED_MAX_TEXT
                    or any(ord(char) < 32 for char in given)):
                return None
            display = given
    else:
        return None
    restated = _declared_restated_paths(item, result, display)
    if restated is False:
        return None
    key = declared_fact_key(fact_id)
    source = {"sequence": sequence,
              "path": f"$.result.{DECLARED_FACTS_RESULT_KEY}[{index}].value"}
    if restated is not None:
        source["paths"] = restated
    return key, {
        "key": key, "label": label, "value": value, "unit": unit,
        "display": display,
        "source": source,
    }


def build_declared_facts(ledger: list[dict]) -> dict[str, dict]:
    """Publish every well-formed ``publishable_facts`` entry in the ledger.

    Only a successful, non-elided record's own ``result`` is read -- never
    ``arguments`` -- and only the result's top-level list. See the module
    comment above for the entry shape and why the engine attaches no meaning
    to it.
    """
    if not isinstance(ledger, list):
        return {}
    candidates: list[tuple[str, dict]] = []
    for record in ledger:
        if not isinstance(record, dict) or record.get("result_elided"):
            continue
        result = record.get("result")
        if not isinstance(result, dict):
            continue
        entries = result.get(DECLARED_FACTS_RESULT_KEY)
        if not isinstance(entries, list):
            continue
        for index, item in enumerate(entries[:_DECLARED_MAX_PER_RESULT]):
            candidate = _declared_candidate(
                item, index=index, sequence=record.get("sequence"),
                result=result)
            if candidate is not None:
                candidates.append(candidate)
    return _publish_unambiguous(candidates)


_DECLARED_GUIDANCE_TEMPLATE = (
    "LABELLED FACTS: keys beginning `pub:` are copied exactly like any other "
    "key, for example {%s}. Each carries a `label` saying what its value is; "
    "use a value only for what its label says."
)


def declared_facts_guidance(facts: dict[str, dict]) -> str:
    """Tell the model how to use declared facts, when there are any."""
    for key in sorted(facts or {}):
        if key.startswith(_DECLARED_KEY_PREFIX):
            return _DECLARED_GUIDANCE_TEMPLATE % key
    return ""


# --- a Python-owned status when data exists but nothing published it -------
#
# (health_advisor#525, item 2.) A closed fact set can go quiet for a
# perfectly good reason (a genuinely thin vault) or a bad one (this turn's
# tools returned real data, but none of it cleared the bar to publish -- the
# defect this issue is about). The model cannot tell those apart from inside
# the closed set; only Python, which saw the raw ledger, can. When it can,
# this publishes a status fact naming specific follow-up tools, in exactly
# the same shape as ``build_evidence_status_fact`` and ``cold_start``'s
# ``status``/``status_text`` leaves: a Python-owned sentence the model is
# told to use verbatim, never a claim it is left to invent in its own words.
_GATHERED_DATA_STATUS_KEY = "status:gathered_data_uncited"

# The sentence a user reads. It is the fact's ``display``, and interpolation
# copies a display verbatim into the answer, so this text IS user-facing: it
# must read as an answer, never as an instruction to the model, and must name
# no internal tool (health_advisor#557, where the earlier wording -- "Do not
# say the vault has no data ... follow-up tool such as summarize_metric" --
# was repeated to a user and passed every gate). The steering that tells the
# model to use it lives in :func:`gathered_data_status_guidance`, never here.
_GATHERED_DATA_STATUS_SENTENCE = (
    "Your data is on file, but nothing this lookup returned could be quoted "
    "as a specific figure. Ask about one measure, such as your resting "
    "heart rate, and name the period you care about, and I can give you a "
    "number."
)


def build_gathered_data_status_fact(*, ledger_has_data: bool,
                                    figures_published: bool,
                                    tool_names=()) -> dict[str, dict]:
    """Publish a status fact iff this turn gathered data but published none.

    ``ledger_has_data`` and ``figures_published`` are supplied by the caller
    (``chat._ledger_has_successful_data`` and whether the metric/attachment/
    workout/briefing/declared fact builders returned anything), not
    recomputed here -- this module has no ledger-walking helper of its own
    for "did a tool return real data" and must not grow a second one that can
    drift from the caller's (``_has_nonempty_result_data``'s "a {count:0}
    response is not evidence" rule is exactly the kind of judgment call that
    belongs in one place). ``figures_published`` deliberately excludes
    citation and status facts: a turn that published only an evidence
    citation, or only this status fact itself, has still published no figure.

    ``tool_names`` is accepted for call-site compatibility and deliberately
    unused: the sentence names no tool (#557).
    """
    del tool_names
    if not ledger_has_data or figures_published:
        return {}
    return {_GATHERED_DATA_STATUS_KEY: {
        "key": _GATHERED_DATA_STATUS_KEY,
        "display": _GATHERED_DATA_STATUS_SENTENCE,
        "value": "data_gathered_not_cited",
    }}


_GATHERED_DATA_GUIDANCE_TEMPLATE = (
    "DATA STATUS: this turn's tools returned data, but nothing met the "
    "bar to cite as a figure. Use {%s} as the sentence saying so; "
    "never state or imply that the vault has no data."
)


def gathered_data_status_guidance(facts: dict[str, dict]) -> str:
    """Instruct the model to narrate the gathered-data status verbatim.

    Mirrors :func:`cold_start_guidance`'s pattern: a status leaf is
    meaningless unless the model is told it exists and that it must be
    quoted, not paraphrased. This text is model-facing steering and is
    registered in :data:`STEERING_TEXTS` so ``steering.leak`` rejects any
    narration that repeats it.
    """
    if not isinstance(facts, dict) or _GATHERED_DATA_STATUS_KEY not in facts:
        return ""
    return _GATHERED_DATA_GUIDANCE_TEMPLATE % _GATHERED_DATA_STATUS_KEY


# consumer #685 (last Done-when line). get_block_structure, get_impact_volume
# and get_run_form publish null plus a leaf ``samples`` for a session or day
# whose minute-by-minute data is not measurable: "not_synced" (watch data not
# in the vault yet) or "not_recorded" (indoor or machine session, never
# recorded). Under the closed fact set nothing carries that state, so the model
# could only say "0 min" or "no data". These two status facts carry it, with
# the same shape and steering as the gathered-data status above.
_SAMPLES_STATUS_KEY = "status:samples_not_synced"
_SAMPLES_NOT_RECORDED_KEY = "status:samples_not_recorded"

_SAMPLES_NOT_SYNCED_SENTENCE = (
    "That session's minute-by-minute data hasn't synced to your vault yet, so "
    "its continuous blocks and jog minutes can't be measured. They'll be "
    "measured once your watch finishes syncing."
)
_SAMPLES_NOT_RECORDED_SENTENCE = (
    "That session was recorded indoors or on a machine, which records no "
    "minute-by-minute distance, so its continuous blocks and jog minutes can't "
    "be measured."
)
# Ledger ``samples`` value -> (fact key, user-facing sentence).
_SAMPLES_STATUSES = (
    ("not_synced", _SAMPLES_STATUS_KEY, _SAMPLES_NOT_SYNCED_SENTENCE),
    ("not_recorded", _SAMPLES_NOT_RECORDED_KEY,
     _SAMPLES_NOT_RECORDED_SENTENCE),
)


def _leaf_samples_values(value, found: set) -> None:
    """Collect every leaf ``samples`` string under ``value``, at any depth."""
    if isinstance(value, dict):
        for key, child in value.items():
            if key == "samples" and isinstance(child, str):
                found.add(child)
            else:
                _leaf_samples_values(child, found)
    elif isinstance(value, list):
        for child in value:
            _leaf_samples_values(child, found)


def build_samples_status_facts(ledger) -> dict[str, dict]:
    """Publish each samples status fact iff some result carries that value.

    Walks every non-elided ledger record's ``result`` at any depth (dicts and
    lists), so a session nested in ``sessions[0]`` is found as readily as one at
    the top level. A status is published once, whatever the number of sessions
    carrying it: the sentence describes the state, not a count.
    """
    if not isinstance(ledger, list):
        return {}
    seen: set = set()
    for record in ledger:
        if not isinstance(record, dict) or record.get("result_elided"):
            continue
        _leaf_samples_values(record.get("result"), seen)
    out: dict[str, dict] = {}
    for value, key, sentence in _SAMPLES_STATUSES:
        if value in seen:
            out[key] = {"key": key, "display": sentence, "value": value}
    return out


_SAMPLES_GUIDANCE_TEMPLATE = (
    "SAMPLES STATUS: one of this turn's sessions has minute-by-minute data "
    "that is not measurable yet. Use {%s} as the sentence saying so; never "
    "state a 0 for that session's blocks or jog minutes."
)


def samples_status_guidance(facts: dict[str, dict]) -> str:
    """Instruct the model to narrate a samples status verbatim, per key.

    Registered in :data:`STEERING_TEXTS` alongside the gathered-data guidance.
    Returns one line per samples status fact present, or "" when there is none.
    """
    if not isinstance(facts, dict):
        return ""
    lines = [_SAMPLES_GUIDANCE_TEMPLATE % key
             for _, key, _ in _SAMPLES_STATUSES if key in facts]
    return "\n".join(lines)


# Blocks that cannot be graded: a result marked ``block_line: "invalid"``
# (the stored line history cannot be read). Lengths are still measured; no
# block is qualified or not. Same shape and steering as the samples statuses.
_BLOCK_LINE_STATUS_KEY = "status:blocks_cannot_be_graded"
_BLOCK_LINE_STATUS_SENTENCE = (
    "Your blocks can't be graded right now: the stored qualifying heart-rate "
    "line needs correcting, so no block is judged as qualifying or not. Their "
    "lengths are still measured.")


def build_block_line_status_facts(ledger) -> dict[str, dict]:
    """Publish the cannot-be-graded status iff some result carries it."""
    if not isinstance(ledger, list):
        return {}
    for record in ledger:
        if (isinstance(record, dict) and not record.get("result_elided")
                and block_line_invalid(record.get("result"))):
            return {_BLOCK_LINE_STATUS_KEY: {
                "key": _BLOCK_LINE_STATUS_KEY,
                "display": _BLOCK_LINE_STATUS_SENTENCE,
                "value": "blocks_cannot_be_graded",
            }}
    return {}


_BLOCK_LINE_GUIDANCE_TEMPLATE = (
    "BLOCK GRADING STATUS: this turn's blocks cannot be graded. Use {%s} as "
    "the sentence saying so; never say a block qualified or did not, and "
    "never call a block length a qualified one."
)


def block_line_status_guidance(facts: dict[str, dict]) -> str:
    """Instruct the model to narrate the cannot-be-graded status verbatim."""
    if not isinstance(facts, dict) or _BLOCK_LINE_STATUS_KEY not in facts:
        return ""
    return _BLOCK_LINE_GUIDANCE_TEMPLATE % _BLOCK_LINE_STATUS_KEY


def citation_fact_key(sequence, doc_id: str, chunk_ix) -> str:
    """Return the exact slot key for one Python-retrieved passage."""
    enc = lambda value: quote(str(value), safe="-_.~:")
    return _CITE_PREFIX + "|".join((
        "sequence=" + enc(sequence), "doc_id=" + enc(doc_id),
        "chunk_ix=" + enc(chunk_ix)))


_AUTHOR_INITIALS_RE = re.compile(r"^[A-Z]{1,3}\.?$")


def _citation_author_surname(entry: str) -> str:
    """Return one PubMed-style author entry's surname.

    The corpus's ``authors`` string is comma-separated PubMed style,
    ``"Surname Initials, Surname Initials, ... ."``. This drops a trailing
    initials token (1-3 uppercase letters, optional period, e.g. ``SJ``,
    ``E.``, ``ERM``) from one entry; an entry with no such token -- an
    organisation, e.g. ``World Health Organization`` -- is kept whole.
    Surnames may themselves be multi-word and non-ASCII (``Sáez de
    Villarreal E.`` -> ``Sáez de Villarreal``).
    """
    tokens = entry.split(" ")
    if len(tokens) > 1 and _AUTHOR_INITIALS_RE.match(tokens[-1]):
        return " ".join(tokens[:-1]).strip()
    return entry.strip()


def _citation_author_short(authors) -> str:
    """Return the short author form for a citation display string.

    1 surname -> ``First``; 2 -> ``First and Second``; 3+ ->
    ``First et al.``. Empty (no authors at all) returns ``""``, which the
    caller treats as "omit the author part and its trailing comma".
    """
    if not authors:
        return ""
    text = str(authors).strip()
    if text.endswith("."):
        text = text[:-1]
    surnames = [
        surname for surname in (
            _citation_author_surname(part.strip())
            for part in text.split(",") if part.strip())
        if surname
    ]
    if not surnames:
        return ""
    if len(surnames) == 1:
        return surnames[0]
    if len(surnames) == 2:
        return f"{surnames[0]} and {surnames[1]}"
    return f"{surnames[0]} et al."


def _citation_url(doi, pmid) -> str | None:
    """Return a citation's markdown link destination, or ``None``.

    A DOI wins when both are present. ``quote`` never touches letters,
    digits or ``_.-~`` regardless of ``safe``, so passing ``safe="/"`` keeps
    a DOI's slashes AND its periods literal while percent-encoding anything
    else that would break a markdown link destination -- at least space,
    ``(``, ``)``, ``<``, ``>``.
    """
    if doi:
        return "https://doi.org/" + quote(str(doi), safe="/")
    if pmid:
        return f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
    return None


def _citation_display(title, authors, year, doi, pmid) -> str:
    """Return the Python-built markdown citation string for one passage.

    ``[<title> — <author short>, <year>](<url>)``: a markdown link when a
    DOI or PMID resolves a URL, else the bracketed text alone. The title
    has one trailing "." stripped if present, and any "[" or "]" in it is
    backslash-escaped so the link text cannot break out of its own span.
    """
    text = str(title)
    if text.endswith("."):
        text = text[:-1]
    text = text.replace("[", "\\[").replace("]", "\\]")

    author_short = _citation_author_short(authors)
    has_year = year is not None
    if author_short and has_year:
        bracket_text = f"{text} — {author_short}, {year}"
    elif author_short:
        bracket_text = f"{text} — {author_short}"
    elif has_year:
        bracket_text = f"{text}, {year}"
    else:
        bracket_text = text

    url = _citation_url(doi, pmid)
    if url:
        return f"[{bracket_text}]({url})"
    return f"[{bracket_text}]"


def build_citation_facts(ledger: list[dict]) -> dict[str, dict]:
    """Build closed citation slots from parent-returned retrieval results."""
    facts = {}
    for record in ledger if isinstance(ledger, list) else ():
        if (not isinstance(record, dict)
                or record.get("tool_name") != "cite"
                or record.get("result_elided")):
            continue
        result = record.get("result")
        if not isinstance(result, dict) or not isinstance(result.get("passages"), list):
            continue
        for passage in result["passages"]:
            if not isinstance(passage, dict):
                continue
            doc_id = passage.get("doc_id")
            chunk_ix = passage.get("chunk_ix")
            span = passage.get("span")
            version = result.get("corpus_version")
            if (not isinstance(doc_id, str) or not doc_id.strip()
                    or not isinstance(chunk_ix, int)
                    or not isinstance(span, str) or not span.strip()
                    or version is None):
                continue
            display = _citation_display(
                passage.get("title") or doc_id, passage.get("authors"),
                passage.get("year"), passage.get("doi"), passage.get("pmid"))
            key = citation_fact_key(record.get("sequence"), doc_id, chunk_ix)
            facts[key] = {
                "key": key,
                "display": display,
                "source": {
                    "doc_id": doc_id, "chunk_ix": chunk_ix, "span": span,
                    "corpus_version": version,
                },
            }
    return facts


_EVIDENCE_STATUS_KEY = "evidence:status"
_EVIDENCE_STATUS_DEFAULT_SENTENCE = (
    "No evidence search ran for this question, so I have no source to cite.")
_EVIDENCE_STATUS_SENTENCES = {
    "out_of_corpus_domain": (
        "This question is outside the topics my evidence library covers, so "
        "I have no source to cite for it."),
    "corpus_domain_unverified": (
        "I could not check whether my evidence library covers this "
        "question, so I have no source to cite for it."),
}


def build_evidence_status_fact(status: str | None) -> dict[str, dict]:
    """Publish the Python-decided reason ``cite`` is withheld this turn.

    ``status`` comes from ``analyst_corpus.evidence_gate`` (#394 step 2,
    decision brief 2026-09-25): a corpus is configured, but this turn's
    QUESTION either failed the domain-vocabulary check
    (``"out_of_corpus_domain"``) or the corpus carries no built lexicon to
    check against (``"corpus_domain_unverified"``, the fail-closed case).
    ``None`` -- no corpus configured at all, or the question passed and
    `cite` is present -- publishes nothing, exactly as an unconfigured
    corpus published nothing before this feature existed.

    This follows the same "absence is not a fact" shape as
    :func:`cold_start_guidance`'s ``status``/``status_text`` leaves: a
    surface that has gone quiet must say so in a Python-owned sentence
    instead of leaving the model to assert -- or worse, invent evidence for
    -- the claim in its own words. Unlike a cold-start leaf this is not tied
    to any ledger record (the gate runs before the loop, on the question
    alone), so it is merged into the fact set directly rather than
    harvested from the ledger.
    """
    if not status:
        return {}
    return {
        _EVIDENCE_STATUS_KEY: {
            "key": _EVIDENCE_STATUS_KEY,
            # A display is interpolated verbatim into the answer, so it is
            # a sentence a user can read, never the internal status token
            # (health_advisor#557); the token stays in ``value``.
            "display": _EVIDENCE_STATUS_SENTENCES.get(
                status, _EVIDENCE_STATUS_DEFAULT_SENTENCE),
            "value": status,
        },
    }


def render_fact_set(facts: dict[str, dict]) -> str:
    """Render facts for the final model turn in deterministic JSON."""
    return json.dumps(facts or {}, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), default=str)


_COLD_START_GUIDANCE_HEAD = (
    "COLD-START REFUSAL GUIDANCE: when a surface is refusing, use its "
    "Python-owned status_text placeholder as the sentence to state the "
    "measured start and current day."
)
_COLD_START_GUIDANCE_LINE = (
    "- %s: use {%s} as the sentence stating "
    "why this surface is refusing; do not replace it with a "
    "generic 'unavailable' paraphrase."
)


def cold_start_guidance(facts: dict[str, dict]) -> str:
    """Describe how a refusal surface must use its published status sentence."""
    grouped: dict[str, dict[str, str]] = {}
    for key, fact in (facts or {}).items():
        path = fact.get("path", key) if isinstance(fact, dict) else key
        match = _COLD_START_PATH_RE.fullmatch(str(path))
        if not match:
            continue
        grouped.setdefault(match.group(1), {})[match.group(2)] = str(key)

    lines = []
    for surface in sorted(grouped):
        leaves = grouped[surface]
        status_key = leaves.get("status")
        status_value = (facts.get(status_key, {}).get("value")
                        if status_key else None)
        if status_value not in _COLD_START_REFUSAL_STATUSES:
            continue
        status_text = leaves.get("status_text")
        if status_text:
            lines.append(_COLD_START_GUIDANCE_LINE % (surface, status_text))
    if not lines:
        return ""
    return _COLD_START_GUIDANCE_HEAD + "\n" + "\n".join(lines)


# --- Model-authored numbers (health_advisor#558, class G) -----------------------
#
# "Python owns the truth" means no number reaches a user unless Python put it
# there. Two doors stayed open on the ask path after the digit scan:
#
#   1. ``{advice:...}`` admits any digits, so "Start with 2-3 short runs per
#      week, increasing each run by 5-10 minutes weekly" and "Aim for a bedtime
#      window of about 30 minutes" passed verification. Neither figure is
#      published by any tool; both prescribe training or sleep the plan owns.
#   2. A number SPELLED as a word ("a total of eight sessions") is not a digit,
#      so the digit scan never saw it.
#
# ``scan_template(..., unbacked_numbers=True)`` closes both. The ask path turns
# it on; the weekly review, which has its own vocabulary gate, does not.
#
# THE RULE. In model-written text -- prose outside a slot, and the inside of an
# advice slot alike -- a number, digit or spelled, is refused unless it is one
# of these:
#   * a strength-exercise prescription: a quantity attached to sets, reps,
#     repetitions, rounds, circuits or seconds ("3 sets of 8 to 12 reps",
#     "60-90 seconds", "3x10"). This is the one quantity class the advice-to-
#     circuit flow types into a plan (its bounds are sets, reps, rest, time,
#     rounds), it is not a jog-minute dial, and no tool could publish it.
#     SCOPED (health_advisor#558, decided 2026-09-30): the exemption holds
#     only when the question or the published facts involve strength work or
#     the plan -- see ``strength_or_plan_context``. Anywhere else the same
#     phrase is a number the model invented, and is refused like one: an
#     answer about body weight that closed with "3 sets of 8-12 reps for each
#     movement" was unasked-for coaching with figures Python never owned.
#     Minutes, hours, days, weeks, sessions, runs, miles, pounds, percent and
#     beats are NOT exempt: those are training load, sleep or body targets.
#     Dumbbell loads ("10 to 20 pounds") are refused for the same reason
#     "lose 10 pounds" must be.
#   * an ordinal word (third, fourth, ...): it numbers a list position, not a
#     quantity of the user's data; "first" and "second" were never counted.
#   * a spelled number the user's own question used ("the last two weeks"):
#     the model is naming the window Python resolved for the question, as
#     ``_mark_unsupported_period_phrase`` already allows. A digit in prose
#     stays refused whatever the question said, exactly as before.
# A digit outside every slot ("1." list numbering, "15-minute walk" quoted
# from a plan) stays refused as before: the plan's own figures reach the answer
# as declared facts in a placeholder, never as typed text.
_WORD_VALUES = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90,
}
_QUANTITY_ATOM = (r"(?:\d+(?:\.\d+)?|"
                  + "|".join(sorted(_WORD_VALUES, key=len, reverse=True)) + r")")
_QUANTITY_SPAN = (_QUANTITY_ATOM + r"(?:\s*(?:-|\u2013|\u2014|to|or)\s*"
                  + _QUANTITY_ATOM + r")?")
_PRESCRIPTION_RE = re.compile(
    r"(?<![\w.])" + _QUANTITY_SPAN
    + r"\s*(?:sets?|reps?|repetitions?|rounds?|circuits?|seconds?|secs?)\b"
    r"(?:\s+of\s+" + _QUANTITY_SPAN + r"(?:\s*(?:reps?|repetitions?))?)?"
    r"|(?<![\w.])" + _QUANTITY_SPAN + r"\s*(?:x|\u00d7)\s*" + _QUANTITY_SPAN
    + r"(?![\w])",
    re.IGNORECASE)
_DIGIT_QUANTITY_RE = re.compile(r"(?<![A-Za-z])\d[\d,]*(?:\.\d+)?")
_ORDINALS = frozenset(_ORDINAL_WORDS)
ADVICE_QUANTITY_REASON = "advice slot states a quantity Python does not own"
NUMBER_WORD_REASON = "number word outside placeholder"


def _question_quantities(question: str | None) -> tuple[set[str], set[int]]:
    """The spelled numbers and the values the user's own question used."""
    text = (question or "").lower()
    words = {match.group(0) for match in re.finditer(r"[a-z]+", text)}
    values = {int(match.group(0).replace(",", ""))
              for match in re.finditer(r"\d[\d,]*", text)
              if match.group(0).replace(",", "").isdigit()}
    values |= {_WORD_VALUES[word] for word in words if word in _WORD_VALUES}
    return words, values


# --- the scale of a self-rating (health_advisor#558, class G follow-up) ------
#
# A check-in rating (stress, soreness, energy, sleep quality) is a bare score
# whose meaning is its scale, and the model reaches for it in words: "3.5 out
# of five". Class G refuses a number the model wrote, and 17 of the 28 answers
# it refused on the replayed captures were exactly that phrase -- an honest
# sentence rejected because Python never said the scale. So Python says it. A
# scale fact is published for every rating metric some published fact names,
# and its display is the phrase that follows a score ("out of 5"), built from
# ``subjective.RATING_MIN`` / ``RATING_MAX`` -- the bounds the write path
# validates against, one definition. Whichever form the model chooses, the
# number in it is Python's: a placeholder renders it, and a scale phrase whose
# numbers are the published bounds is not counted as a number the model
# authored (:func:`_strip_scale_phrases`). Nothing is published for a metric
# that is not a rating, and nothing when no rating was read this turn.
_RATING_SCALE_PREFIX = "scale:"


def rating_scale_key(metric: str) -> str:
    """The exact placeholder key for one rating metric's scale."""
    return _RATING_SCALE_PREFIX + str(metric)


def build_rating_scale_facts(facts: dict[str, dict]) -> dict[str, dict]:
    """One scale fact per subjective rating metric named by ``facts``."""
    lo, hi = _subjective.RATING_MIN, _subjective.RATING_MAX
    out: dict[str, dict] = {}
    for fact in (facts or {}).values():
        metric = fact.get("metric") if isinstance(fact, dict) else None
        if metric not in _subjective.RATING_METRICS:
            continue
        key = rating_scale_key(metric)
        out[key] = {
            "key": key,
            "label": (f"The scale {metric} is scored on: a whole number "
                      f"from {lo} to {hi}. Follow a score with this."),
            "value": f"{lo} to {hi}",
            "scale_min": lo,
            "scale_max": hi,
            "unit": None,
            "display": f"out of {hi}",
            "source": {"sequence": (fact.get("source") or {}).get("sequence"),
                       "scale_of": metric},
        }
    return out


_RATING_SCALE_GUIDANCE_TEMPLATE = (
    "RATING SCALE: a check-in rating is a score on a fixed scale. When you "
    "state one, follow it with {%s} (it renders as the scale) instead of "
    "writing the scale yourself."
)


def rating_scale_guidance(facts: dict[str, dict]) -> str:
    """Tell the model a rating's scale is a fact, when one is published."""
    for key in sorted(facts or {}):
        if key.startswith(_RATING_SCALE_PREFIX):
            return _RATING_SCALE_GUIDANCE_TEMPLATE % key
    return ""


def _scale_bounds(facts: dict[str, dict] | None) -> set[tuple[int, int]]:
    bounds = set()
    for key, fact in (facts or {}).items():
        if (isinstance(key, str) and key.startswith(_RATING_SCALE_PREFIX)
                and isinstance(fact, dict)
                and isinstance(fact.get("scale_min"), int)
                and isinstance(fact.get("scale_max"), int)):
            bounds.add((fact["scale_min"], fact["scale_max"]))
    return bounds


_SCALE_COUNTED_NOUNS = (r"(?:runs?|jogs?|walks?|days?|nights?|workouts?|"
                        r"sessions?|weeks?|times?|hours?|minutes?)")


def _word_or_digit(value: int) -> str:
    words = [word for word, number in _WORD_VALUES.items() if number == value]
    return "(?:" + "|".join([str(value), *words]) + ")"


def _strip_scale_phrases(text: str, facts: dict[str, dict] | None) -> str:
    """Blank the scale phrases whose numbers are a published scale's bounds.

    "out of five", "a five-point scale" and "a scale of one to five" state a
    scale Python published; they are not a measurement, and are no longer the
    model's own number. Only when the bounds equal a published scale's, and
    never for "out of five runs".
    """
    for lo, hi in _scale_bounds(facts):
        low, high = _word_or_digit(lo), _word_or_digit(hi)
        pattern = (
            rf"\bout\s+of\s+{high}\b(?!\s+{_SCALE_COUNTED_NOUNS}\b)"
            rf"|\b{high}[\s-]+point\s+scale\b"
            rf"|\b(?:scale|range)\s+(?:of|from)\s+{low}\s*"
            rf"(?:-|\u2013|to|through)\s*{high}\b"
            rf"|\bfrom\s+{low}\s+(?:to|through)\s+{high}\b"
            rf"|\b{low}\s*(?:-|\u2013|to)\s*{high}\s+scale\b")
        text = re.sub(pattern, " ", text, flags=re.IGNORECASE)
    return text


# The context that licenses a strength prescription (health_advisor#558). Two
# independent signals, either one sufficient; with neither, no exemption.
#
#   * The question, by a deliberately tight vocabulary: strength work (strength,
#     lifting, weights, dumbbell, squat, circuit, reps, sets, gym, routine,
#     exercises, ...), the plan (plan, planned, prescribed), and pain, injury
#     and rehab (pain, hurt, ache, injury, rehab, physio; decided 2026-09-30 --
#     the prescription such a question draws is rehab strength work, "3 sets
#     of 10 single-leg calf raises"). "Soreness" stays out: it names a
#     check-in rating, so a question about its trend is not rehab. Words that also
#     name ordinary metrics are left out on purpose -- "weight" (singular),
#     "exercise", "workout", "training", "session", "week" -- so a question
#     about body weight, a run or a sleep night never unlocks the exemption.
#   * The published facts: any fact a plan tool declared (key ``pub:plan/...``;
#     the host plan tools' vocabulary) or a workout fact whose type is a
#     strength session.
_STRENGTH_PLAN_QUESTION_RE = re.compile(
    r"\b(?:strength|lift(?:s|ing|ed)?|weights|weightlifting|"
    r"weight[- ]training|resistance|dumbbells?|barbells?|kettlebells?|"
    r"squats?|deadlifts?|lunges?|bench[- ]press|push[- ]?ups?|pull[- ]?ups?|"
    r"circuits?|reps?|repetitions?|sets|gym|routines?|exercises|"
    r"plans?|planned|prescribed|prescription|"
    r"pain(?:s|ful)?|hurts?|hurting|aches?|aching|injur(?:y|ies|ed)|"
    r"rehab(?:ilitation)?|physio(?:therapy)?|physical[- ]therapy)\b",
    re.IGNORECASE)
_PLAN_FACT_KEY_PREFIX = "pub:plan/"
_STRENGTH_WORKOUT_TYPES = frozenset({
    "core_training", "high_intensity_interval_training"})


def strength_or_plan_context(question: str | None,
                            facts: dict[str, dict] | None = None) -> bool:
    """True when the question or its published facts involve strength or the plan.

    Deterministic; it gates the strength-prescription exemption of the rule
    above. Unknown context (no question, no such fact) is False: the safe
    default is to refuse a number the model wrote.
    """
    if question and _STRENGTH_PLAN_QUESTION_RE.search(question):
        return True
    for key, fact in (facts or {}).items():
        if str(key).startswith(_PLAN_FACT_KEY_PREFIX):
            return True
        workout = fact.get("workout") if isinstance(fact, dict) else None
        if workout:
            kind = (_workout_type_from_identity(workout) or "").lower()
            if "strength" in kind or kind in _STRENGTH_WORKOUT_TYPES:
                return True
    return False


def unbacked_quantities(text: str, facts: dict[str, dict] | None = None, *,
                        question: str | None = None,
                        plan_lines: tuple = (),
                        plan_fetched: bool = True,
                        question_backs: bool = True) -> list[str]:
    """Return the model-authored numbers in ``text`` that the rule refuses.

    ``text`` is model-written prose with every fact placeholder already
    removed, or the inside of one advice slot. See the rule above.
    ``plan_lines``: the structured plan lines in force for this answer (see
    below); while any are, neither the prescription exemption nor the
    question's own numbers back anything.
    ``plan_fetched``: the gathered facts themselves hold a structured line
    (the answer is about the plan). Then every dose type is checked and the
    question's numbers back nothing at all. Otherwise (lines in force only
    through the answer's day or the next) only sets-and-reps and loads are
    doses, the base rule judges the rest, and the question's numbers keep
    backing everything that is not a dose.
    """
    remaining = text or ""
    dose_found: list[str] = []
    if plan_lines:
        # A dose the model typed is backed by nothing, the question's own
        # numbers included; every other figure is judged as before.
        dose_re = _DOSE_RE if plan_fetched else _NARROW_DOSE_RE
        doses = [match.group(0) for match in dose_re.finditer(remaining)]
        remaining = dose_re.sub(" ", remaining)
        if not plan_fetched and strength_or_plan_context(question, facts):
            remaining = _PRESCRIPTION_RE.sub(" ", remaining)
        for dose in doses:
            dose_found.extend(match.group(0)
                              for match in _DIGIT_QUANTITY_RE.finditer(dose))
            dose_found.extend(span for span in number_words(dose, facts)
                              if span.split()[0].lower() not in _ORDINALS)
            if not any(char.isdigit() for char in dose) and not \
                    number_words(dose, facts):
                dose_found.append(dose)
    elif strength_or_plan_context(question, facts):
        remaining = _PRESCRIPTION_RE.sub(" ", remaining)
    remaining = _strip_scale_phrases(remaining, facts)
    found = dose_found + [match.group(0)
                          for match in _DIGIT_QUANTITY_RE.finditer(remaining)]
    words, values = (_question_quantities(question) if question_backs
                     else (set(), set()))
    for span in number_words(remaining, facts):
        first = span.split()[0].lower()
        if first in _ORDINALS:
            continue
        if first in words or _WORD_VALUES.get(first) in values:
            continue
        found.append(span)
    return found


# --- Structured plan lines: the line placeholder and the draft slot ----------
#
# A host may know a person's planned strength work as STRUCTURED lines: an
# exercise its own vocabulary recognises, with a dose ("3 × 10 goblet squat
# (25 lb)"). It publishes each line as an ordinary declared fact the model
# cites by key, so the planned sets, reps and load reach the user only as
# Python's text; and it tells the engine which structured lines are in force
# for an answer through ``register_plan_lines_source``.
#
# The prescription exemption above used to admit a sets/reps figure the model
# typed whenever the plan was in context, without checking it against
# anything, so "Do four sets of ten goblet squats." was narrated beside a
# published "3 × 10" line. Judging WHICH line a typed figure is about means
# reading English for its subject, and that does not converge. So nothing is
# read from prose here. While any structured line is in force:
#
#   1. a planned prescription reaches the user only through its line's
#      placeholder;
#   2. every figure the model types, in prose or inside an advice slot, is
#      refused: the prescription exemption and the question's own numbers no
#      longer back anything (``PLAN_LINE_FIGURE_REASON`` names the refusal);
#   3. work the plan does not contain goes in a draft slot,
#      ``{draft:exercise=NAME|sets=N|reps=N}`` (``hold=N`` seconds instead of
#      reps, or the exercise alone). The model contributes typed fields and
#      Python writes the words: the host's draft policy recognises NAME in its
#      own vocabulary (or refuses it), refuses an exercise a structured line in
#      force already prescribes, bounds the figures, and returns the line in
#      its own spelling, which is rendered marked as a suggestion and listed
#      in ``advice_quantities`` like any other suggested quantity. A draft has
#      no field for a load.
#
# A draft that is malformed or refused refuses the answer, which goes to the
# repair turn; nothing is ever dropped, since the sentences around a dropped
# slot can still endorse what it said. With no structured line in force none
# of this applies: ``{draft:...}`` is then an unknown placeholder, as it always
# was, and the scan is exactly as before.
_PLAN_LINE_FAMILY_RE = re.compile(r"^pub:plan/.+?/line/\d+(?:/|$)")
_PLAN_FACT_DATE_RE = re.compile(r"^pub:plan/(\d{4}-\d{2}-\d{2})/")
_PLAN_LINE_TEXT_RE = re.compile(
    r"^pub:plan/(\d{4}-\d{2}-\d{2})/(?:session/\d+/)?line/\d+(?:/detail)?$")
# A dose the model typed: the prescription classifier the strength exemption
# has always used (sets, reps, rounds, circuits, seconds, N x M), plus a load
# ("twenty pounds"), built from the same quantity grammar.
_LOAD_RE = re.compile(r"(?<![\w.])" + _QUANTITY_SPAN
                      + r"\s*(?:pounds?|lbs?|kilos?|kilograms?|kg)\b",
                      re.IGNORECASE)
_MORE_RE = re.compile(r"(?<![\w.])" + _QUANTITY_SPAN
                      + r"\s+(?:more|extra|additional)\s+"
                      r"(?:sets?|reps?|repetitions?|rounds?)\b", re.IGNORECASE)
# The exemption's own two alternatives, except that "N × M" followed by a
# time or distance unit ("6 × 1 min", "6 × 400 m") is a run or ride interval,
# not a strength dose, and is judged as before.
_SETS_REPS_RE = re.compile(
    r"(?<![\w.])" + _QUANTITY_SPAN
    + r"\s*(?:sets?|reps?|repetitions?|rounds?|circuits?|seconds?|secs?)\b"
    r"(?:\s+of\s+" + _QUANTITY_SPAN + r"(?:\s*(?:reps?|repetitions?))?)?"
    r"|(?<![\w.])" + _QUANTITY_SPAN + r"\s*(?:x|\u00d7)\s*" + _QUANTITY_SPAN
    + r"(?![\w])(?!\s*(?:mins?|minutes?|hours?|hrs?|km|kms|mi|miles?|m|"
    r"meters?|metres?|k)\b)", re.IGNORECASE)
_DOSE_RE = re.compile("|".join((_SETS_REPS_RE.pattern, _LOAD_RE.pattern,
                                _MORE_RE.pattern)), re.IGNORECASE)
# The doses checked when the plan was NOT fetched: sets and reps only (an
# N x M form, or an explicit sets or reps unit) and loads. A bare seconds or
# rounds figure ("ten seconds faster", "three rounds of the review") follows
# the base rule there.
_NARROW_DOSE_RE = re.compile(
    "|".join((
        r"(?<![\w.])" + _QUANTITY_SPAN
        + r"\s*(?:sets?|reps?|repetitions?)\b"
        r"(?:\s+of\s+" + _QUANTITY_SPAN + r"(?:\s*(?:reps?|repetitions?))?)?",
        r"(?<![\w.])" + _QUANTITY_SPAN + r"\s*(?:x|\u00d7)\s*" + _QUANTITY_SPAN
        + r"(?![\w])(?!\s*(?:mins?|minutes?|hours?|hrs?|km|kms|mi|miles?|m|"
        r"meters?|metres?|k|s|secs?|seconds?)\b)",
        _LOAD_RE.pattern, _MORE_RE.pattern)), re.IGNORECASE)
DRAFT_MAX = 3
_DRAFT_PREFIX = "draft:"
PLAN_LINE_FIGURE_REASON = ("prescription figure typed in an answer with "
                           "structured plan lines in force")
DRAFT_REASON_PREFIX = "draft slot refused"
DRAFT_SUGGESTION_MARK = "a suggestion, not in your plan"
PLAN_DOSE_STATUS_KEY = "status:plan_doses_in_review"
PLAN_DOSE_STATUS_SENTENCE = (
    "I can't change the sets, reps or weights of sessions already in your "
    "plan from this chat.")
_DRAFT_FIELD_RE = re.compile(r"^\s*([a-z]+)\s*=\s*(.*?)\s*$", re.IGNORECASE)
_DRAFT_FIELDS = ("exercise", "sets", "reps", "hold")
_DRAFT_NAME_RE = re.compile(r"[A-Za-z][A-Za-z' \-]{0,39}")
_DRAFT_NAME_MAX_WORDS = 5
_DRAFT_COUNT_RE = re.compile(r"\d{1,3}")
_BULLET_ONLY_RE = re.compile(r"[ \t]*(?:[-*•][ \t]*)?")
_SENTENCE_END_BEFORE_RE = re.compile(r"[.!?][\"')\]”’]*[ \t]+$")
# One structured line as the host reports it.
_LINE_FIELDS = ("date", "when", "exercise", "display")

_draft_policy = None
_plan_lines_source = None
_structured_line_reader = None
_draft_vocabulary = None
_VOCABULARY_KINDS = ("reps", "hold", "either")
_VOCABULARY_MAX = 400


def register_draft_policy(policy) -> None:
    """Install the host's judgement over a draft slot (``None`` removes it).

    ``policy(exercise, sets, reps, hold, lines)`` receives the slot's typed
    fields (``sets``/``reps``/``hold`` are ints or ``None``) and the
    structured lines in force (dicts with ``date``, ``when``, ``exercise``,
    ``display``), and returns ``(text, "")`` with the draft line in the host's
    own spelling, or ``(None, reason)``. With no policy every draft is
    refused.
    """
    global _draft_policy
    _draft_policy = policy


def register_plan_lines_source(source) -> None:
    """Install the host's structured plan lines (``None`` removes it).

    ``source(ctx, dates)`` returns the structured strength lines it knows for
    those ISO dates: dicts with ``date``, ``when`` (the day as a person reads
    it), ``exercise`` (its own name for the movement) and ``display`` (the
    line as it is shown and published). A line the host cannot read as an
    exercise with a dose is not structured and is never returned.
    """
    global _plan_lines_source
    _plan_lines_source = source


def register_draft_vocabulary(vocabulary) -> None:
    """Install the host's movement names for the draft guidance (``None``
    removes it). ``vocabulary()`` returns ``{"reps": [...], "hold": [...],
    "either": [...]}``: the names its draft policy recognises, by how each is
    dosed. Only the prompt reads it; the policy still decides."""
    global _draft_vocabulary
    _draft_vocabulary = vocabulary


def _vocabulary_text() -> str:
    if _draft_vocabulary is None:
        return ""
    try:
        found = _draft_vocabulary()
    except Exception:
        return ""
    if not isinstance(found, dict):
        return ""
    parts = []
    labels = {"reps": "counted in reps", "hold": "held, in seconds",
              "either": "reps or held"}
    for kind in _VOCABULARY_KINDS:
        names = [name for name in found.get(kind) or ()
                 if isinstance(name, str) and _DRAFT_NAME_RE.fullmatch(name)]
        if names:
            parts.append(f"{labels[kind]}: " + ", ".join(names[:_VOCABULARY_MAX]))
    if not parts:
        return ""
    return (" NAME must be one of these movements, by how it is dosed ("
            + "; ".join(parts) + ").")


def register_structured_line_reader(reader) -> None:
    """Install the host's reader of plan text (``None`` removes it).

    ``reader(text)`` returns the structured movements one published plan
    text prescribes, as ``(exercise, display)`` pairs (``display`` in the
    plan's own words), or an empty list. Pure: it reads no vault, so the
    engine can tell from the gathered facts alone whether they hold a
    structured line.
    """
    global _structured_line_reader
    _structured_line_reader = reader


def published_structured_lines(facts: dict[str, dict] | None) -> tuple:
    """The structured lines in the gathered facts themselves, by the host's
    reader over each published plan line and its explanation."""
    if _structured_line_reader is None:
        return ()
    days = {}
    for key, fact in (facts or {}).items():
        match = _PLAN_FACT_DATE_RE.match(key) if isinstance(key, str) else None
        if match and key.endswith("/day") and isinstance(fact, dict):
            days[match.group(1)] = str(fact.get("value") or "")
    lines = []
    for key in sorted(facts or {}):
        match = _PLAN_LINE_TEXT_RE.match(key) if isinstance(key, str) else None
        value = (facts[key] or {}).get("value") if match else None
        if not isinstance(value, str):
            continue
        try:
            found = _structured_line_reader(value)
        except Exception:
            return (None,)
        for item in found or ():
            exercise, display = item[0], item[1]
            lines.append({"date": match.group(1),
                          "when": days.get(match.group(1)) or match.group(1),
                          "exercise": str(exercise), "display": str(display),
                          "dosed": bool(item[2]) if len(item) > 2 else True})
    return tuple(lines)


def dosed(lines: tuple) -> tuple:
    """The lines that carry a dose (an unreadable source counts as one):
    only these put the figure refusal in force. A line that only NAMES a
    movement still counts for the draft check."""
    return tuple(line for line in lines
                 if line is None or line.get("dosed", True))


def _fetched_days(facts: dict[str, dict] | None) -> set[str]:
    """Plan days a day tool published (each publishes the day's kind)."""
    return {match.group(1) for key in (facts or {})
            if isinstance(key, str) and key.endswith("/kind")
            and (match := _PLAN_FACT_DATE_RE.match(key))}


def plan_line_dates(facts: dict[str, dict] | None, as_of: str) -> tuple[str, ...]:
    """The dates whose structured lines are in force for an answer: every
    plan date the gathered facts cover, plus the answer's day and the next,
    so a fetch of some other day cannot leave today's lines out."""
    dates = {match.group(1) for key in (facts or {})
             if isinstance(key, str)
             and (match := _PLAN_FACT_DATE_RE.match(key))}
    try:
        day = date.fromisoformat(str(as_of)[:10])
        dates.update({day.isoformat(), (day + timedelta(days=1)).isoformat()})
    except ValueError:
        pass
    return tuple(sorted(dates))


def structured_plan_lines(ctx, facts: dict[str, dict] | None,
                          as_of: str) -> tuple:
    """The structured lines in force for one answer, from the host's source.

    Empty when no source is registered or it knows none for those dates. A
    source that fails, or answers with something that is not a list of
    well-formed lines, yields ``(None,)``: the refusal is then in force and
    every draft is refused, because Python cannot show what the plan holds.
    """
    published = published_structured_lines(facts)
    if None in published:
        return (None,)
    # A day the model fetched is read from what it was given; any other date
    # the facts cover, and the answer's day and the next, are asked of the
    # host.
    fetched = _fetched_days(facts)
    missing = tuple(day for day in plan_line_dates(facts, as_of)
                    if day not in fetched)
    if _plan_lines_source is None or not missing:
        return published
    try:
        found = _plan_lines_source(ctx, missing)
    except Exception:
        return (None,)
    if not isinstance(found, (list, tuple)):
        return (None,)
    lines = []
    for line in found:
        if (not isinstance(line, dict)
                or any(not isinstance(line.get(field), str)
                       or not line[field].strip()
                       or len(line[field]) > _DECLARED_MAX_TEXT
                       or any(ord(char) < 32 for char in line[field])
                       for field in _LINE_FIELDS)):
            return (None,)
        lines.append({**{field: line[field] for field in _LINE_FIELDS},
                      "dosed": bool(line.get("dosed", True))})
    return published + tuple(lines)


def carries_plan_lines(facts: dict[str, dict] | None) -> bool:
    """Whether the fact set holds any published plan line fact."""
    return any(isinstance(key, str) and _PLAN_LINE_FAMILY_RE.match(key)
               for key in (facts or {}))


def plan_dose_status_fact() -> dict[str, dict]:
    """Python's sentence for where a plan's doses change (cited by key)."""
    return {PLAN_DOSE_STATUS_KEY: {
        "key": PLAN_DOSE_STATUS_KEY,
        "label": ("Where the plan's sets, reps and weights are changed; cite "
                  "this instead of describing a change to a planned line"),
        "value": PLAN_DOSE_STATUS_SENTENCE, "unit": None,
        "display": PLAN_DOSE_STATUS_SENTENCE,
        "source": {"sequence": None, "status": "plan_doses_in_review"},
    }}


def parse_draft(content: str) -> tuple[dict | None, str]:
    """The typed fields of one draft slot's contents, or a reason it is not one.

    ``exercise=NAME`` is required: letters, spaces, hyphens and apostrophes,
    at most five words. ``sets=N`` comes with exactly one of ``reps=N`` or
    ``hold=N`` (seconds), each a whole number written in digits, or no figure
    is given at all. Fields are separated by ``|``, in any order, once each.
    """
    fields: dict[str, str] = {}
    for part in str(content or "").split("|"):
        match = _DRAFT_FIELD_RE.match(part)
        name = match.group(1).lower() if match else ""
        if name not in _DRAFT_FIELDS:
            return None, f"unreadable field {part.strip()!r}"
        if name in fields:
            return None, f"field {name} given twice"
        fields[name] = match.group(2)
    exercise = " ".join(fields.get("exercise", "").split())
    if (not _DRAFT_NAME_RE.fullmatch(exercise)
            or len(exercise.split()) > _DRAFT_NAME_MAX_WORDS):
        return None, "exercise must be a short name written in letters"
    out: dict = {"exercise": exercise}
    for name in ("sets", "reps", "hold"):
        if name in fields:
            if not _DRAFT_COUNT_RE.fullmatch(fields[name]):
                return None, f"{name} must be a whole number in digits"
            out[name] = int(fields[name])
    dosed = {"sets", "reps", "hold"} & set(out)
    if dosed and ("sets" not in dosed or ("reps" in dosed) == ("hold" in dosed)):
        return None, "give sets with exactly one of reps or hold, or no figure"
    return out, ""


def resolve_draft(content: str, plan_lines: tuple) -> tuple[str | None, str]:
    """The text Python renders for one draft slot, or the reason it is refused."""
    fields, reason = parse_draft(content)
    if fields is None:
        return None, reason
    if any(line is None for line in plan_lines):
        return None, "the plan's lines could not be read"
    if _draft_policy is None:
        return None, "no draft policy is registered"
    try:
        text, why = _draft_policy(fields["exercise"], fields.get("sets"),
                                  fields.get("reps"), fields.get("hold"),
                                  tuple(plan_lines))
    except Exception:          # a host defect refuses the draft, never passes it
        return None, "draft policy failed"
    if (not isinstance(text, str) or not text.strip()
            or len(text) > _DECLARED_MAX_TEXT
            or any(ord(char) < 32 for char in text)
            or "{" in text or "}" in text):
        return None, str(why or "draft policy refused it")
    return text.strip(), ""


def _stands_alone(template: str, start: int, end: int) -> bool:
    """Whether the slot at ``start:end`` is a sentence or list item of its own."""
    line_start = template.rfind("\n", 0, start) + 1
    line_end = template.find("\n", end)
    line_end = len(template) if line_end < 0 else line_end
    before = template[line_start:start]
    after = template[end:line_end]
    if not (_BULLET_ONLY_RE.fullmatch(before)
            or _SENTENCE_END_BEFORE_RE.search(before)
            or _after_placeholder(before)):
        return False
    stop = re.match(r"[.!?]?", after).end()
    rest = after[stop:]
    return (not rest.strip()
            or (rest[:1].isspace() and (bool(stop) or rest.lstrip()[:1].isupper())))


def _after_placeholder(before: str) -> bool:
    """A slot written straight after another placeholder ("{line} {draft}")."""
    return bool(re.search(r"\}[ \t]+$", before))


def _render_draft(template: str, start: int, end: int, text: str) -> str:
    """Python's words for an accepted draft: a sentence of its own where the
    slot stands alone ("A suggestion, not in your plan: 2 × 15 glute
    bridge."), else the line with the mark after it, which reads correctly
    inside the model's sentence ("finish with 2 × 15 glute bridge (a
    suggestion, not in your plan)"). A full stop is added where the model's
    sentence ends at the slot without one."""
    line_end = template.find("\n", end)
    following = template[end:len(template) if line_end < 0 else line_end]
    ends_here = not following.strip() or (
        following[:1].isspace() and following.lstrip()[:1].isupper())
    stop = "" if following[:1] in (".", "!", "?") or not ends_here else "."
    if _stands_alone(template, start, end):
        lead = ". " if _after_placeholder(template[:start]) else ""
        return (lead + DRAFT_SUGGESTION_MARK[:1].upper()
                + DRAFT_SUGGESTION_MARK[1:] + ": " + text + stop)
    rendered = f"{text} ({DRAFT_SUGGESTION_MARK}){stop}"
    if _at_sentence_start(template[:start]):
        rendered = rendered[:1].upper() + rendered[1:]
    return rendered


def _at_sentence_start(before: str) -> bool:
    line = before.rsplit("\n", 1)[-1]
    return (bool(_BULLET_ONLY_RE.fullmatch(line))
            or bool(re.search(r"[.!?:][\"')\]”’]*[ \t]+$", line)))


def dose_typed(template: str, narrow: bool = False) -> bool:
    """Whether a template types a dose or carries a draft slot: the only
    answers structured plan lines can concern."""
    text = template if isinstance(template, str) else ""
    contents = [match.group(1) for match in _PLACEHOLDER_RE.finditer(text)]
    if any(token.startswith(_DRAFT_PREFIX) for token in contents):
        return True
    advice = " ".join(token[len(_ADVICE_PREFIX):] for token in contents
                      if token.startswith(_ADVICE_PREFIX))
    prose = _PLACEHOLDER_RE.sub(" ", text)
    dose_re = _NARROW_DOSE_RE if narrow else _DOSE_RE
    return bool(dose_re.search(prose) or dose_re.search(advice))


def _has_draft(template: str) -> bool:
    return any(match.group(1).startswith(_DRAFT_PREFIX)
               for match in _PLACEHOLDER_RE.finditer(template or ""))


def _lines_for(template: str, plan_lines) -> tuple:
    """The lines in force for this template (asked lazily, see scan)."""
    if callable(plan_lines):
        return tuple(plan_lines() or ()) if dose_typed(template) else ()
    return tuple(plan_lines or ())


def _read_drafts(template: str, plan_lines: tuple) -> list[dict]:
    """Every draft slot of ``template``, resolved, in order."""
    drafts = []
    for match in _PLACEHOLDER_RE.finditer(template):
        token = match.group(1)
        if token.startswith(_DRAFT_PREFIX):
            text, reason = resolve_draft(token[len(_DRAFT_PREFIX):], plan_lines)
            drafts.append({"slot": token, "start": match.start(),
                           "end": match.end(), "text": text, "reason": reason})
    return drafts


def prescription_spans(text: str) -> list[str]:
    """The prescription-shaped spans of ``text`` ("four sets of ten", "3x10"),
    for the repair turn's wording only; they decide nothing."""
    return [match.group(0).strip()
            for match in _PRESCRIPTION_RE.finditer(text or "")]


def plan_lines_guidance(facts: dict[str, dict], plan_lines: tuple) -> str:
    """Tell the model how plan lines and draft slots work, while lines are in
    force; empty otherwise."""
    if not plan_lines:
        return ""
    example = next((key for key in sorted(facts or {})
                    if _PLAN_LINE_FAMILY_RE.match(key)
                    and not key.endswith("/withheld")
                    and "/detail" not in key), "pub:plan/<date>/line/<n>")
    return (_PLAN_LINES_GUIDANCE_TEMPLATE % (example, PLAN_DOSE_STATUS_KEY)
            + _vocabulary_text())


_PLAN_LINES_GUIDANCE_TEMPLATE = (
    "PLAN LINES: the person's plan holds exercise lines for these days. A "
    "published line (a key with `/line/` in it, for example {%s}) renders as "
    "the whole planned line, its sets, reps and weight included. For an "
    "exercise in the plan, cite its line key and type no figure of your own. "
    "In this answer the allowance above for writing a strength prescription "
    "yourself does not apply, and neither do numbers from the question: any "
    "figure you type, in prose or in an advice slot, is refused. Never "
    "describe a change to a planned line's sets, reps or weight in words "
    "either; cite {%s} instead. To propose work that is NOT in the plan (an "
    "extra exercise, a warm-up, stretch or rehab move), write one draft slot "
    "per exercise, at most three: {draft:exercise=NAME|sets=N|reps=N}, or "
    "hold=N (seconds) "
    "in place of reps, always with sets, or {draft:exercise=NAME} with no "
    "figures; each field once. NAME is the plain, common name of the "
    "movement; it must not be an exercise the plan already prescribes, and "
    "a draft has no weight. Python checks the draft, writes it out in its "
    "own words (the sets, reps and the name), and marks it to the user as "
    "outside their plan, so place it where a short phrase naming the "
    "exercise reads naturally and do not repeat the name beside it."
)


# --- A true figure under a false role -------------------------------------
# Grounding checks a placeholder's VALUE against the fact set, never the ROLE
# the sentence gives it, so "a daily average of {avg} steps ... for a total
# of {avg} steps" passes every value check while the second clause is false,
# and a duration fact cited as "above {minutes}'s threshold" likewise. The
# scan reads the words governing each resolved placeholder and refuses a
# role its fact does not carry, so the repair turn (and, failing that, the
# fallback) runs instead of a false sentence.
#
# The rule, deliberately small:
# * The governing text is the placeholder's own clause, cut at clause
#   punctuation (.!?;:,() and dashes) and at any other placeholder; of it,
#   only the four words before the placeholder and the few words right
#   after it are read.
# * TOTAL role: the nearest role word before the placeholder is a total word
#   (total, totalled, sum, summed, altogether), or the words right after it
#   are "in total", "in all", "altogether" or "total", with only unit-like
#   words between. An average word nearer the placeholder ("total sleep
#   averaged {x}", "{x} steps a day in total") decides average instead. It
#   is refused only for a fact that is itself an average: a field naming
#   mean/avg/average/median (not a change of one), or a label saying
#   average/mean/median/per day, and carrying no total/sum word.
# * THRESHOLD role: "{x}'s threshold", "{x} threshold", "{x} <one word>
#   cap" (the word not a preposition or article), or "threshold of/at
#   {x}"; the role words are threshold, cap, limit, ceiling. Refused for a
#   fact whose own quantity (``_fact_quantity_text``: metric, field, column,
#   the key's last segment, the label's first four words) names no
#   threshold-type word (threshold, ceiling, cap, limit, floor, target,
#   line, bound): "minutes above 150 bpm" is a duration, not a threshold.
#   "You spent {x} above the cap" is not governed: the cap there is a
#   different noun from the placeholder.
# Anything the rule does not read as governed passes: it never refuses on a
# value, only on a role word next to a fact whose own key and label lack it.
ROLE_WORD_REASON = "placeholder cited under a role its fact does not carry"
_ROLE_BOUNDARY_RE = re.compile(r"[.!?;:,()\n—–]|\s-\s|\{[^{}]*\}")
_ROLE_WORD_RE = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")
_TOTAL_WORDS = frozenset({"total", "totals", "totalled", "totaled",
                          "totalling", "totaling", "sum", "summed",
                          "altogether"})
_AVERAGE_WORDS = frozenset({"average", "averages", "averaged", "averaging",
                            "avg", "mean", "median", "daily", "nightly",
                            "typical", "per", "typically"})
_TOTAL_AFTER_RE = re.compile(
    r"^\s*(?:(?!(?:a|an|the|of|your|my|per|each|every|from|than|out|day|"
    r"night|week)\b)[A-Za-z]+\s+){0,2}?(?:in\s+total|in\s+all|altogether|"
    r"total)\b", re.IGNORECASE)
_AVERAGE_FIELD_TOKENS = frozenset({"mean", "avg", "average", "median"})
_CHANGE_FIELD_TOKENS = frozenset({"delta", "pct", "change", "diff", "sum",
                                  "total", "slope"})
_AVERAGE_LABEL_RE = re.compile(
    r"\b(?:average|averaged|mean|median|per\s+(?:day|night))\b",
    re.IGNORECASE)
_TOTAL_LABEL_RE = re.compile(r"\b(?:total|totals|sum|summed|altogether)\b",
                             re.IGNORECASE)
_THRESHOLD_NOUN = r"(?:threshold|cap|limit|ceiling)s?"
_THRESHOLD_AFTER_RE = re.compile(
    r"^(?:['’]s?)?\s*(?:(?!(?:above|over|below|under|past|beyond|from|"
    r"at|of|in|on|to|into|the|a|an|your|my|its|their|with|without|near|than|"
    r"before|after|was|were|is|are|spent|and|or)\b)[A-Za-z-]+\s+)?"
    + _THRESHOLD_NOUN + r"\b", re.IGNORECASE)
_THRESHOLD_BEFORE_RE = re.compile(
    r"\b" + _THRESHOLD_NOUN + r"\s+(?:of|at|set\s+(?:at|to))\s*$",
    re.IGNORECASE)
_THRESHOLD_FACT_RE = re.compile(
    r"threshold|ceiling|(?<![a-z])cap(?![a-z])|limit|floor|target|"
    r"(?<![a-z])line(?![a-z])|bound", re.IGNORECASE)


def _role_clause(text: str, start: int, end: int) -> tuple[str, str]:
    """The placeholder's own clause: text before and after, cut at clause
    punctuation and at any other placeholder."""
    before, after = text[:start], text[end:]
    cuts = list(_ROLE_BOUNDARY_RE.finditer(before))
    if cuts:
        before = before[cuts[-1].end():]
    cut = _ROLE_BOUNDARY_RE.search(after)
    if cut:
        after = after[:cut.start()]
    return before, after


def _fact_quantity_text(key: str, fact: dict) -> str:
    """What the fact itself measures: its metric, field and column, the last
    segment of its key, and the first four words of its label. Not the whole
    key or label, which also name the fact's scope: an HR-zone fact keyed
    ``.../above/150/minutes`` and labelled "Minutes with heart rate above
    150 bpm ..." measures minutes, whatever threshold it is counted over."""
    label = fact.get("label")
    head = " ".join(label.split()[:4]) if isinstance(label, str) else ""
    last = re.split(r"[/|]", key)[-1] if isinstance(key, str) else ""
    return " ".join(str(part) for part in (
        fact.get("metric"), fact.get("field"), fact.get("column"), last,
        head) if part)


def _fact_is_average(fact: dict) -> bool:
    field = str(fact.get("field") or "").lower()
    tokens = set(re.split(r"[^a-z]+", field))
    if tokens & _AVERAGE_FIELD_TOKENS and not tokens & _CHANGE_FIELD_TOKENS:
        return True
    label = fact.get("label")
    return (isinstance(label, str) and bool(_AVERAGE_LABEL_RE.search(label))
            and not _TOTAL_LABEL_RE.search(label))


def _fact_carries_total(key: str, fact: dict) -> bool:
    field = str(fact.get("field") or "").lower()
    if set(re.split(r"[^a-z]+", field)) & {"sum", "total"}:
        return True
    label = fact.get("label")
    return isinstance(label, str) and bool(_TOTAL_LABEL_RE.search(label))


def _total_governs(before: str, after: str) -> str | None:
    words = [word.lower() for word in _ROLE_WORD_RE.findall(before)][-4:]
    for word in reversed(words):
        if word in _AVERAGE_WORDS:
            return None
        if word in _TOTAL_WORDS:
            return word
    following = _TOTAL_AFTER_RE.match(after)
    if not following:
        return None
    phrase = following.group(0).lower().split()
    return " ".join(phrase[-2:]) if phrase[-2:-1] == ["in"] else phrase[-1]


def _threshold_governs(before: str, after: str) -> str | None:
    found = _THRESHOLD_AFTER_RE.match(after) or _THRESHOLD_BEFORE_RE.search(before)
    if not found:
        return None
    return re.search(_THRESHOLD_NOUN, found.group(0), re.IGNORECASE).group(0).lower()


def role_mismatches(template: str, facts: dict[str, dict] | None) -> list[dict]:
    """Placeholders cited under a role word their fact does not carry.

    Each item names the placeholder ``key``, the ``role`` ("total" or
    "threshold") and the governing ``word``. See the rule above; a fact whose
    own field or label carries the role always passes.
    """
    text = template if isinstance(template, str) else ""
    found: list[dict] = []
    for match in _PLACEHOLDER_RE.finditer(text):
        key = match.group(1)
        fact = (facts or {}).get(key)
        if not isinstance(fact, dict) or is_status_fact(key, fact):
            continue
        before, after = _role_clause(text, match.start(), match.end())
        word = _total_governs(before, after)
        if (word and _fact_is_average(fact)
                and not _fact_carries_total(key, fact)):
            found.append({"key": key, "role": "total", "word": word})
            continue
        word = _threshold_governs(before, after)
        if word and not _THRESHOLD_FACT_RE.search(
                _fact_quantity_text(key, fact)):
            found.append({"key": key, "role": "threshold", "word": word})
    return found


# --- host template checks ----------------------------------------------------
#
# A host can know a fact the engine cannot judge in prose: that a week its plan
# counted had a missed session, or that the person said they will not do an
# activity. Without a check, an answer that publishes those facts can still
# call the week "on plan" or recommend the refused activity, and every gate
# passes. ``register_template_check`` installs the host's judgement over each
# template scanned: ``check(template, facts)`` returns "" to admit or a reason
# to refuse, and a refusal takes the ordinary repair path with that reason as
# the gate's exact refusal. A check that raises refuses the template: a host
# defect never passes an answer it was meant to judge. With no check installed
# nothing changes, and an admitted template's scan result is unchanged.
_template_checks: list = []
HOST_CHECK_FAILED_REASON = "host template check failed"


def register_template_check(check) -> None:
    """Install one host check over every scanned template (``None`` clears all).

    ``check(template, facts)`` receives the model's template and the closed
    fact set, and returns ``""`` or the reason it refuses the template.
    Registering the same check again is idempotent.
    """
    if check is None:
        _template_checks.clear()
    elif check not in _template_checks:
        _template_checks.append(check)


def _host_template_refusal(text: str, facts: dict[str, dict] | None) -> str:
    for check in tuple(_template_checks):
        try:
            why = check(text, facts or {})
        except Exception:      # a host defect refuses, never passes
            return HOST_CHECK_FAILED_REASON
        if why:
            return str(why)
    return ""


def scan_template(template: str, facts: dict[str, dict], *,
                  question: str | None = None,
                  unbacked_numbers: bool = False,
                  plan_lines=()) -> dict:
    """Check fact/advice slots and digits outside their spans.

    ``{advice:...}`` is the only literal-content exemption. Its contents are
    model-authored coaching guidance, not Python-owned facts, and therefore
    are returned separately for the response/UI label. A slot may not mention
    a canonical vault metric or the user's own data.

    With ``unbacked_numbers`` the exemption narrows to strength prescriptions
    (only in a strength or plan context, #558) and spelled numbers stop
    passing as prose; see ``unbacked_quantities``.
    ``question`` names the numbers the user themselves used.
    ``plan_lines`` are the structured plan lines in force for this answer
    (``structured_plan_lines``), or a callable returning them. A callable is
    asked only when the template types a dose (``_DOSE_RE``, in prose or an
    advice slot) or carries a draft slot; any other template is scanned
    exactly as without lines.
    """
    text = template if isinstance(template, str) else ""
    # Whether the answer is about the plan: the gathered facts hold a
    # structured line (a callable's ``eager``), or lines were handed in.
    fetched = (bool(getattr(plan_lines, "eager", False)) if callable(plan_lines)
               else bool(plan_lines))
    if callable(plan_lines):
        # Lazy lines. No dose and no draft: the lines cannot matter, so they
        # are never read. A dose with no draft, when the model was not shown
        # the lines (``eager`` unset): only sets-and-reps and loads count as
        # doses, and if the base rule refuses the answer anyway its verdict
        # stands as it is; only an answer the base rule would ADMIT is
        # checked against the lines.
        if not _has_draft(text) and not dose_typed(text, narrow=not fetched):
            plan_lines = ()
        elif not _has_draft(text) and not fetched:
            base = scan_template(text, facts, question=question,
                                 unbacked_numbers=unbacked_numbers)
            if not base["ok"]:
                return base
            plan_lines = tuple(plan_lines() or ())
        else:
            plan_lines = tuple(plan_lines() or ())
    matches = list(_PLACEHOLDER_RE.finditer(text))
    stripped = _PLACEHOLDER_RE.sub("", text)
    advice_quantities = []
    citation_keys = []
    keys = []
    advice_errors = []
    advice_contents: list[str] = []
    unbacked_advice: list[str] = []
    prose = _PLACEHOLDER_RE.sub(" ", text)
    # Draft slots exist only while structured lines are in force; anywhere
    # else a ``{draft:...}`` token stays an unknown placeholder, as before.
    plan_lines = tuple(plan_lines or ())
    drafts = _read_drafts(text, plan_lines) if plan_lines else []
    all_lines, plan_lines = plan_lines, dosed(plan_lines)
    draft_errors = [f"{DRAFT_REASON_PREFIX}: {draft['reason']}"
                    for draft in drafts if draft["text"] is None]
    if len(drafts) > DRAFT_MAX:
        draft_errors.insert(0, f"{DRAFT_REASON_PREFIX}: more than "
                               f"{DRAFT_MAX} draft slots in one answer")
    for match in matches:
        token = match.group(1)
        if plan_lines and token.startswith(_DRAFT_PREFIX):
            continue
        if token.startswith(_ADVICE_PREFIX):
            advice_contents.append(token[len(_ADVICE_PREFIX):])
        if token.startswith(_CITE_PREFIX):
            if token in (facts or {}):
                citation_keys.append(token)
            else:
                keys.append(token)
        elif token.startswith(_ADVICE_PREFIX):
            content = token[len(_ADVICE_PREFIX):].strip()
            if not content:
                advice_errors.append("empty advice slot")
            elif not re.search(r"\d", content):
                # A digit-free span was always legal as plain prose, so a slot
                # around it earns no exemption and no label — unwrap it rather
                # than refuse. Refusing was measured live 2026-08-31 to kill
                # the flagship advice question when the model wrapped
                # encouragement at both attempts; unwrapping is behaviorally
                # identical to the model never typing the slot.
                if unbacked_numbers:
                    unbacked_advice.extend(unbacked_quantities(
                        content, facts, question=question,
                        plan_lines=plan_lines, plan_fetched=fetched,
                        question_backs=not fetched))
            else:
                advice_quantities.append(content)
                violation = _advice_violation(content, facts)
                if violation:
                    advice_errors.append(violation)
                elif unbacked_numbers:
                    unbacked_advice.extend(unbacked_quantities(
                        content, facts, question=question,
                        plan_lines=plan_lines, plan_fetched=fetched,
                        question_backs=not fetched))
        else:
            keys.append(token)
    unresolved = [key for key in keys if key not in (facts or {})]
    roles = role_mismatches(text, facts)
    malformed = "{" in stripped or "}" in stripped
    digits = bool(re.search(r"\d", stripped))
    unbacked_prose = (unbacked_quantities(prose, facts, question=question,
                                          plan_lines=plan_lines,
                                          plan_fetched=fetched,
                                          question_backs=not fetched)
                      if unbacked_numbers else [])
    unbacked = unbacked_advice + unbacked_prose
    # Refused only because a fetched plan line took the question's numbers
    # out of backing (the figures are all the person's own): the fallback
    # must not say they could not be traced to the records.
    words, values = _question_quantities(question)
    question_echo = bool(
        fetched and unbacked and not digits
        and all(str(token).lower() in words
                or (str(token).isdigit() and int(token) in values)
                for token in unbacked))
    # A typed prescription with structured lines in force is refused under its
    # own name, so the repair turn is pointed at the line placeholders and the
    # draft slot rather than told only that a number was found.
    plan_line_figure = bool(
        plan_lines and unbacked_numbers and (unbacked or digits)
        and any(_PRESCRIPTION_RE.search(part)
                for part in (prose, *advice_contents)))
    reason = ("malformed placeholder" if malformed else
              advice_errors[0] if advice_errors else
              draft_errors[0] if draft_errors else
              "unresolvable placeholder" if unresolved else
              PLAN_LINE_FIGURE_REASON if plan_line_figure else
              "digit outside placeholder" if digits else
              ADVICE_QUANTITY_REASON if unbacked_advice else
              NUMBER_WORD_REASON if unbacked_prose else
              ROLE_WORD_REASON if roles else "")
    host = _host_template_refusal(text, facts) if text.strip() else ""
    if host and not reason:
        reason = host
    return {
        **({"host_refusal": host} if host else {}),
        "ok": (not (malformed or unresolved or digits or advice_errors
                    or unbacked or draft_errors or roles or host)
               and bool(text.strip())),
        "unbacked_numbers": unbacked,
        "placeholders": keys,
        "citations": citation_keys,
        # Drafts are NOT advice quantities: a client's "add to my week" flow
        # sends the answer's text to a model that re-types the doses, so a
        # draft answer keeps it off (see the section above).
        "advice_quantities": advice_quantities,
        "unresolved": unresolved,
        "role_mismatches": roles,
        "digits_outside_placeholders": digits,
        "reason": reason,
        "drafts": [{"slot": d["slot"], "text": d["text"]}
                   for d in drafts if d["text"] is not None],
        "draft_errors": draft_errors,
        "plan_lines_in_force": len(all_lines),
        **({"question_echo": True} if question_echo else {}),
    }


def conversational_violation(text: str,
                             facts: dict[str, dict] | None = None) -> str:
    """Return a reason a model-authored conversational reply is unsafe.

    A conversational reply has no Python-owned facts, so it may contain no
    digits, number words, placeholders or advice slots (``scan_template`` and
    ``number_words``, unconditionally), and it may not assert anything about
    the user's data (``conversational_assertion``).

    It MAY name a metric. The previous rule refused any canonical metric
    spelling; measured on the deployed shape (#69) that refused seven
    capability menus out of seven refusals and admitted "You ran twelve miles
    on Saturday.", because the risk is a claim, and a claim is a subject plus
    a predicate, not a noun. See ``conversational_assertion``.
    """
    text = text if isinstance(text, str) else ""
    scan = scan_template(text, facts or {})
    if not scan["ok"]:
        return scan["reason"] or "empty conversational answer"
    if _PLACEHOLDER_RE.search(text):
        return "conversational answer contains a placeholder"
    # Checked here, not only in scan_template: whether ledger-backed
    # narration refuses number words is #49's decision, and this exemption
    # must not depend on it. A reply that states nothing states no "twelve".
    if number_words(text, facts):
        return "number word outside placeholder"
    return conversational_assertion(text, facts)


def template_refused(template: str, facts: dict[str, dict]) -> bool:
    """Return whether a template must be refused before interpolation."""
    return not scan_template(template, facts)["ok"]


_ORDINAL_SUFFIXES = ("st", "nd", "rd", "th")


def _touches_letter(char: str) -> bool:
    return bool(char) and char.isascii() and char.isalpha()


# --- The date-slot seam (health_advisor#558, class C) --------------------------
#
# A ``period_label`` display is a whole phrase: "from Mon Jun 9 to Mon Aug 31",
# "the 4 weeks from Mon Jul 27 to Sun Aug 23", "the week of August 24", or a
# bare day, "Mon Aug 31". The model writes ordinary prose around the slot and
# has no way to know which phrase Python will put there, so it supplies its
# own preposition and its own noun: "from {label}", "In {label}", "in the week
# {label}", "the week from {label}". Read the census (56 live answers) for the
# results: "from from Tue Jun 9 to ...", "In from Mon Jun 1 to Tue Jun 30",
# and a four-week window named "the week".
#
# The display cannot change (it is the published fact), so the seam trims the
# model's words instead. ``fit_period_label`` removes only a word that
# contradicts or duplicates what the label already says, and nothing else:
#   * a doubled "from", "the" or "the week of";
#   * a preposition immediately before a label that opens with "from"
#     ("in/on/for/during/over ... from X to Y" reads "from X to Y");
#   * a singular window noun ("the week", "the day", "the month") before a
#     range label. A range label is never one calendar week (that renders
#     "the week of ..."), so the noun is always wrong and becomes "the
#     period".
_LABEL_PREPOSITIONS = frozenset({
    "in", "on", "for", "during", "over", "across", "within", "throughout",
    "through", "between",
})
_LABEL_ARTICLES = frozenset({"the", "this", "that"})
_SINGULAR_WINDOW_RE = re.compile(
    r"\b(?P<article>the|this|that|a)\s+"
    r"(?:week|day|month|year|weekend|quarter)"
    r"(?:\s+(?:of|from))?\s*$", re.IGNORECASE)
_BARE_WEEK_OF_RE = re.compile(r"\b(?:the\s+)?week\s+of\s*$|\bthe\s+week\s*$",
                              re.IGNORECASE)
_COUNTED_LABEL_RE = re.compile(r"the \d+ (?:weeks|days) from ")
_SENTENCE_START_RE = re.compile(r"(?:^|[.!?\n:])[\s*#>\"'\u201c\u2022-]*$")


def _last_word(text: str) -> re.Match | None:
    return re.search(r"([A-Za-z]+)\s*$", text)


def _cut_last_word(before: str, label: str) -> tuple[str, str]:
    """Drop the word that ends ``before``, re-capitalising ``label`` if that
    word opened the sentence."""
    match = _last_word(before)
    trimmed = before[:match.start(1)]
    if match.group(1)[:1].isupper() and _SENTENCE_START_RE.search(trimmed):
        label = label[:1].upper() + label[1:]
    return trimmed, label


def fit_period_label(before: str, label: str) -> tuple[str, str]:
    """Return ``(before, label)`` with the model's own preposition or window
    noun removed where the label already says it. Pure; touches nothing that
    is not a duplicate or a contradiction."""
    is_span = label.startswith("from ")
    is_counted = bool(_COUNTED_LABEL_RE.match(label))
    is_week = label.startswith("the week of ")
    if not (is_span or is_counted or is_week):
        return before, label

    noun = _SINGULAR_WINDOW_RE.search(before) if (is_span or is_counted) \
        else _BARE_WEEK_OF_RE.search(before)
    if noun is not None:
        if is_span:
            # "the week from" + "from X to Y": one window, named honestly.
            article = "The" if noun.group(0)[:1].isupper() else "the"
            before = before[:noun.start()] + article + " period "
        else:
            trimmed = before[:noun.start()]
            capital = (noun.group(0)[:1].isupper()
                       and _SENTENCE_START_RE.search(trimmed))
            before = trimmed
            if capital:
                label = label[:1].upper() + label[1:]

    for _ in range(3):
        match = _last_word(before)
        if match is None:
            break
        word = match.group(1).lower()
        if is_span and word == "from":
            label = label[len("from "):]
            break
        removable = (word in _LABEL_ARTICLES
                     or (is_span and word in _LABEL_PREPOSITIONS)
                     or (is_counted and word == "from"))
        if not removable:
            break
        before, label = _cut_last_word(before, label)
    return before, label


# --- The unit seam (health_advisor#558, class D) --------------------------------
#
# A display such as "5.24" is bare by design (``metrics.format_unit_value``).
# When the template does not follow the slot with a word that already names the
# unit, Python appends the unit's short form, so "your weight was {mean}" reads
# "your weight was 196.1 lb". When it does ("{mean} pounds"), nothing is added.
_BARE_DISPLAY_RE = re.compile(r"[+\-\u2212\u00b1]?\s?\d[\d,]*(?:\.\d+)?\Z")
_FOLLOWING_TOKEN_RE = re.compile(r"\s*([A-Za-z\u00b0%][A-Za-z\u00b0%/]*)")
# A compound unit ("mL/min\u00b7kg", "ml/(kg\u00b7min)") is one token for the echo
# check; the plain token above stops at the first "\u00b7" or "(".
_FOLLOWING_COMPOUND_RE = re.compile(
    r"\s*([A-Za-z\u00b0%][A-Za-z\u00b0%/\u00b7*()]*)")
_ORDINAL_FOLLOW_RE = re.compile(r"(?:st|nd|rd|th)\b", re.IGNORECASE)
# Words that name SOME unit. A template that already wrote one, even a
# different one, is not given a second: adding "lb" after "kilograms" would
# publish two units for one figure. Ambiguous English words are left out.
_ALL_UNIT_WORDS = frozenset(
    word for _suffix, words in metrics._UNIT_SUFFIXES.values()
    for word in words) - {"f", "w", "m", "h", "g", "time", "times", "in"} | {
    # Units the vault has no metric in, which a model still reaches for.
    "kg", "kgs", "kilogram", "kilograms", "oz", "ounce", "ounces", "kph",
    "second", "seconds", "sec", "secs", "stone", "yard", "yards"}


def unit_suffix_for(fact: dict, following: str) -> str:
    """Return the text to append to ``fact``'s display, or ``""``.

    ``following`` is the template text right after the slot. Appends only to a
    bare number, only when Python knows the unit's word, and never when the
    template already wrote a unit word (or an ordinal suffix) there.
    """
    display = str(fact.get("display", ""))
    if not _BARE_DISPLAY_RE.match(display):
        return ""
    spec = metrics.unit_suffix(fact.get("unit"), metric=fact.get("metric"),
                               field=fact.get("field"))
    if spec is None:
        return ""
    suffix, _words = spec
    if following[:1] == "-" or _ORDINAL_FOLLOW_RE.match(following):
        return ""
    # Every spelling the engine uses for this fact's unit is an echo of it,
    # so the model's own copy renders once (consumer #574).
    echoes = metrics.unit_echo_forms(fact.get("unit"),
                                     metric=fact.get("metric"),
                                     field=fact.get("field"))
    compound = _FOLLOWING_COMPOUND_RE.match(following)
    if compound is not None:
        form = compound.group(1)
        while form.endswith(")") and form.count(")") > form.count("("):
            form = form[:-1]
        if form.lower() in echoes:
            return ""
    token = _FOLLOWING_TOKEN_RE.match(following)
    if token is not None:
        word = token.group(1).lower()
        if word in echoes or word in _ALL_UNIT_WORDS:
            return ""
    return suffix if suffix == "%" else " " + suffix


# --- The sentence-edge seam (health_advisor#558, class C, plan days) -----------
#
# A text fact is a phrase or a sentence Python wrote ("Rest day.", "Easy jog at
# a comfortable, conversational pace.", "Full-body strength (strength)"). The
# model cannot see whether the display ends a sentence, so it guesses at both
# edges: "{title}." after a display that already ends in a period gives
# "pace..", and "{title} On Sunday" after one that has none runs two sentences
# together. ``fit_sentence_edge`` fixes exactly those two:
#   * a terminal ".", "!" or "?" the template writes directly after a display
#     that already ends one is dropped;
#   * a declared (``pub:``) text display with no terminal mark, followed by a
#     space and a capitalised word, gets a period. That capitalised word is the
#     next sentence far more often than a proper noun continuing the phrase,
#     and only declared plan text is treated this way.
_CLOSERS = ")\"'\u201d\u2019]"


_LEADING_ARTICLE_RE = re.compile(r"(a|an|the)\s", re.IGNORECASE)


def fit_leading_article(before: str, display: str) -> tuple[str, str]:
    """``(before, display)`` with the model's article dropped when the text
    fact's display opens with the same one ("is a" + "a training day"), the
    leading-edge twin of the doubled "the" a period label drops; the display
    is re-capitalised if that article opened the sentence."""
    opening = _LEADING_ARTICLE_RE.match(display)
    word = _last_word(before)
    if (opening and word and before[word.end(1):].strip(" \t") == ""
            and word.group(1).lower() == opening.group(1).lower()):
        return _cut_last_word(before, display)
    return before, display


def fit_sentence_edge(display: str, following: str, *,
                      declared: bool) -> tuple[str, int]:
    """Return ``(display, chars_of_following_to_drop)`` for a text fact."""
    core = display.rstrip().rstrip(_CLOSERS)
    if core[-1:] in (".", "!", "?"):
        doubled = re.match(r"[.!?]+", following)
        return display, doubled.end() if doubled else 0
    if declared and re.match(r"[ \t]+[A-Z][a-z]", following):
        return display + ".", 0
    return display, 0


# --- The status-sentence seam (consumer #574, obs 2) ----------------------------
#
# A status fact's display is a whole sentence Python wrote, and the guidance
# tells the model to use it "verbatim". A model that copies the sentence into
# its own prose AND adds the slot makes the user read it twice. The scan cannot
# refuse that (the prose is plain words), and repairing it costs a turn for a
# defect with one right answer, so the renderer drops the slot and the prose
# copy stays. The scan is untouched: the slot is still in ``placeholders``, so
# whatever verifies the status (``gathered_data_uncited``) still sees it used.
_STATUS_FACT_KEYS = frozenset({
    PLAN_DOSE_STATUS_KEY,
    _GATHERED_DATA_STATUS_KEY, _EVIDENCE_STATUS_KEY,
    _SAMPLES_STATUS_KEY, _SAMPLES_NOT_RECORDED_KEY,
    _BLOCK_LINE_STATUS_KEY,
})
_ABSENT = "\x00"
# The model's own joint before a dropped status slot ("chat: {status}",
# "chat ({status})", "chat, {status}"): it goes with the slot.
_STATUS_CONNECTOR_RE = re.compile(r"[ \t]*[:,(\u2014\u2013][ \t]*$")


def is_status_fact(key: str, fact: dict | None) -> bool:
    """Whether a fact is a Python-written status SENTENCE.

    The gathered-data and evidence statuses, and a cold-start surface's
    ``status_text`` leaf. Its ``status`` leaf is a token, not a sentence.
    """
    if key in _STATUS_FACT_KEYS:
        return True
    path = fact.get("path", key) if isinstance(fact, dict) else key
    match = _COLD_START_PATH_RE.fullmatch(str(path))
    return bool(match and match.group(2) == "status_text")


def _prose_text(text: str) -> str:
    """Whitespace-collapsed, artifact-free form used to compare prose."""
    return re.sub(r"\s+", " ", normalise_model_prose(text)).strip()


def _literal_prose(template: str) -> str:
    """The template's own words, in order, with every fact slot marked absent.

    Advice contents are rendered as written, so they are prose here. A slot
    becomes a marker no display contains, so a match never spans one.
    """
    parts, position = [], 0
    for match in _PLACEHOLDER_RE.finditer(template):
        parts.append(template[position:match.start()])
        token = match.group(1)
        parts.append(token[len(_ADVICE_PREFIX):] if
                     token.startswith(_ADVICE_PREFIX) else _ABSENT)
        position = match.end()
    parts.append(template[position:])
    return _prose_text("".join(parts))


def interpolate_template(template: str, facts: dict[str, dict], *,
                          advice_quantities: list[str] | None = None,
                          plan_lines=()) -> str | None:
    """Interpolate a valid template and optionally collect advice spans.

    The optional list keeps the established string-returning API intact while
    allowing the ask arm to publish the exact advice contents alongside its
    verification result.

    Three things happen at the seam, and all three are Python's:

    * A rendered value is never left touching an adjacent letter in the
      surrounding template: the model writes placeholders with no space before
      or after ("...field=mean}in {fact|...", "}to", "}and"), which glues the
      Python-owned text to the next or previous word ("about8 hours",
      "146.6ande"). When the template character immediately before or after
      the placeholder is an ASCII letter, one space is inserted on that side.
      Three exceptions stay glued, all on the trailing side, and only apply to
      the template's own character right after the placeholder -- the rendered
      value's own text is never touched:
        - an ordinal suffix ("st"/"nd"/"rd"/"th") written directly in the
          template right after a rendered value that itself ends in a digit
          (e.g. a day-of-month fact followed by literal "th" in the template);
        - a possessive "'s": the apostrophe is not an ASCII letter, so this is
          already unaffected and needs no special case;
        - anything already separated by whitespace or punctuation, which
          simply never matches the glue condition above.
    * A bare number gets its unit unless the template already wrote it
      (``unit_suffix_for``).
    * A date label is fitted to the words the model wrote before it
      (``fit_period_label``).
    * A status slot whose sentence the template's own prose already contains,
      verbatim, is dropped, so the reader meets it once (consumer #574).

    Advice spans are model-authored prose already surrounded by ordinary
    template text on both sides, so they are left exactly as written.
    """
    scan = scan_template(template, facts, plan_lines=plan_lines)
    if not scan["ok"]:
        return None
    plan_lines = _lines_for(template, plan_lines)
    if advice_quantities is not None:
        advice_quantities.extend(scan["advice_quantities"])

    out: list[str] = []
    position = 0
    prose = None
    seen_status: set[str] = set()
    drafts = ({draft["start"]: draft
               for draft in _read_drafts(template, tuple(plan_lines))}
              if plan_lines else {})
    for match in _PLACEHOLDER_RE.finditer(template):
        draft = drafts.get(match.start())
        segment = template[position:match.start()]
        position = match.end()
        token = match.group(1)
        if draft is not None:
            rendered = _render_draft(template, match.start(), match.end(),
                                     draft["text"])
            if rendered.startswith(". ") and not segment.strip():
                segment = ""      # "{line} {draft}": the line's sentence ends
            before = template[match.start() - 1] if match.start() else ""
            after = template[position] if position < len(template) else ""
            if rendered.startswith(". "):
                before = ""
            out.append(segment)
            out.append((" " if _touches_letter(before) else "") + rendered
                       + (" " if _touches_letter(after) else ""))
            continue
        if token.startswith(_ADVICE_PREFIX):
            out.append(segment)
            out.append(token[len(_ADVICE_PREFIX):].strip())
            continue

        fact = facts[token]
        if is_status_fact(token, fact):
            sentence = _prose_text(str(fact["display"]))
            if prose is None:
                prose = _literal_prose(template)
            # Dropped when the prose already holds the sentence (verbatim, or
            # without its full stop: "...from this chat: {status}."), or when
            # the slot was already rendered once in this answer.
            if sentence and (sentence in prose
                             or (sentence.endswith(".")
                                 and sentence[:-1] in prose)
                             or token in seen_status):
                connector = _STATUS_CONNECTOR_RE.search(segment)
                if connector:
                    segment = segment[:connector.start()]
                    if template[position:position + 1] == ")":
                        position += 1
                following = template[position:]
                gap = len(following) - len(following.lstrip(" \t"))
                if following[gap:].strip():
                    position += gap
                    out.append(segment)
                    if connector and following[gap:gap + 1].isalnum():
                        out.append(" ")
                else:
                    out.append(segment.rstrip(" \t"))
                    position = len(template)
                continue
            seen_status.add(token)
        rendered = str(fact["display"])
        end = match.end()
        if fact.get("field") == "period_label":
            segment, rendered = fit_period_label(segment, rendered)
        elif isinstance(fact.get("value"), str):
            segment, rendered = fit_leading_article(segment, rendered)
            rendered, skip = fit_sentence_edge(
                rendered, template[end:],
                declared=token.startswith(_DECLARED_KEY_PREFIX))
            end += skip
            position = end
        rendered += unit_suffix_for(fact, template[end:])
        before = (segment[-1:] if segment else
                  template[match.start() - 1] if match.start() > 0 else "")
        after = template[end] if end < len(template) else ""

        prefix = " " if _touches_letter(before) else ""
        suffix = ""
        if _touches_letter(after):
            next_two = template[end:end + 2].lower()
            after_suffix = template[end + 2:end + 3]
            is_ordinal = (rendered[-1:].isdigit()
                          and next_two in _ORDINAL_SUFFIXES
                          and not _touches_letter(after_suffix))
            if not is_ordinal:
                suffix = " "
        out.append(segment)
        out.append(prefix + rendered + suffix)
    out.append(template[position:])
    return "".join(out)


# Verbose aliases make the two safety boundaries easy to discover at call sites.
resolve_template = interpolate_template
refuse_template = template_refused


# Every fixed piece of model-facing steering text this module can put into a
# prompt (health_advisor#557). ``steering.leak`` rejects any narration that
# repeats a run of words from these, so adding a new instruction to a prompt
# without listing it here leaves it unguarded: keep the two together.
STEERING_TEXTS: tuple[str, ...] = (
    _GATHERED_DATA_GUIDANCE_TEMPLATE % _GATHERED_DATA_STATUS_KEY,
    _SAMPLES_GUIDANCE_TEMPLATE % _SAMPLES_STATUS_KEY,
    _SAMPLES_GUIDANCE_TEMPLATE % _SAMPLES_NOT_RECORDED_KEY,
    _BLOCK_LINE_GUIDANCE_TEMPLATE % _BLOCK_LINE_STATUS_KEY,
    _DECLARED_GUIDANCE_TEMPLATE % (_DECLARED_KEY_PREFIX + "..."),
    _COLD_START_GUIDANCE_HEAD,
    _COLD_START_GUIDANCE_LINE % ("...", "..."),
    _RATING_SCALE_GUIDANCE_TEMPLATE % (_RATING_SCALE_PREFIX + "..."),
    _PLAN_LINES_GUIDANCE_TEMPLATE % (_DECLARED_KEY_PREFIX + "plan/.../line/...",
                                     PLAN_DOSE_STATUS_KEY),
)
