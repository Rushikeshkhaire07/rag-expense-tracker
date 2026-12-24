"""Safe RAG & parameterized-SQL query engine.

Routing policy:
- Pure totals, counts, averages, breakdowns -> parameterized SQLite queries.
- Searching notes and receipts -> ChromaDB semantic search (+ lexical check).
- Mixed questions (e.g. "How much did I spend on coffee in November?") ->
  retrieve matching expenses, then sum amounts deterministically in code.
- If nothing matches -> return "I couldn't find that".
- The LLM ONLY phrases the final response from verified context and code totals.
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from src.config import NO_MATCH_MESSAGE, RAG_MAX_DISTANCE, RAG_TOP_K
from src.db import ExpenseDB
from src.llm_client import BaseLLMClient, LLMUnavailableError, get_llm_client
from src.validators import format_inr
from src.vector_store import ExpenseVectorStore

MONTH_MAP: dict[str, int] = {}
for _m in range(1, 13):
    MONTH_MAP[calendar.month_name[_m].lower()] = _m
    MONTH_MAP[calendar.month_abbr[_m].lower()] = _m
MONTH_MAP["sept"] = 9

# Longer phrases first so they match before shorter substrings.
CATEGORY_ALIASES: list[tuple[str, str]] = [
    ("food & dining", "Food & Dining"),
    ("food and dining", "Food & Dining"),
    ("eating out", "Food & Dining"),
    ("dining out", "Food & Dining"),
    ("restaurants", "Food & Dining"),
    ("restaurant", "Food & Dining"),
    ("dining", "Food & Dining"),
    ("food", "Food & Dining"),
    ("groceries", "Groceries"),
    ("grocery", "Groceries"),
    ("supermarket", "Groceries"),
    ("utilities & bills", "Utilities & Bills"),
    ("utilities", "Utilities & Bills"),
    ("utility", "Utilities & Bills"),
    ("bills", "Utilities & Bills"),
    ("bill", "Utilities & Bills"),
    ("rent & housing", "Rent & Housing"),
    ("housing", "Rent & Housing"),
    ("rent", "Rent & Housing"),
    ("transport", "Transport"),
    ("transportation", "Transport"),
    ("commute", "Transport"),
    ("healthcare", "Healthcare"),
    ("health care", "Healthcare"),
    ("medical", "Healthcare"),
    ("health", "Healthcare"),
    ("entertainment", "Entertainment"),
    ("education", "Education"),
    ("subscriptions", "Subscriptions"),
    ("subscription", "Subscriptions"),
    ("shopping", "Shopping"),
    ("travel", "Travel"),
    ("other", "Other"),
]

AGGREGATE_TRIGGERS = (
    "total",
    "sum",
    "how much",
    "spent",
    "spend",
    "spending",
    "count",
    "how many",
    "number of",
    "average",
    "avg",
    "mean",
    "breakdown",
    "by category",
    "per category",
    "category wise",
    "category-wise",
    "most expensive",
    "highest",
    "largest",
    "biggest",
    "lowest",
    "smallest",
    "cheapest",
    "all expenses",
)

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "i", "me", "my", "mine", "we", "our", "you", "your",
    "in", "on", "at", "for", "from", "to", "of", "by", "with", "about",
    "and", "or", "but", "if", "that", "this", "these", "those", "what",
    "which", "who", "whom", "where", "when", "why", "how", "did", "do",
    "does", "have", "has", "had", "can", "could", "would", "should", "will",
    "all", "any", "some", "many", "much", "total", "sum", "spend", "spent",
    "spending", "expense", "expenses", "money", "cost", "costs", "paid", "pay",
    "purchase", "purchases", "bought", "buy", "find", "show", "list", "give",
    "tell", "search", "look", "up", "receipt", "receipts", "note", "notes",
    "tagged", "tag", "tags", "category", "categories", "month", "year", "last",
    "count", "number", "average", "avg", "mean", "breakdown", "wise", "per",
    "highest", "largest", "biggest", "most", "expensive", "lowest", "smallest",
    "cheapest", "transactions", "transaction", "items", "item", "between",
    "during", "overall", "entire", "record", "records", "rupees", "inr", "rs",
    "everything", "anything", "there", "please", "me", "my", "across", "top",
    "also", "into", "over", "under", "each", "made", "used", "related",
    "mention", "mentions", "mentioning", "matching", "match", "contain",
    "contains", "containing", "with", "without", "for",
}


@dataclass
class ParsedQuery:
    raw: str
    is_aggregate: bool = False
    is_count: bool = False
    is_average: bool = False
    is_breakdown: bool = False
    is_extreme: str | None = None  # "max" | "min"
    category: str | None = None
    tag: str | None = None
    start_date: str | None = None
    end_date: str | None = None
    month_label: str | None = None
    year_month: tuple[int, int] | None = None
    keywords: list[str] = field(default_factory=list)


@dataclass
class ChatAnswer:
    answer: str
    mode: str  # "sql_aggregate" | "rag_search" | "mixed" | "no_match" | "error"
    sources: list[dict[str, Any]] = field(default_factory=list)
    computed_total: float | None = None
    computed_count: int | None = None
    used_llm: bool = False
    notice: str | None = None


def _month_bounds(year: int, month: int) -> tuple[str, str]:
    last_day = calendar.monthrange(year, month)[1]
    return (f"{year:04d}-{month:02d}-01", f"{year:04d}-{month:02d}-{last_day:02d}")


def _extract_date_filters(text_lower: str, reference_date: date) -> tuple[
    str | None, str | None, tuple[int, int] | None, str | None, str
]:
    """Extract ISO date ranges, YYYY-MM, or month names from natural language."""
    working = text_lower

    # 1. Explicit date range: "from 2026-10-01 to 2026-10-15" / "between ... and ..."
    range_match = re.search(
        r"(?:from|between)\s+(\d{4}-\d{2}-\d{2})\s+(?:to|and)\s+(\d{4}-\d{2}-\d{2})",
        working,
    )
    if range_match:
        s, e = range_match.group(1), range_match.group(2)
        if s > e:
            s, e = e, s
        working = working[: range_match.start()] + " " + working[range_match.end() :]
        return (s, e, None, f"{s} to {e}", working)

    # 2. Explicit YYYY-MM
    ym_match = re.search(r"\b(20\d{2})-(0[1-9]|1[0-2])\b", working)
    if ym_match:
        y, m = int(ym_match.group(1)), int(ym_match.group(2))
        s, e = _month_bounds(y, m)
        working = working[: ym_match.start()] + " " + working[ym_match.end() :]
        return (s, e, (y, m), f"{calendar.month_name[m]} {y}", working)

    # 3. Relative month terms
    if "this month" in working:
        y, m = reference_date.year, reference_date.month
        s, e = _month_bounds(y, m)
        working = working.replace("this month", " ")
        return (s, e, (y, m), f"{calendar.month_name[m]} {y}", working)

    if "last month" in working or "previous month" in working:
        if reference_date.month == 1:
            y, m = reference_date.year - 1, 12
        else:
            y, m = reference_date.year, reference_date.month - 1
        s, e = _month_bounds(y, m)
        working = working.replace("last month", " ").replace("previous month", " ")
        return (s, e, (y, m), f"{calendar.month_name[m]} {y}", working)

    # 4. Month name (+ optional year)
    month_names_pattern = "|".join(sorted(MONTH_MAP.keys(), key=len, reverse=True))
    m_match = re.search(
        rf"\b({month_names_pattern})\b(?:\s+(20\d{{2}}))?",
        working,
    )
    if m_match:
        m = MONTH_MAP[m_match.group(1)]
        y = int(m_match.group(2)) if m_match.group(2) else reference_date.year
        s, e = _month_bounds(y, m)
        working = working[: m_match.start()] + " " + working[m_match.end() :]
        return (s, e, (y, m), f"{calendar.month_name[m]} {y}", working)

    # 5. Standalone year (e.g. "in 2026")
    y_match = re.search(r"\bin\s+(20\d{2})\b", working)
    if y_match:
        y = int(y_match.group(1))
        working = working[: y_match.start()] + " " + working[y_match.end() :]
        return (f"{y}-01-01", f"{y}-12-31", None, str(y), working)

    return (None, None, None, None, working)


def parse_question(
    question: str,
    existing_categories: list[str] | None = None,
    existing_tags: list[str] | None = None,
    reference_date: date | None = None,
) -> ParsedQuery:
    """Deterministically parse intents, filters, and search keywords from a question."""
    ref = reference_date or date.today()
    lower = question.strip().lower()

    parsed = ParsedQuery(raw=question.strip())

    # Date extraction first
    s_date, e_date, ym, m_label, residual = _extract_date_filters(lower, ref)
    parsed.start_date = s_date
    parsed.end_date = e_date
    parsed.year_month = ym
    parsed.month_label = m_label

    # Tag extraction: #tag or "tag foo" / "tagged foo"
    tag_match = re.search(r"#([a-z0-9_-]+)", residual)
    if not tag_match:
        tag_match = re.search(r"\b(?:tagged|with tag|tag)\s+([a-z0-9_-]+)\b", residual)
    if tag_match:
        parsed.tag = tag_match.group(1).lower()
        residual = residual[: tag_match.start()] + " " + residual[tag_match.end() :]
    elif existing_tags:
        for known_tag in sorted(existing_tags, key=len, reverse=True):
            if re.search(rf"\b{re.escape(known_tag.lower())}\b", residual):
                # Only treat as strict tag filter if question explicitly mentions it with "as tag" or
                # word matches an unambiguous tag like "recurring", "festival", "commute", "work".
                if known_tag.lower() in {"work", "office", "home", "personal", "commute", "family", "festival", "weekend", "recurring", "receipt"}:
                    parsed.tag = known_tag.lower()
                    residual = re.sub(rf"\b{re.escape(known_tag.lower())}\b", " ", residual)
                    break

    # Aggregation intents
    if any(tok in lower for tok in ("breakdown", "by category", "per category", "category wise", "category-wise")):
        parsed.is_breakdown = True
        parsed.is_aggregate = True
    if any(tok in lower for tok in ("how many", "number of", "count")):
        parsed.is_count = True
        parsed.is_aggregate = True
    if any(tok in lower for tok in ("average", "avg", "mean")):
        parsed.is_average = True
        parsed.is_aggregate = True
    if any(tok in lower for tok in ("most expensive", "highest", "largest", "biggest")):
        parsed.is_extreme = "max"
        parsed.is_aggregate = True
    elif any(tok in lower for tok in ("lowest", "smallest", "cheapest")):
        parsed.is_extreme = "min"
        parsed.is_aggregate = True
    if any(tok in lower for tok in AGGREGATE_TRIGGERS):
        parsed.is_aggregate = True

    # Category extraction (check custom DB categories first, then aliases)
    matched_cat: str | None = None
    if existing_categories:
        for cat in sorted(existing_categories, key=len, reverse=True):
            pat = rf"\b{re.escape(cat.lower())}\b"
            if re.search(pat, residual):
                matched_cat = cat
                residual = re.sub(pat, " ", residual)
                break
    if not matched_cat:
        for alias, canonical in CATEGORY_ALIASES:
            pat = rf"\b{re.escape(alias)}\b"
            if re.search(pat, residual):
                matched_cat = canonical
                residual = re.sub(pat, " ", residual)
                break
    parsed.category = matched_cat

    # Extract residual semantic keywords for RAG / mixed queries
    tokens = re.findall(r"[a-z0-9]+", residual)
    keywords: list[str] = []
    for tok in tokens:
        if len(tok) <= 1 or tok in STOP_WORDS:
            continue
        if tok.isdigit() and len(tok) == 4:
            continue
        if tok not in keywords:
            keywords.append(tok)
    parsed.keywords = keywords

    return parsed


def _format_source_line(exp: dict[str, Any]) -> str:
    tag_part = f" | Tag: #{exp['tag']}" if exp.get("tag") else ""
    receipt_part = ""
    if exp.get("receipt_text"):
        snippet = " ".join(str(exp["receipt_text"]).split())[:140]
        receipt_part = f" | Receipt: {snippet}"
    return (
        f"#{exp['id']} | {exp['expense_date']} | {format_inr(exp['amount'])} | "
        f"{exp['category']}{tag_part} | Note: {exp.get('note', '')}{receipt_part}"
    )


def _describe_scope(parsed: ParsedQuery) -> str:
    bits: list[str] = []
    if parsed.category:
        bits.append(f"category '{parsed.category}'")
    if parsed.tag:
        bits.append(f"tag '#{parsed.tag}'")
    if parsed.month_label:
        bits.append(parsed.month_label)
    if parsed.keywords:
        bits.append(f"matching {', '.join(repr(k) for k in parsed.keywords)}")
    return " for " + ", ".join(bits) if bits else " across all expenses"


class ExpenseRAGEngine:
    """Routes natural-language questions to parameterized SQL, ChromaDB RAG, or mixed mode."""

    def __init__(
        self,
        db: ExpenseDB,
        vector_store: ExpenseVectorStore | None = None,
        llm_client: BaseLLMClient | None = None,
        max_distance: float = RAG_MAX_DISTANCE,
        top_k: int = RAG_TOP_K,
    ) -> None:
        self.db = db
        self.vector_store = vector_store
        self.llm_client = llm_client or get_llm_client()
        self.max_distance = max_distance
        self.top_k = top_k

    def _try_llm(
        self,
        question: str,
        sources: list[dict[str, Any]],
        verified_summary: str | None,
        fallback_text: str,
    ) -> tuple[str, bool, str | None]:
        """Use the LLM strictly for phrasing; gracefully fall back if offline."""
        if not self.llm_client:
            return (fallback_text, False, None)
        available, reason = self.llm_client.is_available()
        if not available:
            return (
                fallback_text,
                False,
                f"LLM offline — showing exact data-backed answer. ({reason})",
            )
        try:
            context_lines = [_format_source_line(e) for e in sources[:12]]
            phrased = self.llm_client.answer_from_context(
                question=question,
                context_lines=context_lines,
                verified_summary=verified_summary,
            )
            return (phrased, True, None)
        except LLMUnavailableError as exc:
            return (
                fallback_text,
                False,
                f"LLM unavailable — showing exact data-backed answer. ({exc})",
            )

    def _reference_date(self) -> date:
        """Use the latest expense date's month as reference when guessing omitted years."""
        months = self.db.get_available_months()
        if months:
            y, m = (int(x) for x in months[0].split("-"))
            return date(y, m, 1)
        return date.today()

    def _search_expenses(
        self,
        query: str,
        parsed: ParsedQuery,
    ) -> list[dict[str, Any]]:
        """Hybrid search: exact lexical matches + ChromaDB semantic matches, hydrated from SQLite."""
        matched_ids: list[int] = []
        seen: set[int] = set()

        def _add_id(eid: int) -> None:
            if eid not in seen:
                seen.add(eid)
                matched_ids.append(eid)

        # 1. Exact lexical match over SQLite notes/receipts/tags/category for high precision
        if parsed.keywords:
            candidates = self.db.list_expenses(
                category=parsed.category,
                tag=parsed.tag,
                start_date=parsed.start_date,
                end_date=parsed.end_date,
            )
            kw_lowers = [k.lower() for k in parsed.keywords]
            for exp in candidates:
                haystack = " ".join(
                    [
                        exp.get("note", ""),
                        exp.get("receipt_text", ""),
                        exp.get("tag", ""),
                        exp.get("category", ""),
                    ]
                ).lower()
                if all(k in haystack for k in kw_lowers):
                    _add_id(exp["id"])

            # For multi-word queries where all terms don't literally appear together,
            # fall back to vector search below (don't blindly match on generic words).

        # 2. Vector semantic search via ChromaDB (if available)
        if self.vector_store is not None:
            search_text = " ".join(parsed.keywords) if parsed.keywords else query
            hits = self.vector_store.search(
                query=search_text,
                n_results=self.top_k,
                max_distance=self.max_distance,
            )
            for hit in hits:
                _add_id(hit["expense_id"])

        if not matched_ids:
            return []

        # 3. Always hydrate authoritative records from SQLite (never trust stale vector metadata)
        rows = self.db.get_expenses_by_ids(matched_ids)

        # 4. Enforce explicit SQL-equivalent filters in Python
        filtered: list[dict[str, Any]] = []
        for exp in rows:
            if parsed.category and exp["category"].lower() != parsed.category.lower():
                continue
            if parsed.tag and exp["tag"].lower() != parsed.tag.lower():
                continue
            if parsed.start_date and exp["expense_date"] < parsed.start_date:
                continue
            if parsed.end_date and exp["expense_date"] > parsed.end_date:
                continue
            filtered.append(exp)

        # Keep order consistent: newest first
        filtered.sort(key=lambda e: (e["expense_date"], e["id"]), reverse=True)
        return filtered

    def answer(self, question: str) -> ChatAnswer:
        """Answer a plain-language expense question safely."""
        clean_q = (question or "").strip()
        if not clean_q:
            return ChatAnswer(
                answer="Please enter a question about your expenses.",
                mode="error",
                sources=[],
            )

        parsed = parse_question(
            clean_q,
            existing_categories=self.db.get_distinct_categories(),
            existing_tags=self.db.get_distinct_tags(),
            reference_date=self._reference_date(),
        )

        # Path 1: Pure parameterized SQL aggregation (no residual semantic keywords)
        if parsed.is_aggregate and not parsed.keywords:
            return self._handle_sql_aggregate(parsed)

        # Path 2: Mixed question (semantic/keyword search + sum/count in code)
        if parsed.is_aggregate and parsed.keywords:
            return self._handle_mixed(parsed)

        # Path 3: RAG search over notes and receipts
        return self._handle_rag_search(parsed)

    def _handle_sql_aggregate(self, parsed: ParsedQuery) -> ChatAnswer:
        scope = _describe_scope(parsed)

        if parsed.is_breakdown:
            rows = self.db.get_total_by_category(
                start_date=parsed.start_date,
                end_date=parsed.end_date,
                tag=parsed.tag,
            )
            if not rows:
                return ChatAnswer(answer=NO_MATCH_MESSAGE, mode="no_match", sources=[])
            sources = self.db.list_expenses(
                tag=parsed.tag,
                start_date=parsed.start_date,
                end_date=parsed.end_date,
            )
            grand_total = self.db.sum_expenses_in_code(sources)
            lines = [
                f"- {r['category']}: {format_inr(r['total'])} ({r['count']} expenses)"
                for r in rows
            ]
            verified = (
                f"Grand total{scope}: {format_inr(grand_total)} across {len(sources)} expenses.\n"
                + "\n".join(lines)
            )
            fallback = f"Spending breakdown{scope} (Total: {format_inr(grand_total)}, {len(sources)} expenses):\n" + "\n".join(lines)
            text, used_llm, notice = self._try_llm(parsed.raw, sources, verified, fallback)
            return ChatAnswer(
                answer=text,
                mode="sql_aggregate",
                sources=sources,
                computed_total=grand_total,
                computed_count=len(sources),
                used_llm=used_llm,
                notice=notice,
            )

        sources = self.db.list_expenses(
            category=parsed.category,
            tag=parsed.tag,
            start_date=parsed.start_date,
            end_date=parsed.end_date,
        )
        summary = self.db.get_total_and_count(
            category=parsed.category,
            tag=parsed.tag,
            start_date=parsed.start_date,
            end_date=parsed.end_date,
        )
        if summary["count"] == 0:
            return ChatAnswer(answer=NO_MATCH_MESSAGE, mode="no_match", sources=[])

        total = summary["total"]
        count = summary["count"]
        avg = round(total / count, 2)

        if parsed.is_extreme == "max":
            target = max(sources, key=lambda e: e["amount"])
            verified = (
                f"Highest expense{scope}: #{target['id']} — {format_inr(target['amount'])} "
                f"({target['category']}) on {target['expense_date']} ({target['note']})."
            )
            fallback = verified
            text, used_llm, notice = self._try_llm(parsed.raw, [target], verified, fallback)
            return ChatAnswer(
                answer=text,
                mode="sql_aggregate",
                sources=[target],
                computed_total=target["amount"],
                computed_count=1,
                used_llm=used_llm,
                notice=notice,
            )

        if parsed.is_extreme == "min":
            target = min(sources, key=lambda e: e["amount"])
            verified = (
                f"Lowest expense{scope}: #{target['id']} — {format_inr(target['amount'])} "
                f"({target['category']}) on {target['expense_date']} ({target['note']})."
            )
            fallback = verified
            text, used_llm, notice = self._try_llm(parsed.raw, [target], verified, fallback)
            return ChatAnswer(
                answer=text,
                mode="sql_aggregate",
                sources=[target],
                computed_total=target["amount"],
                computed_count=1,
                used_llm=used_llm,
                notice=notice,
            )

        if parsed.is_average:
            verified = (
                f"Average expense{scope}: {format_inr(avg)} "
                f"(Total: {format_inr(total)} across {count} expenses)."
            )
        elif parsed.is_count:
            verified = (
                f"Count{scope}: {count} expense{'s' if count != 1 else ''} "
                f"(Total: {format_inr(total)})."
            )
        else:
            verified = (
                f"Total{scope}: {format_inr(total)} across "
                f"{count} expense{'s' if count != 1 else ''}."
            )

        text, used_llm, notice = self._try_llm(parsed.raw, sources, verified, verified)
        return ChatAnswer(
            answer=text,
            mode="sql_aggregate",
            sources=sources,
            computed_total=total,
            computed_count=count,
            used_llm=used_llm,
            notice=notice,
        )

    def _handle_mixed(self, parsed: ParsedQuery) -> ChatAnswer:
        matched = self._search_expenses(parsed.raw, parsed)
        if not matched:
            return ChatAnswer(answer=NO_MATCH_MESSAGE, mode="no_match", sources=[])

        total = self.db.sum_expenses_in_code(matched)
        count = len(matched)
        scope = _describe_scope(parsed)
        verified = (
            f"Found {count} matching expense{'s' if count != 1 else ''}{scope}. "
            f"Exact combined total (summed in code): {format_inr(total)}."
        )
        if parsed.is_average:
            avg = round(total / count, 2)
            verified += f" Average: {format_inr(avg)}."

        fallback_lines = [verified]
        for exp in matched[:8]:
            fallback_lines.append(f"- {_format_source_line(exp)}")
        fallback = "\n".join(fallback_lines)

        text, used_llm, notice = self._try_llm(parsed.raw, matched, verified, fallback)
        return ChatAnswer(
            answer=text,
            mode="mixed",
            sources=matched,
            computed_total=total,
            computed_count=count,
            used_llm=used_llm,
            notice=notice,
        )

    def _handle_rag_search(self, parsed: ParsedQuery) -> ChatAnswer:
        matched = self._search_expenses(parsed.raw, parsed)
        if not matched:
            return ChatAnswer(answer=NO_MATCH_MESSAGE, mode="no_match", sources=[])

        total = self.db.sum_expenses_in_code(matched)
        count = len(matched)
        verified = (
            f"Found {count} matching expense{'s' if count != 1 else ''} "
            f"(combined total: {format_inr(total)})."
        )
        fallback_lines = [verified]
        for exp in matched[:10]:
            fallback_lines.append(f"- {_format_source_line(exp)}")
        fallback = "\n".join(fallback_lines)

        text, used_llm, notice = self._try_llm(parsed.raw, matched, verified, fallback)
        return ChatAnswer(
            answer=text,
            mode="rag_search",
            sources=matched,
            computed_total=total,
            computed_count=count,
            used_llm=used_llm,
            notice=notice,
        )
