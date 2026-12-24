"""Tests for parameterized total functions, sync hooks, OCR parsing, and RAG routing.

Runs with both `pytest` and stdlib `python -m unittest tests/test_totals.py`.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import NO_MATCH_MESSAGE
from src.db import ExpenseDB
from src.llm_client import BaseLLMClient, LLMUnavailableError
from src.ocr import UnreadableReceiptError, parse_receipt_fields
from src.rag_engine import ExpenseRAGEngine
from src.sample_data import SAMPLE_EXPENSES, seed_database
from src.validators import format_inr, validate_amount


class OfflineLLMStub(BaseLLMClient):
    """Stub simulating Ollama not running."""

    provider_name = "ollama"
    model = "llama3.2"

    def is_available(self) -> tuple[bool, str]:
        return (False, "Ollama is not running.")

    def list_models(self) -> list[str]:
        return []

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> str:
        raise LLMUnavailableError("Ollama is not running.")


class FakeVectorStore:
    """In-memory stub simulating ChromaDB hits for deterministic unit tests."""

    def __init__(self, hits: list[dict] | None = None) -> None:
        self._hits = hits or []

    def search(self, query: str, n_results: int = 12, max_distance: float | None = None, where=None):
        return self._hits[:n_results]


class TestExpenseTotalsAndRules(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "test_expenses.db"
        self.sync_events: list[tuple[str, int]] = []
        self.db = ExpenseDB(
            self.db_path,
            on_upsert=lambda exp: self.sync_events.append(("upsert", exp["id"])),
            on_delete=lambda eid: self.sync_events.append(("delete", eid)),
        )
        self.inserted = seed_database(self.db, reset=True)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_sample_data_has_exact_50_expenses(self) -> None:
        self.assertEqual(len(SAMPLE_EXPENSES), 50)
        self.assertEqual(self.inserted, 50)
        self.assertEqual(len(self.db.list_expenses()), 50)

    def test_grand_total_matches_code_sum(self) -> None:
        summary = self.db.get_total_and_count()
        all_rows = self.db.list_expenses()
        self.assertEqual(summary["count"], 50)
        self.assertEqual(summary["total"], self.db.sum_expenses_in_code(all_rows))

    def test_category_totals_sum_to_grand_total(self) -> None:
        by_cat = self.db.get_total_by_category()
        cat_sum = self.db.sum_expenses_in_code([{"amount": r["total"]} for r in by_cat])
        self.assertEqual(cat_sum, self.db.get_total_and_count()["total"])
        # Sorted descending
        totals = [r["total"] for r in by_cat]
        self.assertEqual(totals, sorted(totals, reverse=True))

    def test_daily_totals_sum_to_grand_total(self) -> None:
        daily = self.db.get_daily_totals()
        daily_sum = self.db.sum_expenses_in_code([{"amount": r["total"]} for r in daily])
        self.assertEqual(daily_sum, self.db.get_total_and_count()["total"])
        dates = [r["expense_date"] for r in daily]
        self.assertEqual(dates, sorted(dates))

    def test_monthly_totals_sum_to_grand_total(self) -> None:
        oct_m = self.db.get_total_by_month(2026, 10)
        nov_m = self.db.get_total_by_month(2026, 11)
        dec_m = self.db.get_total_by_month(2026, 12)
        self.assertEqual(oct_m["count"] + nov_m["count"] + dec_m["count"], 50)
        combined = self.db.sum_expenses_in_code(
            [{"amount": oct_m["total"]}, {"amount": nov_m["total"]}, {"amount": dec_m["total"]}]
        )
        self.assertEqual(combined, self.db.get_total_and_count()["total"])

    def test_monthly_total_with_category_and_tag_filters(self) -> None:
        food_nov = self.db.get_total_by_month(2026, 11, category="Food & Dining")
        expected_rows = self.db.list_expenses(
            category="Food & Dining",
            start_date="2026-11-01",
            end_date="2026-11-30",
        )
        self.assertEqual(food_nov["count"], len(expected_rows))
        self.assertEqual(food_nov["total"], self.db.sum_expenses_in_code(expected_rows))

        rec_oct = self.db.get_total_by_month(2026, 10, tag="recurring")
        expected_rec = self.db.list_expenses(
            tag="recurring",
            start_date="2026-10-01",
            end_date="2026-10-31",
        )
        self.assertEqual(rec_oct["count"], len(expected_rec))
        self.assertEqual(rec_oct["total"], self.db.sum_expenses_in_code(expected_rec))

    def test_empty_month_and_invalid_month(self) -> None:
        empty = self.db.get_total_by_month(2025, 1)
        self.assertEqual(empty, {"month": "2025-01", "total": 0.0, "count": 0})
        with self.assertRaises(ValueError):
            self.db.get_total_by_month(2026, 13)

    def test_decimal_precision_in_code_sum(self) -> None:
        self.assertEqual(
            self.db.sum_expenses_in_code([{"amount": 0.1}, {"amount": 0.2}]),
            0.3,
        )
        self.assertEqual(self.db.sum_expenses_in_code([]), 0.0)

    def test_sql_injection_safety(self) -> None:
        res = self.db.get_total_and_count(search_text="' OR 1=1 --")
        self.assertEqual(res, {"total": 0.0, "count": 0})

    def test_sync_hooks_on_add_edit_delete(self) -> None:
        self.sync_events.clear()
        created = self.db.add_expense(125.0, "Other", "2026-12-23", "Parking ticket", "commute")
        self.assertEqual(self.sync_events[-1], ("upsert", created["id"]))
        self.db.update_expense(created["id"], 150.0, "Other", "2026-12-23", "Parking updated", "commute")
        self.assertEqual(self.sync_events[-1], ("upsert", created["id"]))
        deleted = self.db.delete_expense(created["id"])
        self.assertTrue(deleted)
        self.assertEqual(self.sync_events[-1], ("delete", created["id"]))

    def test_inr_currency_formatting_and_validation(self) -> None:
        self.assertEqual(format_inr(125450.5), "₹1,25,450.50")
        self.assertEqual(format_inr(18500), "₹18,500.00")
        for bad in ["", "   ", "-5", "0", "abc", "nan", "inf"]:
            with self.assertRaises(ValueError):
                validate_amount(bad)

    def test_ocr_receipt_parser(self) -> None:
        sample_receipt = """
        TAX INVOICE
        Apollo Pharmacy
        Date: 12/10/2026
        Vitamin D3 540.00
        Subtotal: 1120.00
        GST 12%: 120.00
        Grand Total: Rs. 1,240.00
        """
        parsed = parse_receipt_fields(sample_receipt)
        self.assertEqual(parsed["amount"], 1240.0)
        self.assertEqual(parsed["expense_date"], "2026-10-12")
        self.assertEqual(parsed["category"], "Healthcare")
        self.assertIn("Apollo Pharmacy", parsed["note"])

        with self.assertRaises(UnreadableReceiptError):
            parse_receipt_fields("   ")

    def test_rag_engine_sql_mixed_no_match_and_ollama_offline(self) -> None:
        engine = ExpenseRAGEngine(
            db=self.db,
            vector_store=FakeVectorStore([]),
            llm_client=OfflineLLMStub(),
        )

        # Empty input
        empty_ans = engine.answer("   ")
        self.assertEqual(empty_ans.mode, "error")

        # Pure SQL total (works even when Ollama is offline)
        sql_ans = engine.answer("What is my total spend in November 2026?")
        nov_expected = self.db.get_total_by_month(2026, 11)
        self.assertEqual(sql_ans.mode, "sql_aggregate")
        self.assertEqual(sql_ans.computed_total, nov_expected["total"])
        self.assertEqual(sql_ans.computed_count, nov_expected["count"])
        self.assertFalse(sql_ans.used_llm)
        self.assertIsNotNone(sql_ans.notice)

        # Mixed question (find Swiggy expenses and sum in code)
        mixed_ans = engine.answer("Total spent on Swiggy")
        self.assertEqual(mixed_ans.mode, "mixed")
        self.assertEqual(mixed_ans.computed_count, 3)
        self.assertEqual(mixed_ans.computed_total, 1805.0)
        self.assertEqual(len(mixed_ans.sources), 3)

        # No match must return exact phrase
        miss_ans = engine.answer("How much did I spend on bitcoin?")
        self.assertEqual(miss_ans.mode, "no_match")
        self.assertEqual(miss_ans.answer, NO_MATCH_MESSAGE)
        self.assertEqual(miss_ans.sources, [])


if __name__ == "__main__":
    unittest.main()
