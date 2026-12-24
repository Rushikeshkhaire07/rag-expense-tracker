"""Quick stdlib-only smoke test for Phase 1 (SQLite CRUD, totals, validation, sync hooks)."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.db import ExpenseDB
from src.validators import format_inr, validate_amount


def run_checks() -> None:
    events: list[tuple[str, int]] = []

    with tempfile.TemporaryDirectory() as tmp:
        db_file = Path(tmp) / "test_expenses.db"
        db = ExpenseDB(
            db_path=db_file,
            on_upsert=lambda exp: events.append(("upsert", exp["id"])),
            on_delete=lambda eid: events.append(("delete", eid)),
        )

        # 1. Create
        e1 = db.add_expense(
            amount="450.50",
            category="Food & Dining",
            expense_date="2026-12-01",
            note="Lunch at Darshini",
            tag="work",
        )
        e2 = db.add_expense(
            amount=1200,
            category="Groceries",
            expense_date="2026-12-05",
            note="Vegetables and milk",
            tag="home",
        )
        e3 = db.add_expense(
            amount=249.75,
            category="Food & Dining",
            expense_date="2026-11-28",
            note="Filter coffee and snacks",
            tag="work",
        )
        assert len(db.list_expenses()) == 3
        assert events == [("upsert", e1["id"]), ("upsert", e2["id"]), ("upsert", e3["id"])]

        # 2. Update
        updated = db.update_expense(
            e1["id"],
            amount=500,
            category="Food & Dining",
            expense_date="2026-12-01",
            note="Lunch at Darshini with team",
            tag="office",
        )
        assert updated["amount"] == 500.0
        assert updated["tag"] == "office"
        assert events[-1] == ("upsert", e1["id"])

        # 3. Parameterized totals & counts
        dec = db.get_total_by_month(2026, 12)
        assert dec == {"month": "2026-12", "total": 1700.0, "count": 2}, dec

        by_cat = db.get_total_by_category()
        assert by_cat[0] == {"category": "Groceries", "total": 1200.0, "count": 1}
        assert by_cat[1] == {"category": "Food & Dining", "total": 749.75, "count": 2}

        assert db.sum_expenses_in_code([e2, e3]) == 1449.75
        assert db.get_total_and_count(search_text="coffee")["total"] == 249.75

        # 4. SQL injection safety check
        inj = db.list_expenses(search_text="' OR 1=1 --")
        assert inj == []

        # 5. Validation checks
        for bad in ["", "   ", "-10", "0", "abc", "NaN", "inf"]:
            try:
                validate_amount(bad)
                raise AssertionError(f"Expected ValueError for amount={bad!r}")
            except ValueError:
                pass

        # 6. Delete
        assert db.delete_expense(e2["id"]) is True
        assert db.delete_expense(e2["id"]) is False
        assert db.get_expense(e2["id"]) is None
        assert events[-1] == ("delete", e2["id"])

        # 7. INR formatting
        assert format_inr(125450.5) == "₹1,25,450.50"
        assert format_inr(450) == "₹450.00"

    print("ALL PHASE 1 CHECKS PASSED!")


if __name__ == "__main__":
    run_checks()
