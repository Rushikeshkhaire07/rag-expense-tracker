"""SQLite database layer with parameterized CRUD and aggregation functions.

All SQL statements use ? placeholders — never string interpolation of user input
and never LLM-generated SQL. Optional sync hooks keep ChromaDB in sync when
expenses are added, updated, or deleted (wired up in Phase 3).
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Iterator

from src.config import DB_PATH
from src.validators import validate_date, validate_expense_payload


def _round_money(value: float | int | None) -> float:
    """Round a monetary total to 2 decimal places using HALF_UP."""
    if value is None:
        return 0.0
    return float(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": int(row["id"]),
        "amount": _round_money(row["amount"]),
        "category": row["category"],
        "expense_date": row["expense_date"],
        "note": row["note"],
        "tag": row["tag"],
        "receipt_text": row["receipt_text"],
        "receipt_path": row["receipt_path"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


SyncUpsertFn = Callable[[dict[str, Any]], None]
SyncDeleteFn = Callable[[int], None]


class ExpenseDB:
    """Manages SQLite persistence, CRUD, and parameterized totals for expenses."""

    def __init__(
        self,
        db_path: Path | str = DB_PATH,
        on_upsert: SyncUpsertFn | None = None,
        on_delete: SyncDeleteFn | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._on_upsert = on_upsert
        self._on_delete = on_delete
        self.init_db()

    def set_sync_hooks(
        self,
        on_upsert: SyncUpsertFn | None = None,
        on_delete: SyncDeleteFn | None = None,
    ) -> None:
        """Register callbacks invoked whenever expenses are added, edited, or deleted."""
        self._on_upsert = on_upsert
        self._on_delete = on_delete

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        """Create the expenses table and indexes if they do not exist."""
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS expenses (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    amount REAL NOT NULL CHECK (amount > 0),
                    category TEXT NOT NULL,
                    expense_date TEXT NOT NULL,
                    note TEXT NOT NULL DEFAULT '',
                    tag TEXT NOT NULL DEFAULT '',
                    receipt_text TEXT NOT NULL DEFAULT '',
                    receipt_path TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL DEFAULT (datetime('now')),
                    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_expenses_date ON expenses (expense_date)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_expenses_category ON expenses (category)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_expenses_tag ON expenses (tag)"
            )

    # ------------------------------------------------------------------
    # CRUD Operations
    # ------------------------------------------------------------------

    def add_expense(
        self,
        amount: Any,
        category: str,
        expense_date: Any,
        note: str = "",
        tag: str = "",
        receipt_text: str = "",
        receipt_path: str = "",
    ) -> dict[str, Any]:
        """Validate, insert an expense into SQLite, and trigger sync hook."""
        payload = validate_expense_payload(
            amount=amount,
            category=category,
            expense_date=expense_date,
            note=note,
            tag=tag,
            receipt_text=receipt_text,
            receipt_path=receipt_path,
        )
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO expenses
                    (amount, category, expense_date, note, tag, receipt_text, receipt_path)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    payload["amount"],
                    payload["category"],
                    payload["expense_date"],
                    payload["note"],
                    payload["tag"],
                    payload["receipt_text"],
                    payload["receipt_path"],
                ),
            )
            new_id = int(cursor.lastrowid)
            row = conn.execute(
                "SELECT * FROM expenses WHERE id = ?", (new_id,)
            ).fetchone()

        expense = _row_to_dict(row)
        if self._on_upsert is not None:
            self._on_upsert(expense)
        return expense

    def get_expense(self, expense_id: int) -> dict[str, Any] | None:
        """Fetch a single expense by ID, or None if not found."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM expenses WHERE id = ?", (int(expense_id),)
            ).fetchone()
        return _row_to_dict(row) if row else None

    def get_expenses_by_ids(self, expense_ids: Sequence[int]) -> list[dict[str, Any]]:
        """Fetch expenses matching the supplied IDs using parameterized SQL."""
        unique_ids = list(dict.fromkeys(int(i) for i in expense_ids))
        if not unique_ids:
            return []
        placeholders = ",".join("?" for _ in unique_ids)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM expenses
                WHERE id IN ({placeholders})
                ORDER BY expense_date DESC, id DESC
                """,
                unique_ids,
            ).fetchall()
        return [_row_to_dict(r) for r in rows]

    def update_expense(
        self,
        expense_id: int,
        amount: Any,
        category: str,
        expense_date: Any,
        note: str = "",
        tag: str = "",
        receipt_text: str | None = None,
        receipt_path: str | None = None,
    ) -> dict[str, Any]:
        """Validate and update an existing expense, then trigger sync hook."""
        existing = self.get_expense(expense_id)
        if existing is None:
            raise LookupError(f"Expense #{expense_id} not found.")

        payload = validate_expense_payload(
            amount=amount,
            category=category,
            expense_date=expense_date,
            note=note,
            tag=tag,
            receipt_text=(
                existing["receipt_text"] if receipt_text is None else receipt_text
            ),
            receipt_path=(
                existing["receipt_path"] if receipt_path is None else receipt_path
            ),
        )
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE expenses
                SET amount = ?,
                    category = ?,
                    expense_date = ?,
                    note = ?,
                    tag = ?,
                    receipt_text = ?,
                    receipt_path = ?,
                    updated_at = datetime('now')
                WHERE id = ?
                """,
                (
                    payload["amount"],
                    payload["category"],
                    payload["expense_date"],
                    payload["note"],
                    payload["tag"],
                    payload["receipt_text"],
                    payload["receipt_path"],
                    int(expense_id),
                ),
            )
            row = conn.execute(
                "SELECT * FROM expenses WHERE id = ?", (int(expense_id),)
            ).fetchone()

        updated = _row_to_dict(row)
        if self._on_upsert is not None:
            self._on_upsert(updated)
        return updated

    def delete_expense(self, expense_id: int) -> bool:
        """Delete an expense by ID and trigger delete sync hook."""
        exp_id = int(expense_id)
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM expenses WHERE id = ?", (exp_id,))
            deleted = cursor.rowcount > 0

        if deleted and self._on_delete is not None:
            self._on_delete(exp_id)
        return deleted

    def list_expenses(
        self,
        category: str | None = None,
        tag: str | None = None,
        start_date: Any = None,
        end_date: Any = None,
        search_text: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """List expenses with optional parameterized filters."""
        clauses, params = self._build_filter_clauses(
            category=category,
            tag=tag,
            start_date=start_date,
            end_date=end_date,
            search_text=search_text,
        )
        sql = "SELECT * FROM expenses"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY expense_date DESC, id DESC"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(max(1, int(limit)))

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [_row_to_dict(r) for r in rows]

    def get_distinct_categories(self) -> list[str]:
        """Return distinct categories present in the database."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT category FROM expenses ORDER BY category ASC"
            ).fetchall()
        return [str(r["category"]) for r in rows]

    def get_distinct_tags(self) -> list[str]:
        """Return distinct non-empty tags present in the database."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT tag FROM expenses WHERE tag != '' ORDER BY tag ASC"
            ).fetchall()
        return [str(r["tag"]) for r in rows]

    # ------------------------------------------------------------------
    # Parameterized Aggregation / Total Functions (Never LLM-calculated)
    # ------------------------------------------------------------------

    @staticmethod
    def _build_filter_clauses(
        category: str | None = None,
        tag: str | None = None,
        start_date: Any = None,
        end_date: Any = None,
        search_text: str | None = None,
    ) -> tuple[list[str], list[Any]]:
        clauses: list[str] = []
        params: list[Any] = []

        if category and category.strip():
            clauses.append("LOWER(category) = LOWER(?)")
            params.append(category.strip())
        if tag and tag.strip():
            clauses.append("LOWER(tag) = LOWER(?)")
            params.append(tag.strip().lstrip("#"))
        if start_date:
            clauses.append("expense_date >= ?")
            params.append(validate_date(start_date))
        if end_date:
            clauses.append("expense_date <= ?")
            params.append(validate_date(end_date))
        if search_text and search_text.strip():
            like = f"%{search_text.strip()}%"
            clauses.append(
                "(LOWER(note) LIKE LOWER(?) OR LOWER(receipt_text) LIKE LOWER(?) OR LOWER(tag) LIKE LOWER(?) OR LOWER(category) LIKE LOWER(?))"
            )
            params.extend([like, like, like, like])

        return clauses, params

    def get_total_and_count(
        self,
        category: str | None = None,
        tag: str | None = None,
        start_date: Any = None,
        end_date: Any = None,
        search_text: str | None = None,
    ) -> dict[str, Any]:
        """Compute exact SQL SUM and COUNT with optional parameterized filters."""
        clauses, params = self._build_filter_clauses(
            category=category,
            tag=tag,
            start_date=start_date,
            end_date=end_date,
            search_text=search_text,
        )
        sql = "SELECT COALESCE(SUM(amount), 0.0) AS total, COUNT(*) AS count FROM expenses"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)

        with self._connect() as conn:
            row = conn.execute(sql, params).fetchone()
        return {
            "total": _round_money(row["total"]),
            "count": int(row["count"]),
        }

    def get_total_by_month(
        self,
        year: int,
        month: int,
        category: str | None = None,
        tag: str | None = None,
    ) -> dict[str, Any]:
        """Return exact total and count for a given calendar month (YYYY-MM)."""
        if not (1 <= int(month) <= 12):
            raise ValueError("Month must be between 1 and 12.")
        prefix = f"{int(year):04d}-{int(month):02d}"
        clauses = ["strftime('%Y-%m', expense_date) = ?"]
        params: list[Any] = [prefix]

        if category and category.strip():
            clauses.append("LOWER(category) = LOWER(?)")
            params.append(category.strip())
        if tag and tag.strip():
            clauses.append("LOWER(tag) = LOWER(?)")
            params.append(tag.strip().lstrip("#"))

        sql = (
            "SELECT COALESCE(SUM(amount), 0.0) AS total, COUNT(*) AS count "
            "FROM expenses WHERE " + " AND ".join(clauses)
        )
        with self._connect() as conn:
            row = conn.execute(sql, params).fetchone()
        return {
            "month": prefix,
            "total": _round_money(row["total"]),
            "count": int(row["count"]),
        }

    def get_total_by_category(
        self,
        start_date: Any = None,
        end_date: Any = None,
        tag: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return totals and counts grouped by category, highest spend first."""
        clauses, params = self._build_filter_clauses(
            tag=tag, start_date=start_date, end_date=end_date
        )
        sql = (
            "SELECT category, COALESCE(SUM(amount), 0.0) AS total, COUNT(*) AS count "
            "FROM expenses"
        )
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " GROUP BY category ORDER BY total DESC, category ASC"

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [
            {
                "category": str(r["category"]),
                "total": _round_money(r["total"]),
                "count": int(r["count"]),
            }
            for r in rows
        ]

    def get_daily_totals(
        self,
        start_date: Any = None,
        end_date: Any = None,
        category: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return totals and counts grouped by date ascending."""
        clauses, params = self._build_filter_clauses(
            category=category, start_date=start_date, end_date=end_date
        )
        sql = (
            "SELECT expense_date, COALESCE(SUM(amount), 0.0) AS total, COUNT(*) AS count "
            "FROM expenses"
        )
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " GROUP BY expense_date ORDER BY expense_date ASC"

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [
            {
                "expense_date": str(r["expense_date"]),
                "total": _round_money(r["total"]),
                "count": int(r["count"]),
            }
            for r in rows
        ]

    def get_available_months(self) -> list[str]:
        """Return distinct YYYY-MM values present in the database, newest first."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT strftime('%Y-%m', expense_date) AS ym "
                "FROM expenses ORDER BY ym DESC"
            ).fetchall()
        return [str(r["ym"]) for r in rows if r["ym"]]

    @staticmethod
    def sum_expenses_in_code(expenses: Sequence[dict[str, Any]]) -> float:
        """Deterministically sum amounts for a list of expense dicts using Decimal."""
        total = Decimal("0.00")
        for exp in expenses:
            total += Decimal(str(exp["amount"]))
        return float(total.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
