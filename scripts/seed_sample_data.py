"""Seed SQLite (and ChromaDB when available) with the 50 sample expenses."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import CHROMA_DIR, DB_PATH
from src.db import ExpenseDB
from src.sample_data import SAMPLE_EXPENSES, seed_database
from src.validators import format_inr
from src.vector_store import ExpenseVectorStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed 50 sample expenses.")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete existing expenses before seeding.",
    )
    parser.add_argument(
        "--skip-vector",
        action="store_true",
        help="Skip ChromaDB sync (SQLite only).",
    )
    args = parser.parse_args()

    db = ExpenseDB(DB_PATH)
    count = seed_database(db, reset=args.reset)

    if count == 0:
        print(
            f"Database already contains {len(db.list_expenses())} expenses. "
            "Use --reset to replace with the 50 sample expenses."
        )
    else:
        summary = db.get_total_and_count()
        print(
            f"Seeded {count} sample expenses (expected {len(SAMPLE_EXPENSES)}). "
            f"Total: {format_inr(summary['total'])}."
        )

    if not args.skip_vector:
        vs = ExpenseVectorStore(CHROMA_DIR)
        ok, msg = vs.is_available()
        if ok:
            sync_result = vs.sync_with_db(db, force_rebuild=args.reset)
            print(f"ChromaDB synced: {sync_result}")
        else:
            print(f"ChromaDB skipped: {msg}")


if __name__ == "__main__":
    main()
