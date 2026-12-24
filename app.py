"""RAG Expense Tracker — Complete Streamlit Application (Phases 1–5).

Features:
1. Dashboard: monthly totals, MoM deltas, category/date Plotly charts (₹).
2. Expenses (CRUD): Add, Edit, Delete, Filter, Search synced with ChromaDB.
3. Receipt OCR: Upload receipt image -> Tesseract OCR -> confirm/correct -> save.
4. RAG Chat: Plain-language Q&A using parameterized SQL, ChromaDB RAG, and Ollama.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import (
    ALLOWED_RECEIPT_EXTENSIONS,
    CHROMA_DIR,
    CURRENCY_SYMBOL,
    DB_PATH,
    NO_MATCH_MESSAGE,
)
from src.dashboard import render_dashboard
from src.db import ExpenseDB
from src.llm_client import get_llm_client
from src.ocr import (
    OCRUnavailableError,
    UnreadableReceiptError,
    check_tesseract_available,
    extract_text_from_receipt,
    parse_receipt_fields,
    save_receipt_image,
)
from src.rag_engine import ChatAnswer, ExpenseRAGEngine
from src.sample_data import seed_database
from src.validators import format_inr, get_category_options
from src.vector_store import ExpenseVectorStore

st.set_page_config(
    page_title="RAG Expense Tracker",
    page_icon="₹",
    layout="wide",
)


@st.cache_resource
def get_vector_store() -> ExpenseVectorStore:
    """Create a single cached ChromaDB vector store instance."""
    return ExpenseVectorStore(CHROMA_DIR)


@st.cache_resource
def get_db() -> ExpenseDB:
    """Create a cached ExpenseDB wired to keep ChromaDB in sync on add/edit/delete."""
    vs = get_vector_store()
    db = ExpenseDB(
        DB_PATH,
        on_upsert=vs.upsert_expense,
        on_delete=vs.delete_expense,
    )
    return db


def _reset_add_form() -> None:
    st.session_state["add_form_nonce"] = st.session_state.get("add_form_nonce", 0) + 1


def _render_sidebar(db: ExpenseDB, vs: ExpenseVectorStore) -> str | None:
    with st.sidebar:
        st.header("System Status")
        summary = db.get_total_and_count()
        st.metric("Stored Expenses", summary["count"], delta=format_inr(summary["total"]), delta_color="off")

        st.divider()

        # Vector Store (ChromaDB) status & sync control
        vs_ok, vs_msg = vs.is_available()
        if vs_ok:
            vec_count = vs.count()
            in_sync = vec_count == summary["count"]
            if in_sync:
                st.success(f"ChromaDB synced ({vec_count}/{summary['count']})")
            else:
                st.warning(f"ChromaDB out of sync ({vec_count}/{summary['count']})")
            if st.button("Sync Vector Index", width="stretch"):
                with st.spinner("Reconciling SQLite and ChromaDB..."):
                    result = vs.sync_with_db(db)
                st.success(
                    f"Synced {result['total']} records (removed {result['removed']} stale)."
                )
                st.rerun()
        else:
            st.warning(vs_msg)

        # LLM (Ollama / API) status
        selected_model: str | None = None
        llm = get_llm_client()
        llm_ok, llm_msg = llm.is_available()
        models = llm.list_models()
        if models and llm.provider_name == "ollama":
            default_idx = models.index(llm.model) if llm.model in models else 0
            selected_model = st.selectbox("Ollama model", options=models, index=default_idx)
            llm = get_llm_client(model=selected_model)
            llm_ok, llm_msg = llm.is_available()
        if llm_ok:
            st.success(llm_msg)
        else:
            st.warning(llm_msg)

        # Tesseract OCR status
        ocr_ok, ocr_msg = check_tesseract_available()
        if ocr_ok:
            st.success(ocr_msg)
        else:
            st.info(ocr_msg)

        st.divider()
        st.subheader("Sample Data")
        st.caption("Load 50 realistic Indian expenses (Oct–Dec 2026) for testing.")
        replace_existing = st.checkbox(
            "Replace existing expenses",
            value=False,
            key="sidebar_reset_sample",
        )
        if st.button("Load 50 Sample Expenses", width="stretch"):
            with st.spinner("Loading sample expenses..."):
                inserted = seed_database(db, reset=replace_existing)
                if vs_ok:
                    vs.sync_with_db(db, force_rebuild=replace_existing)
            if inserted == 0:
                st.info("DB already has expenses. Tick 'Replace existing expenses' to reload.")
            else:
                st.success(f"Loaded {inserted} sample expenses!")
                st.rerun()

        st.divider()
        st.caption(f"SQLite DB: `{DB_PATH.name}`")
        st.caption("LLM code lives in `src/llm_client.py`")

    return selected_model


# ----------------------------------------------------------------------
# Tab 2: Expenses CRUD (Phase 1 + Receipt indicator & live sync)
# ----------------------------------------------------------------------

def _render_add_expense(db: ExpenseDB) -> None:
    nonce = st.session_state.get("add_form_nonce", 0)
    category_options = get_category_options(db.get_distinct_categories())

    with st.expander("Add New Expense", expanded=False):
        with st.form(key=f"add_expense_form_{nonce}"):
            col1, col2, col3 = st.columns([1.0, 1.3, 1.0])
            with col1:
                raw_amount = st.text_input(
                    f"Amount ({CURRENCY_SYMBOL}) *",
                    placeholder="e.g. 450.00",
                )
            with col2:
                category = st.selectbox("Category *", options=category_options)
            with col3:
                exp_date = st.date_input("Date *", value=date.today())

            col4, col5 = st.columns([2.0, 1.0])
            with col4:
                note = st.text_input(
                    "Note",
                    placeholder="e.g. Lunch at Saravana Bhavan with team",
                )
            with col5:
                tag = st.text_input(
                    "Tag (optional)",
                    placeholder="e.g. work, dining",
                )

            submitted = st.form_submit_button("Save Expense", type="primary")

        if submitted:
            try:
                created = db.add_expense(
                    amount=raw_amount,
                    category=category,
                    expense_date=exp_date,
                    note=note,
                    tag=tag,
                )
                st.success(
                    f"Saved expense #{created['id']}: "
                    f"{format_inr(created['amount'])} ({created['category']}) on {created['expense_date']}."
                )
                _reset_add_form()
                st.rerun()
            except ValueError as err:
                st.error(f"Could not save expense: {err}")
            except Exception as err:
                st.error(f"Database error while saving expense: {err}")


def _render_expense_list(db: ExpenseDB) -> list[dict]:
    st.subheader("Expense History")

    existing_cats = db.get_distinct_categories()
    existing_tags = db.get_distinct_tags()

    f_col1, f_col2, f_col3, f_col4 = st.columns([1.2, 1.0, 1.4, 1.4])
    with f_col1:
        selected_cat = st.selectbox(
            "Filter by Category",
            options=["All"] + existing_cats,
            key="filter_category",
        )
    with f_col2:
        selected_tag = st.selectbox(
            "Filter by Tag",
            options=["All"] + existing_tags,
            key="filter_tag",
        )
    with f_col3:
        search_text = st.text_input(
            "Search notes / receipts / tags",
            placeholder="e.g. swiggy, wifi, uber",
            key="filter_search",
        )
    with f_col4:
        use_dates = st.checkbox("Filter by date range", value=False, key="use_date_filter")
        start_date = None
        end_date = None
        if use_dates:
            d1, d2 = st.columns(2)
            with d1:
                start_date = st.date_input(
                    "From", value=date.today().replace(day=1), key="filter_start_date"
                )
            with d2:
                end_date = st.date_input("To", value=date.today(), key="filter_end_date")

    if use_dates and start_date and end_date and start_date > end_date:
        st.error("'From' date cannot be after 'To' date.")
        return []

    cat_arg = None if selected_cat == "All" else selected_cat
    tag_arg = None if selected_tag == "All" else selected_tag
    search_arg = search_text.strip() or None

    expenses = db.list_expenses(
        category=cat_arg,
        tag=tag_arg,
        start_date=start_date if use_dates else None,
        end_date=end_date if use_dates else None,
        search_text=search_arg,
    )
    summary = db.get_total_and_count(
        category=cat_arg,
        tag=tag_arg,
        start_date=start_date if use_dates else None,
        end_date=end_date if use_dates else None,
        search_text=search_arg,
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Matching Expenses", summary["count"])
    m2.metric("Total Spend", format_inr(summary["total"]))
    avg_spend = summary["total"] / summary["count"] if summary["count"] else 0.0
    m3.metric("Average Expense", format_inr(avg_spend))

    if not expenses:
        st.info("No expenses found matching your filters. Add an expense or load sample data.")
        return []

    df = pd.DataFrame(expenses)[
        ["id", "expense_date", "amount", "category", "tag", "note", "receipt_text"]
    ].copy()
    df["amount_inr"] = df["amount"].apply(format_inr)
    df["receipt_flag"] = df["receipt_text"].apply(lambda t: "Yes" if str(t).strip() else "—")
    display_df = df[
        ["id", "expense_date", "amount_inr", "category", "tag", "note", "receipt_flag"]
    ].rename(
        columns={
            "id": "ID",
            "expense_date": "Date",
            "amount_inr": f"Amount ({CURRENCY_SYMBOL})",
            "category": "Category",
            "tag": "Tag",
            "note": "Note",
            "receipt_flag": "Receipt Text",
        }
    )
    st.dataframe(display_df, width="stretch", hide_index=True)
    return expenses


def _render_edit_delete(db: ExpenseDB, all_expenses: list[dict]) -> None:
    st.subheader("Edit or Delete Expense")
    if not all_expenses:
        st.caption("No expenses available to edit or delete yet.")
        return

    option_map = {
        exp["id"]: (
            f"#{exp['id']} | {exp['expense_date']} | {format_inr(exp['amount'])} | "
            f"{exp['category']} | {exp['note'] or '(no note)'}"
        )
        for exp in all_expenses
    }
    selected_id = st.selectbox(
        "Select an expense",
        options=list(option_map.keys()),
        format_func=lambda eid: option_map[eid],
        key="edit_select_id",
    )
    selected = db.get_expense(selected_id)
    if selected is None:
        st.warning("Selected expense no longer exists. Please refresh.")
        return

    category_options = get_category_options(db.get_distinct_categories())
    cat_index = (
        category_options.index(selected["category"])
        if selected["category"] in category_options
        else 0
    )

    col_edit, col_del = st.columns([2.2, 1.0])
    with col_edit:
        with st.form(key=f"edit_expense_form_{selected['id']}"):
            c1, c2, c3 = st.columns([1.0, 1.3, 1.0])
            with c1:
                new_amount = st.text_input(
                    f"Amount ({CURRENCY_SYMBOL}) *",
                    value=f"{selected['amount']:.2f}",
                )
            with c2:
                new_category = st.selectbox(
                    "Category *",
                    options=category_options,
                    index=cat_index,
                )
            with c3:
                new_date = st.date_input(
                    "Date *",
                    value=date.fromisoformat(selected["expense_date"]),
                )

            c4, c5 = st.columns([2.0, 1.0])
            with c4:
                new_note = st.text_input("Note", value=selected["note"])
            with c5:
                new_tag = st.text_input("Tag", value=selected["tag"])

            if selected.get("receipt_text"):
                new_receipt_text = st.text_area(
                    "Receipt Text (indexed for RAG)",
                    value=selected["receipt_text"],
                    height=100,
                )
            else:
                new_receipt_text = None

            save_changes = st.form_submit_button("Update Expense", type="primary")

        if save_changes:
            try:
                updated = db.update_expense(
                    expense_id=selected["id"],
                    amount=new_amount,
                    category=new_category,
                    expense_date=new_date,
                    note=new_note,
                    tag=new_tag,
                    receipt_text=new_receipt_text,
                )
                st.success(
                    f"Updated expense #{updated['id']}: "
                    f"{format_inr(updated['amount'])} ({updated['category']}) on {updated['expense_date']}."
                )
                st.rerun()
            except ValueError as err:
                st.error(f"Could not update expense: {err}")
            except LookupError as err:
                st.error(str(err))
            except Exception as err:
                st.error(f"Database error while updating expense: {err}")

    with col_del:
        with st.container(border=True):
            st.markdown(f"**Delete Expense #{selected['id']}**")
            st.caption(
                f"{format_inr(selected['amount'])} • {selected['category']} • {selected['expense_date']}"
            )
            confirm = st.checkbox(
                "I confirm I want to permanently delete this expense",
                key=f"confirm_del_{selected['id']}",
            )
            if st.button(
                "Delete Expense",
                disabled=not confirm,
                key=f"btn_del_{selected['id']}",
            ):
                try:
                    deleted = db.delete_expense(selected["id"])
                    if deleted:
                        st.success(f"Deleted expense #{selected['id']}.")
                        st.rerun()
                    else:
                        st.warning(f"Expense #{selected['id']} was already deleted.")
                except Exception as err:
                    st.error(f"Database error while deleting expense: {err}")

        if selected.get("receipt_path") and Path(selected["receipt_path"]).exists():
            with st.expander("View Saved Receipt Image"):
                st.image(selected["receipt_path"], width="stretch")


# ----------------------------------------------------------------------
# Tab 3: Receipt OCR Upload (Phase 4)
# ----------------------------------------------------------------------

def _render_receipt_ocr(db: ExpenseDB) -> None:
    st.subheader("Upload Receipt (Tesseract OCR)")
    st.caption(
        "Upload a receipt image. Review, confirm, or correct the extracted fields before saving."
    )

    ocr_ok, ocr_msg = check_tesseract_available()
    if not ocr_ok:
        st.warning(
            f"{ocr_msg}\n\n"
            "You can still add expenses manually in the **Expenses (CRUD)** tab or "
            "paste receipt text into the confirmation box below."
        )

    uploaded = st.file_uploader(
        "Choose a receipt image",
        type=list(ALLOWED_RECEIPT_EXTENSIONS),
        key="receipt_uploader",
    )

    if uploaded is None:
        return

    image_bytes = uploaded.getvalue()
    col_img, col_form = st.columns([1.0, 1.4])

    with col_img:
        st.image(image_bytes, caption=uploaded.name, width="stretch")

    # Cache OCR extraction per uploaded file name + size so form edits don't re-run OCR
    file_sig = f"{uploaded.name}:{len(image_bytes)}"
    if st.session_state.get("ocr_file_sig") != file_sig:
        st.session_state["ocr_file_sig"] = file_sig
        st.session_state["ocr_error"] = None
        st.session_state["ocr_text"] = ""
        st.session_state["ocr_parsed"] = None

        if ocr_ok:
            with st.spinner("Running Tesseract OCR on receipt..."):
                try:
                    raw_text = extract_text_from_receipt(image_bytes)
                    parsed = parse_receipt_fields(raw_text)
                    st.session_state["ocr_text"] = raw_text
                    st.session_state["ocr_parsed"] = parsed
                except (UnreadableReceiptError, OCRUnavailableError) as exc:
                    st.session_state["ocr_error"] = str(exc)
                except Exception as exc:
                    st.session_state["ocr_error"] = f"Unexpected OCR error: {exc}"
        else:
            st.session_state["ocr_error"] = ocr_msg

    with col_form:
        if st.session_state.get("ocr_error"):
            st.error(st.session_state["ocr_error"])

        parsed = st.session_state.get("ocr_parsed") or {
            "amount": None,
            "expense_date": date.today().isoformat(),
            "category": "Other",
            "note": "",
            "tag": "receipt",
            "warnings": [],
        }

        for warning in parsed.get("warnings", []):
            st.warning(warning)

        with st.expander("Extracted OCR Text (editable)", expanded=True):
            edited_ocr_text = st.text_area(
                "OCR text (saved with the expense for RAG search)",
                value=st.session_state.get("ocr_text", ""),
                height=140,
                key=f"ocr_text_area_{file_sig}",
            )

        category_options = get_category_options(db.get_distinct_categories())
        default_cat = parsed.get("category", "Other")
        cat_idx = category_options.index(default_cat) if default_cat in category_options else 0
        default_amt = f"{parsed['amount']:.2f}" if parsed.get("amount") is not None else ""
        try:
            default_dt = date.fromisoformat(parsed["expense_date"])
        except Exception:
            default_dt = date.today()

        st.markdown("#### Confirm or Correct Details Before Saving")
        with st.form(key=f"ocr_confirm_form_{file_sig}"):
            c1, c2, c3 = st.columns([1.0, 1.3, 1.0])
            with c1:
                amt = st.text_input(
                    f"Amount ({CURRENCY_SYMBOL}) *",
                    value=default_amt,
                    placeholder="e.g. 785.00",
                )
            with c2:
                cat = st.selectbox("Category *", options=category_options, index=cat_idx)
            with c3:
                exp_date = st.date_input("Date *", value=default_dt)

            c4, c5 = st.columns([2.0, 1.0])
            with c4:
                note = st.text_input("Note *", value=parsed.get("note", ""))
            with c5:
                tag = st.text_input("Tag", value=parsed.get("tag", "receipt"))

            confirmed = st.checkbox(
                "I have checked and confirmed these receipt details are accurate",
                value=False,
            )
            save_receipt = st.form_submit_button("Confirm & Save Expense", type="primary")

        if save_receipt:
            if not confirmed:
                st.error("Please tick the confirmation checkbox before saving the receipt.")
            else:
                try:
                    saved_path = save_receipt_image(image_bytes, uploaded.name)
                    created = db.add_expense(
                        amount=amt,
                        category=cat,
                        expense_date=exp_date,
                        note=note,
                        tag=tag,
                        receipt_text=edited_ocr_text,
                        receipt_path=saved_path,
                    )
                    st.success(
                        f"Saved receipt expense #{created['id']}: "
                        f"{format_inr(created['amount'])} ({created['category']}) on {created['expense_date']}."
                    )
                    # Clear cached OCR state so user can upload another receipt cleanly
                    st.session_state.pop("ocr_file_sig", None)
                    st.session_state.pop("ocr_parsed", None)
                    st.session_state.pop("ocr_text", None)
                except ValueError as err:
                    st.error(f"Could not save receipt expense: {err}")
                except Exception as err:
                    st.error(f"Error saving receipt expense: {err}")


# ----------------------------------------------------------------------
# Tab 4: RAG Chat Assistant (Phase 3)
# ----------------------------------------------------------------------

_MODE_BADGES = {
    "sql_aggregate": "Parameterized SQL",
    "rag_search": "ChromaDB RAG Search",
    "mixed": "Mixed (RAG + Code Sum)",
    "no_match": "No Match",
    "error": "Input Error",
}


def _render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"Sources used ({len(sources)} expense{'s' if len(sources) != 1 else ''})"):
        df = pd.DataFrame(sources)[
            ["id", "expense_date", "amount", "category", "tag", "note", "receipt_text"]
        ].copy()
        df["amount"] = df["amount"].apply(format_inr)
        df["receipt_snippet"] = df["receipt_text"].apply(
            lambda t: (" ".join(str(t).split())[:90] + "…") if len(str(t).strip()) > 90 else str(t).strip()
        )
        st.dataframe(
            df[["id", "expense_date", "amount", "category", "tag", "note", "receipt_snippet"]].rename(
                columns={
                    "id": "ID",
                    "expense_date": "Date",
                    "amount": f"Amount ({CURRENCY_SYMBOL})",
                    "category": "Category",
                    "tag": "Tag",
                    "note": "Note",
                    "receipt_snippet": "Receipt Snippet",
                }
            ),
            width="stretch",
            hide_index=True,
        )


def _render_chat(db: ExpenseDB, vs: ExpenseVectorStore, model_name: str | None) -> None:
    st.subheader("Ask Your Expenses (RAG Chat)")
    st.caption(
        "Totals and counts use parameterized SQL. Note/receipt searches use ChromaDB RAG. "
        "Mixed questions find matching expenses first and sum amounts in code."
    )

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    sample_prompts = [
        "What is my total spend in November 2026?",
        "Show category breakdown for December 2026",
        "How much did I spend on coffee?",
        "Find my Apollo Pharmacy receipt",
        "Total spent on Swiggy",
        "How much did I spend on bitcoin?",
    ]
    st.caption("Quick examples:")
    btn_cols = st.columns(3)
    queued_prompt: str | None = None
    for idx, prompt in enumerate(sample_prompts):
        if btn_cols[idx % 3].button(prompt, key=f"sample_q_{idx}", width="stretch"):
            queued_prompt = prompt

    top_ctrl1, top_ctrl2 = st.columns([4, 1])
    with top_ctrl2:
        if st.session_state["chat_history"] and st.button("Clear Chat", width="stretch"):
            st.session_state["chat_history"] = []
            st.rerun()

    # Render history
    for entry in st.session_state["chat_history"]:
        with st.chat_message("user"):
            st.markdown(entry["question"])
        with st.chat_message("assistant"):
            badge = _MODE_BADGES.get(entry["mode"], entry["mode"])
            meta_parts = [f"**Mode:** {badge}"]
            if entry.get("computed_total") is not None and entry["mode"] != "no_match":
                meta_parts.append(f"**Verified Total:** {format_inr(entry['computed_total'])}")
            if entry.get("computed_count") is not None and entry["mode"] != "no_match":
                meta_parts.append(f"**Count:** {entry['computed_count']}")
            st.caption(" • ".join(meta_parts))
            st.markdown(entry["answer"])
            if entry.get("notice"):
                st.info(entry["notice"])
            _render_sources(entry.get("sources", []))

    user_input = st.chat_input("Ask e.g. 'How much did I spend on Swiggy in December 2026?'")
    question = queued_prompt or user_input

    if question is not None:
        llm = get_llm_client(model=model_name)
        engine = ExpenseRAGEngine(db=db, vector_store=vs, llm_client=llm)

        with st.spinner("Searching expenses..."):
            result: ChatAnswer = engine.answer(question)

        # Ensure exact phrase when nothing matches
        answer_text = NO_MATCH_MESSAGE if result.mode == "no_match" else result.answer

        st.session_state["chat_history"].append(
            {
                "question": question,
                "answer": answer_text,
                "mode": result.mode,
                "sources": result.sources,
                "computed_total": result.computed_total,
                "computed_count": result.computed_count,
                "used_llm": result.used_llm,
                "notice": result.notice,
            }
        )
        st.rerun()


def main() -> None:
    st.title(f"{CURRENCY_SYMBOL} RAG Expense Tracker")
    st.caption(
        "Local-first expense tracking with SQLite, ChromaDB RAG, Tesseract OCR & Ollama • Currency: INR (₹)"
    )

    db = get_db()
    vs = get_vector_store()
    selected_model = _render_sidebar(db, vs)

    tab_dashboard, tab_expenses, tab_ocr, tab_chat = st.tabs(
        ["Dashboard", "Expenses (CRUD)", "Receipt OCR", "RAG Chat"]
    )

    with tab_dashboard:
        render_dashboard(db)

    with tab_expenses:
        _render_add_expense(db)
        st.divider()
        _render_expense_list(db)
        st.divider()
        all_expenses = db.list_expenses()
        _render_edit_delete(db, all_expenses)

    with tab_ocr:
        _render_receipt_ocr(db)

    with tab_chat:
        _render_chat(db, vs, selected_model)


if __name__ == "__main__":
    main()
