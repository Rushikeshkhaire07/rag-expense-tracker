"""Phase 2: Interactive Plotly dashboard with monthly totals and ₹ charts."""

from __future__ import annotations

import calendar
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import CURRENCY_SYMBOL
from src.db import ExpenseDB
from src.validators import format_inr


def _month_label(ym: str) -> str:
    """Convert '2026-12' into 'December 2026'."""
    if ym == "All Time":
        return "All Time"
    try:
        year_str, month_str = ym.split("-")
        return f"{calendar.month_name[int(month_str)]} {int(year_str)}"
    except Exception:
        return ym


def _previous_month(ym: str) -> tuple[int, int] | None:
    try:
        year, month = (int(x) for x in ym.split("-"))
        if month == 1:
            return (year - 1, 12)
        return (year, month - 1)
    except Exception:
        return None


def _month_date_bounds(ym: str) -> tuple[str | None, str | None]:
    if ym == "All Time":
        return (None, None)
    year, month = (int(x) for x in ym.split("-"))
    last_day = calendar.monthrange(year, month)[1]
    return (f"{year:04d}-{month:02d}-01", f"{year:04d}-{month:02d}-{last_day:02d}")


def render_dashboard(db: ExpenseDB) -> None:
    """Render the monthly KPIs and category/date charts in Streamlit."""
    st.subheader("Spending Dashboard")

    months = db.get_available_months()
    if not months:
        st.info(
            "No expenses recorded yet. Add expenses in the **Expenses (CRUD)** tab "
            "or load the 50 sample expenses from the sidebar to explore the dashboard."
        )
        return

    filter_col1, filter_col2 = st.columns([1.2, 1.2])
    with filter_col1:
        selected_period = st.selectbox(
            "Period",
            options=["All Time"] + months,
            index=1 if months else 0,
            format_func=_month_label,
            key="dashboard_period",
        )
    with filter_col2:
        categories = db.get_distinct_categories()
        selected_cat = st.selectbox(
            "Category filter",
            options=["All"] + categories,
            key="dashboard_category",
        )

    start_date, end_date = _month_date_bounds(selected_period)
    cat_arg = None if selected_cat == "All" else selected_cat

    summary = db.get_total_and_count(
        category=cat_arg,
        start_date=start_date,
        end_date=end_date,
    )
    by_category = db.get_total_by_category(start_date=start_date, end_date=end_date)
    if cat_arg:
        by_category = [r for r in by_category if r["category"].lower() == cat_arg.lower()]

    daily = db.get_daily_totals(
        start_date=start_date,
        end_date=end_date,
        category=cat_arg,
    )

    # Month-over-month delta for single-month views
    delta_text: str | None = None
    if selected_period != "All Time":
        prev = _previous_month(selected_period)
        if prev:
            prev_summary = db.get_total_by_month(prev[0], prev[1], category=cat_arg)
            if prev_summary["count"] > 0:
                diff = summary["total"] - prev_summary["total"]
                sign = "+" if diff >= 0 else ""
                delta_text = f"{sign}{format_inr(diff)} vs prev month"

    # KPI Row
    k1, k2, k3, k4 = st.columns(4)
    period_label = "Total Spend" if selected_period == "All Time" else "Monthly Total"
    k1.metric(
        period_label,
        format_inr(summary["total"]),
        delta=delta_text,
        delta_color="inverse",
    )
    k2.metric("Transactions", summary["count"])
    avg_val = summary["total"] / summary["count"] if summary["count"] else 0.0
    k3.metric("Average Expense", format_inr(avg_val))
    if by_category:
        top = by_category[0]
        k4.metric(
            "Top Category",
            top["category"],
            delta=format_inr(top["total"]),
            delta_color="off",
        )
    else:
        k4.metric("Top Category", "—")

    if summary["count"] == 0:
        st.info("No expenses match the selected period and category filter.")
        return

    st.divider()

    # Category Charts
    chart_left, chart_right = st.columns(2)
    cat_df = pd.DataFrame(by_category)
    cat_df["formatted"] = cat_df["total"].apply(format_inr)

    with chart_left:
        st.markdown(f"#### Spend by Category ({CURRENCY_SYMBOL})")
        fig_bar = px.bar(
            cat_df.sort_values("total", ascending=True),
            x="total",
            y="category",
            orientation="h",
            text="formatted",
            color="category",
            labels={"total": f"Amount ({CURRENCY_SYMBOL})", "category": "Category"},
            custom_data=["count", "formatted"],
        )
        fig_bar.update_traces(
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Total: %{customdata[1]}<br>Count: %{customdata[0]}<extra></extra>",
        )
        fig_bar.update_layout(
            showlegend=False,
            height=360,
            margin=dict(l=10, r=60, t=20, b=20),
            xaxis_tickprefix=CURRENCY_SYMBOL,
        )
        st.plotly_chart(fig_bar, width="stretch")

    with chart_right:
        st.markdown("#### Category Share")
        fig_pie = px.pie(
            cat_df,
            values="total",
            names="category",
            hole=0.45,
        )
        fig_pie.update_traces(
            textposition="inside",
            textinfo="percent+label",
            customdata=list(zip(cat_df["formatted"], cat_df["count"])),
            hovertemplate="<b>%{label}</b><br>Total: %{customdata[0]}<br>Count: %{customdata[1]}<br>Share: %{percent}<extra></extra>",
        )
        fig_pie.update_layout(
            showlegend=False,
            height=360,
            margin=dict(l=10, r=10, t=20, b=20),
        )
        st.plotly_chart(fig_pie, width="stretch")

    st.divider()

    # Date Chart
    st.markdown(f"#### Spend by Date ({_month_label(selected_period)})")
    daily_df = pd.DataFrame(daily)
    daily_df["formatted"] = daily_df["total"].apply(format_inr)
    daily_df["cumulative"] = daily_df["total"].cumsum()
    daily_df["cum_formatted"] = daily_df["cumulative"].apply(format_inr)

    view_mode = st.radio(
        "Chart type",
        options=["Daily Spend", "Cumulative Spend"],
        horizontal=True,
        key="dashboard_date_mode",
        label_visibility="collapsed",
    )

    if view_mode == "Daily Spend":
        fig_date = px.bar(
            daily_df,
            x="expense_date",
            y="total",
            labels={"expense_date": "Date", "total": f"Total ({CURRENCY_SYMBOL})"},
            custom_data=["formatted", "count"],
        )
        fig_date.update_traces(
            marker_color="#1f77b4",
            hovertemplate="<b>%{x}</b><br>Spend: %{customdata[0]}<br>Expenses: %{customdata[1]}<extra></extra>",
        )
    else:
        fig_date = px.area(
            daily_df,
            x="expense_date",
            y="cumulative",
            markers=True,
            labels={"expense_date": "Date", "cumulative": f"Cumulative ({CURRENCY_SYMBOL})"},
            custom_data=["cum_formatted", "formatted"],
        )
        fig_date.update_traces(
            hovertemplate="<b>%{x}</b><br>Cumulative: %{customdata[0]}<br>That day: %{customdata[1]}<extra></extra>",
        )

    fig_date.update_layout(
        height=320,
        margin=dict(l=10, r=20, t=20, b=20),
        yaxis_tickprefix=CURRENCY_SYMBOL,
    )
    st.plotly_chart(fig_date, width="stretch")

    # Monthly trend when multiple months exist
    if len(months) > 1:
        st.divider()
        st.markdown("#### Monthly Comparison")
        monthly_rows: list[dict[str, Any]] = []
        for ym in sorted(months):
            y, m = (int(x) for x in ym.split("-"))
            res = db.get_total_by_month(y, m, category=cat_arg)
            monthly_rows.append(
                {
                    "month": _month_label(ym),
                    "total": res["total"],
                    "count": res["count"],
                    "formatted": format_inr(res["total"]),
                }
            )
        monthly_df = pd.DataFrame(monthly_rows)
        fig_month = px.bar(
            monthly_df,
            x="month",
            y="total",
            text="formatted",
            labels={"month": "Month", "total": f"Total ({CURRENCY_SYMBOL})"},
            custom_data=["count", "formatted"],
        )
        fig_month.update_traces(
            textposition="outside",
            marker_color="#2ca02c",
            hovertemplate="<b>%{x}</b><br>Total: %{customdata[1]}<br>Transactions: %{customdata[0]}<extra></extra>",
        )
        fig_month.update_layout(
            height=300,
            margin=dict(l=10, r=20, t=30, b=20),
            yaxis_tickprefix=CURRENCY_SYMBOL,
        )
        st.plotly_chart(fig_month, width="stretch")

    # Top 5 Largest Expenses
    st.divider()
    st.markdown("#### Top 5 Largest Expenses")
    period_expenses = db.list_expenses(
        category=cat_arg,
        start_date=start_date,
        end_date=end_date,
    )
    top5 = sorted(period_expenses, key=lambda e: e["amount"], reverse=True)[:5]
    top_df = pd.DataFrame(top5)[["id", "expense_date", "amount", "category", "tag", "note"]].copy()
    top_df["amount"] = top_df["amount"].apply(format_inr)
    st.dataframe(
        top_df.rename(
            columns={
                "id": "ID",
                "expense_date": "Date",
                "amount": f"Amount ({CURRENCY_SYMBOL})",
                "category": "Category",
                "tag": "Tag",
                "note": "Note",
            }
        ),
        width="stretch",
        hide_index=True,
    )
