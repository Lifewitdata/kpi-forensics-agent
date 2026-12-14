"""KPI Forensics Agent core logic.

Did the business really change, or did the data lie?

The verdict, SQL, numbers and confidence are deterministic and work
fully offline. The data is synthetic (seed 42) and labelled synthetic
everywhere it is shown. An optional Groq explanation layer
(openai/gpt-oss-20b by default) may rewrite the already-computed
explanation for stakeholders when GROQ_API_KEY is set in the
environment; it never decides the verdict, and any failure falls back
to the deterministic explanation.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

SEED = 42
CATEGORIES = ["Electronics", "Fashion", "Grocery", "Home", "Beauty"]
CITIES = ["Delhi", "Mumbai", "Bengaluru", "Hyderabad", "Chennai", "Pune"]
CHANNELS = ["App", "Web", "Marketplace"]

VERDICTS = [
    "real_business_change",
    "definition_changed",
    "logging_tracking_bug",
    "pipeline_freshness_issue",
    "not_enough_evidence",
]

VERDICT_LABELS = {
    "real_business_change": "Real business change",
    "definition_changed": "Metric definition changed",
    "logging_tracking_bug": "Logging / tracking bug",
    "pipeline_freshness_issue": "Pipeline / freshness issue",
    "not_enough_evidence": "Not enough evidence",
}

# ---------------------------------------------------------------- data


def generate_orders(days: int = 180, seed: int = SEED) -> pd.DataFrame:
    """Deterministic synthetic e-commerce orders. NOT real company data."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2025-01-01")
    rows = []
    order_id = 100000
    cat_price = {"Electronics": 5200, "Fashion": 1600, "Grocery": 750,
                 "Home": 2400, "Beauty": 950}
    cat_p = [0.24, 0.26, 0.22, 0.15, 0.13]
    city_p = [0.24, 0.22, 0.20, 0.13, 0.11, 0.10]
    chan_p = [0.48, 0.34, 0.18]
    for d in range(days):
        date = start + pd.Timedelta(days=d)
        dow = date.weekday()
        weekend = 1.22 if dow >= 5 else 1.0
        trend = 1.0 + 0.0009 * d
        weekly_wave = 1.0 + 0.06 * np.sin(2 * np.pi * d / 7)
        n = int(rng.normal(430 * weekend * trend * weekly_wave, 26))
        cats = rng.choice(CATEGORIES, size=n, p=cat_p)
        cities = rng.choice(CITIES, size=n, p=city_p)
        chans = rng.choice(CHANNELS, size=n, p=chan_p)
        status = rng.choice(["completed", "cancelled", "returned"],
                            size=n, p=[0.88, 0.07, 0.05])
        base = np.array([cat_price[c] for c in cats], dtype=float)
        gross = np.round(rng.lognormal(mean=np.log(base), sigma=0.42), 2)
        discount = np.round(rng.beta(2.0, 9.0, size=n), 4)  # mean ~18%
        customers = rng.integers(50000, 90000, size=n)
        hours = rng.integers(0, 24, size=n)
        for i in range(n):
            order_id += 1
            net = gross[i] * (1 - discount[i]) if status[i] == "completed" else 0.0
            rows.append({
                "order_id": order_id,
                "customer_id": int(customers[i]),
                "order_date": date,
                "order_hour": int(hours[i]),
                "category": cats[i],
                "city": cities[i],
                "channel": chans[i],
                "status": status[i],
                "gross_amount": float(gross[i]),
                "discount_pct": float(discount[i]),
                "net_revenue": round(float(net), 2),
                # what the warehouse/dashboard reports as revenue
                "reported_revenue": round(float(net), 2),
            })
    df = pd.DataFrame(rows)
    # a small, realistic baseline of missing customer ids (~1%)
    mask = rng.random(len(df)) < 0.01
    df.loc[mask, "customer_id"] = np.nan
    return df


METRIC_DEFINITIONS = {
    "revenue_v1": {
        "name": "Revenue",
        "version": "v1",
        "formula": "SUM(net_revenue) where status = 'completed'",
        "grain": "order",
        "exclusions": "cancelled and returned orders excluded; discount deducted",
        "owner": "Analytics",
    },
    "revenue_v2_gross": {
        "name": "Revenue",
        "version": "v2",
        "formula": "SUM(gross_amount) where status = 'completed'",
        "grain": "order",
        "exclusions": "discount NOT deducted (changed)",
        "owner": "Analytics",
    },
    "revenue_v2_all_status": {
        "name": "Revenue",
        "version": "v2",
        "formula": "SUM(gross_amount * (1-discount_pct)) for all statuses",
        "grain": "order",
        "exclusions": "cancelled/returned now included (changed)",
        "owner": "Analytics",
    },
    "revenue_v2_shipping": {
        "name": "Revenue",
        "version": "v2",
        "formula": "SUM(net_revenue * 1.08) where status = 'completed'",
        "grain": "order",
        "exclusions": "shipping fee now included (changed)",
        "owner": "Analytics",
    },
    "revenue_v2_no_marketplace": {
        "name": "Revenue",
        "version": "v2",
        "formula": "SUM(net_revenue) where status='completed' and channel != 'Marketplace'",
        "grain": "order",
        "exclusions": "Marketplace channel now excluded (changed)",
        "owner": "Analytics",
    },
}

# ------------------------------------------------------- fault injection


@dataclass
class Case:
    case_id: str
    title: str
    ground_truth: str
    fault: str
    baseline: pd.DataFrame
    current: pd.DataFrame
    definition_before: str = "revenue_v1"
    definition_after: str = "revenue_v1"
    definition_known: bool = True
    note: str = ""


def _split(df: pd.DataFrame):
    """Baseline = days -14..-8, current = last 7 days."""
    max_date = df["order_date"].max()
    current = df[df["order_date"] > max_date - pd.Timedelta(days=7)].copy()
    baseline = df[(df["order_date"] <= max_date - pd.Timedelta(days=7)) &
                  (df["order_date"] > max_date - pd.Timedelta(days=14))].copy()
    return baseline.reset_index(drop=True), current.reset_index(drop=True)


def build_cases(df: pd.DataFrame, seed: int = SEED) -> list[Case]:
    """30 labelled cases. Faults are injected into the current week only."""
    rng = np.random.default_rng(seed + 7)
    base0, cur0 = _split(df)
    cases: list[Case] = []

    def add(cid, title, truth, fault, mutate, before="revenue_v1",
            after="revenue_v1", known=True, note=""):
        cur = mutate(cur0.copy())
        cases.append(Case(cid, title, truth, fault, base0.copy(),
                          cur.reset_index(drop=True), before, after, known, note))

    def drop_frac(frac, where=None):
        def f(cur):
            idx = cur.index if where is None else cur.index[where(cur)]
            drop = rng.choice(idx, size=int(len(idx) * frac), replace=False)
            return cur.drop(index=drop)
        return f

    # --- real business change (6) ---
    add("C01", "Demand drop: 30% fewer orders", "real_business_change",
        "real_demand_drop", drop_frac(0.30))
    add("C02", "AOV drop: basket value down 25%", "real_business_change",
        "real_aov_drop",
        lambda c: c.assign(gross_amount=c.gross_amount * 0.75,
                           net_revenue=c.net_revenue * 0.75,
                           reported_revenue=c.reported_revenue * 0.75))
    add("C03", "Electronics demand collapse", "real_business_change",
        "real_category_drop", drop_frac(0.60, lambda c: c.category == "Electronics"))
    add("C04", "App channel demand drop", "real_business_change",
        "real_channel_drop", drop_frac(0.50, lambda c: c.channel == "App"))
    add("C05", "Deeper discounting week", "real_business_change",
        "real_discount_increase",
        lambda c: c.assign(
            discount_pct=np.minimum(c.discount_pct + 0.18, 0.85),
            net_revenue=np.where(c.status == "completed",
                                 c.gross_amount * (1 - np.minimum(c.discount_pct + 0.18, 0.85)), 0),
            reported_revenue=np.where(c.status == "completed",
                                      c.gross_amount * (1 - np.minimum(c.discount_pct + 0.18, 0.85)), 0)))
    add("C06", "Returns spike after quality issue", "real_business_change",
        "real_returns_spike",
        lambda c: _flip_status(c, rng, 0.14))

    # --- definition changed (6) ---
    add("C07", "Revenue switched gross instead of net", "definition_changed",
        "gross_vs_net",
        lambda c: c.assign(reported_revenue=np.where(
            c.status == "completed", c.gross_amount, 0)),
        after="revenue_v2_gross")
    add("C08", "Cancelled orders included in revenue", "definition_changed",
        "cancelled_included",
        lambda c: c.assign(reported_revenue=c.gross_amount * (1 - c.discount_pct)),
        after="revenue_v2_all_status")
    add("C09", "Returned orders included in revenue", "definition_changed",
        "returned_included",
        lambda c: c.assign(reported_revenue=np.where(
            c.status != "cancelled", c.gross_amount * (1 - c.discount_pct), 0)),
        after="revenue_v2_all_status")
    add("C10", "Shipping fee added to revenue", "definition_changed",
        "shipping_included",
        lambda c: c.assign(reported_revenue=c.reported_revenue * 1.08),
        after="revenue_v2_shipping")
    add("C11", "Marketplace excluded from revenue", "definition_changed",
        "channel_filter_added",
        lambda c: c.assign(reported_revenue=np.where(
            c.channel == "Marketplace", 0, c.reported_revenue)),
        after="revenue_v2_no_marketplace")
    add("C12", "Discount no longer deducted, metadata missing",
        "definition_changed", "gross_vs_net_unknown_meta",
        lambda c: c.assign(reported_revenue=np.where(
            c.status == "completed", c.gross_amount, 0)),
        after="revenue_v2_gross", known=False,
        note="Definition change not recorded; agent must catch it by reconciliation.")

    # --- logging / tracking bug (7) ---
    add("C13", "Duplicate order events double-fired", "logging_tracking_bug",
        "duplicate_events",
        lambda c: pd.concat([c, c.sample(frac=0.25, random_state=1)],
                            ignore_index=True))
    add("C14", "Customer ID null spike", "logging_tracking_bug",
        "null_customer_spike",
        lambda c: c.assign(customer_id=np.where(
            rng.random(len(c)) < 0.42, np.nan, c.customer_id)))
    add("C15", "Category renamed in tracking", "logging_tracking_bug",
        "category_rename",
        lambda c: c.assign(category=c.category.replace(
            {"Electronics": "Consumer Electronics"})))
    add("C16", "Channel renamed in tracking", "logging_tracking_bug",
        "channel_rename",
        lambda c: c.assign(channel=c.channel.replace({"App": "Mobile App"})))
    add("C17", "Status code changed, revenue filter misses orders",
        "logging_tracking_bug", "status_code_change",
        lambda c: c.assign(
            status=c.status.replace({"completed": "COMPLETE"}),
            reported_revenue=np.where(c.status == "completed", 0,
                                      c.reported_revenue)))
    add("C18", "Timezone shift pushes evening orders to next day",
        "logging_tracking_bug", "timezone_shift",
        lambda c: c.assign(order_date=np.where(
            c.order_hour >= 18, c.order_date + pd.Timedelta(days=1),
            c.order_date)))
    add("C19", "Double-fire with fresh order ids", "logging_tracking_bug",
        "duplicate_new_ids", lambda c: _dup_new_ids(c, rng, 0.22))

    # --- pipeline / freshness (6) ---
    add("C20", "One full day missing from load", "pipeline_freshness_issue",
        "missing_day",
        lambda c: c[c.order_date != c.order_date.max() - pd.Timedelta(days=2)])
    add("C21", "Partial load: last two days at 40%", "pipeline_freshness_issue",
        "partial_load",
        lambda c: pd.concat([
            c[c.order_date <= c.order_date.max() - pd.Timedelta(days=2)],
            c[c.order_date > c.order_date.max() - pd.Timedelta(days=2)]
            .sample(frac=0.40, random_state=2)], ignore_index=True))
    add("C22", "Late load: latest day absent", "pipeline_freshness_issue",
        "late_load", lambda c: c[c.order_date != c.order_date.max()])
    add("C23", "Grocery partition missing", "pipeline_freshness_issue",
        "missing_category_partition", lambda c: c[c.category != "Grocery"])
    add("C24", "Bengaluru partition missing", "pipeline_freshness_issue",
        "missing_city_partition", lambda c: c[c.city != "Bengaluru"])
    add("C25", "Stale repeat: yesterday copied over today",
        "pipeline_freshness_issue", "stale_repeat", _stale_repeat)

    # --- not enough evidence (5) ---
    add("C26", "Tiny move inside normal noise", "not_enough_evidence",
        "noise_move", drop_frac(0.02))
    add("C27", "Only two days of current data", "not_enough_evidence",
        "short_current_window",
        lambda c: c[c.order_date > c.order_date.max() - pd.Timedelta(days=2)])
    add("C28", "Definition change plus real drop, metadata unknown",
        "not_enough_evidence", "conflicting_signals",
        lambda c: _conflicting(c, rng), after="revenue_v2_gross", known=False,
        note="Two causes at once with no definition record: honest answer is refuse.")
    add("C29", "Baseline week mostly missing", "not_enough_evidence",
        "short_baseline", lambda c: c, note="Baseline truncated in build_cases.")
    add("C30", "No KPI move at all", "not_enough_evidence",
        "no_move", lambda c: c)

    # C29: truncate its baseline to 2 days
    c29 = cases[28]
    c29.baseline = c29.baseline[
        c29.baseline.order_date > c29.baseline.order_date.max() - pd.Timedelta(days=2)
    ].reset_index(drop=True)
    return cases


def _flip_status(cur, rng, frac):
    cur = cur.copy()
    idx = cur.index[cur.status == "completed"]
    flip = rng.choice(idx, size=int(len(idx) * frac), replace=False)
    cur.loc[flip, "status"] = "returned"
    cur.loc[flip, ["net_revenue", "reported_revenue"]] = 0.0
    return cur


def _dup_new_ids(cur, rng, frac):
    dup = cur.sample(frac=frac, random_state=3).copy()
    dup["order_id"] = dup["order_id"] + 900000
    return pd.concat([cur, dup], ignore_index=True)


def _stale_repeat(cur):
    last = cur.order_date.max()
    prev = cur[cur.order_date == last - pd.Timedelta(days=1)].copy()
    prev["order_date"] = last
    return pd.concat([cur[cur.order_date != last], prev], ignore_index=True)


def _conflicting(cur, rng):
    cur = cur.drop(index=rng.choice(cur.index, size=int(len(cur) * 0.25),
                                    replace=False)).copy()
    cur["reported_revenue"] = np.where(cur.status == "completed",
                                       cur.gross_amount, 0)
    return cur

# ------------------------------------------------------------ SQL safety

_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|truncate|create|replace|merge|"
    r"grant|revoke|copy|attach|pragma|vacuum)\b", re.IGNORECASE)


def validate_sql(sql: str) -> tuple[bool, str]:
    """Read-only guard: single SELECT/WITH statement, no write keywords."""
    if not sql or not sql.strip():
        return False, "empty query"
    body = sql.strip().rstrip(";").strip()
    if ";" in body:
        return False, "multiple statements not allowed"
    if not re.match(r"(?is)^(select|with)\b", body):
        return False, "only SELECT / WITH queries are allowed"
    hit = _FORBIDDEN.search(body)
    if hit:
        return False, f"forbidden keyword: {hit.group(0)}"
    return True, "ok"


SQL_TEMPLATES = {
    "revenue_trend": """
        SELECT order_date,
               COUNT(*) AS orders,
               SUM(reported_revenue) AS revenue
        FROM orders
        GROUP BY order_date
        ORDER BY order_date
    """,
    "decomposition": """
        SELECT category,
               COUNT(*) AS orders,
               SUM(reported_revenue) AS revenue,
               SUM(reported_revenue) / NULLIF(COUNT(*), 0) AS revenue_per_order
        FROM orders
        GROUP BY category
        ORDER BY revenue DESC
    """,
    "quality_profile": """
        SELECT COUNT(*) AS rows_total,
               COUNT(DISTINCT order_id) AS distinct_orders,
               SUM(CASE WHEN customer_id IS NULL THEN 1 ELSE 0 END) AS null_customers
        FROM orders
    """,
}


def run_sql(df: pd.DataFrame, sql: str) -> pd.DataFrame:
    """Validate then execute on DuckDB (falls back to SQLite)."""
    ok, reason = validate_sql(sql)
    if not ok:
        raise ValueError(f"SQL rejected: {reason}")
    try:
        import duckdb
        con = duckdb.connect(":memory:")
        con.register("orders", df)
        return con.execute(sql).fetchdf()
    except ImportError:
        import sqlite3
        con = sqlite3.connect(":memory:")
        df.to_sql("orders", con, index=False)
        return pd.read_sql_query(sql, con)

# ---------------------------------------------------------------- checks


@dataclass
class Check:
    name: str
    status: str  # pass | warn | fail
    detail: str
    value: float = 0.0


@dataclass
class Investigation:
    case_id: str
    verdict: str
    confidence: float
    kpi_change_pct: float
    checks: list = field(default_factory=list)
    evidence: list = field(default_factory=list)
    decomposition: dict = field(default_factory=dict)
    sql_used: list = field(default_factory=list)
    sql_ok: bool = True
    explanation: str = ""
    latency_ms: float = 0.0


def _daily(df):
    return df.groupby("order_date").agg(
        orders=("order_id", "count"),
        revenue=("reported_revenue", "sum")).reset_index()


def _share(df, col):
    s = df[col].value_counts(normalize=True)
    return s.to_dict()


def run_checks(case: Case) -> list[Check]:
    b, c = case.baseline, case.current
    checks = []

    b_days, c_days = b.order_date.nunique(), c.order_date.nunique()
    checks.append(Check("baseline_days", "pass" if b_days >= 5 else "fail",
                        f"baseline has {b_days} days", b_days))
    checks.append(Check("current_days", "pass" if c_days >= 5 else "fail",
                        f"current has {c_days} days", c_days))

    # missing calendar days inside current window
    if c_days:
        full = pd.date_range(c.order_date.min(), c.order_date.max(), freq="D")
        missing = len(full) - c_days
    else:
        missing = 0
    checks.append(Check("missing_days", "fail" if missing >= 1 else "pass",
                        f"{missing} calendar day(s) missing in current week",
                        missing))

    # last-day completeness vs baseline daily average
    b_daily_orders = len(b) / max(b_days, 1)
    last_day = c[c.order_date == c.order_date.max()] if len(c) else c
    last_ratio = len(last_day) / b_daily_orders if b_daily_orders else 0
    checks.append(Check("last_day_completeness",
                        "fail" if last_ratio < 0.55 else "pass",
                        f"last day rows are {last_ratio:.0%} of baseline daily average",
                        last_ratio))

    # expected 7-day current window (late load shrinks the window)
    checks.append(Check("expected_window_days",
                        "fail" if 5 <= c_days < 7 else "pass",
                        f"current window has {c_days} of expected 7 days",
                        c_days))
    checks.append(Check("extra_window_days",
                        "fail" if c_days > 7 else "pass",
                        f"current window spans {c_days} days, more than 7 "
                        f"(possible timezone/date shift)", c_days))
    # stale repeat: last day order ids copied from previous day
    if c_days >= 2:
        last_ids = set(c[c.order_date == c.order_date.max()].order_id)
        prev_ids = set(c[c.order_date == c.order_date.max() - pd.Timedelta(days=1)].order_id)
        overlap = len(last_ids & prev_ids) / max(len(last_ids), 1)
    else:
        overlap = 0.0
    checks.append(Check("stale_day_overlap",
                        "fail" if overlap > 0.5 else "pass",
                        f"{overlap:.0%} of last-day order ids repeat the previous day",
                        float(overlap)))

    # duplicates
    dup_rate = 1 - c.order_id.nunique() / max(len(c), 1)
    checks.append(Check("duplicate_order_ids",
                        "fail" if dup_rate > 0.03 else "pass",
                        f"duplicate order_id rate {dup_rate:.1%}", dup_rate))
    # near-duplicate rows ignoring order_id (double-fire with fresh ids)
    key_cols = ["customer_id", "order_date", "category", "city", "channel",
                "gross_amount"]
    ndup = c.duplicated(subset=key_cols).mean() if len(c) else 0
    b_ndup = b.duplicated(subset=key_cols).mean() if len(b) else 0
    checks.append(Check("near_duplicate_rows",
                        "fail" if ndup - b_ndup > 0.05 else "pass",
                        f"near-duplicate row rate {ndup:.1%} vs baseline {b_ndup:.1%}",
                        float(ndup - b_ndup)))

    # null customer spike
    null_c = c.customer_id.isna().mean() if len(c) else 0
    null_b = b.customer_id.isna().mean() if len(b) else 0
    checks.append(Check("null_customer_rate",
                        "fail" if null_c > 0.12 else "pass",
                        f"null customer_id {null_c:.1%} vs baseline {null_b:.1%}",
                        float(null_c)))

    # value-set changes (renames / missing partitions)
    for col in ["category", "channel", "city", "status"]:
        bs, cs = _share(b, col), _share(c, col)
        new_vals = {k: v for k, v in cs.items() if k not in bs and v > 0.04}
        gone_vals = {k: v for k, v in bs.items() if k not in cs and v > 0.04}
        if new_vals:
            checks.append(Check(f"new_{col}_values", "fail",
                                f"new {col} value(s): " +
                                ", ".join(f"{k} ({v:.0%})" for k, v in new_vals.items()),
                                max(new_vals.values())))
        if gone_vals:
            checks.append(Check(f"missing_{col}_values", "fail",
                                f"{col} value(s) disappeared: " +
                                ", ".join(f"{k} (was {v:.0%})" for k, v in gone_vals.items()),
                                max(gone_vals.values())))

    # definition reconciliation: reported vs recomputed net completed
    recomputed = c.loc[c.status == "completed", "net_revenue"].sum()
    reported = c.reported_revenue.sum()
    mismatch = (reported - recomputed) / recomputed if recomputed else 0.0
    checks.append(Check("definition_reconciliation",
                        "fail" if abs(mismatch) > 0.03 else "pass",
                        f"reported revenue is {mismatch:+.1%} vs recomputed "
                        f"net completed revenue", float(mismatch)))

    # definition metadata
    if case.definition_known and case.definition_before != case.definition_after:
        checks.append(Check("definition_version", "fail",
                            f"definition changed {case.definition_before} -> "
                            f"{case.definition_after}", 1.0))
    elif not case.definition_known:
        checks.append(Check("definition_version", "warn",
                            "definition version not recorded for current week", 0.0))
    else:
        checks.append(Check("definition_version", "pass",
                            f"definition unchanged ({case.definition_after})", 0.0))
    return checks


def decompose(case: Case) -> dict:
    b, c = case.baseline, case.current
    out = {}
    for label, df in [("baseline", b), ("current", c)]:
        days = max(df.order_date.nunique(), 1)
        out[label] = {
            "days": int(df.order_date.nunique()),
            "orders_per_day": len(df) / days,
            "revenue_per_day": df.reported_revenue.sum() / days,
            "revenue_per_order": df.reported_revenue.sum() / max(len(df), 1),
            "completed_share": float((df.status == "completed").mean()) if len(df) else 0,
            "returned_share": float((df.status == "returned").mean()) if len(df) else 0,
            "avg_discount": float(df.discount_pct.mean()) if len(df) else 0,
        }
    for key in ["orders_per_day", "revenue_per_day", "revenue_per_order"]:
        base = out["baseline"][key]
        out[key + "_change_pct"] = (out["current"][key] - base) / base * 100 if base else 0.0
    # biggest category mover (revenue per day)
    movers = {}
    for cat in CATEGORIES:
        bb = b[b.category == cat].reported_revenue.sum() / max(b.order_date.nunique(), 1)
        cc = c[c.category == cat].reported_revenue.sum() / max(c.order_date.nunique(), 1)
        movers[cat] = (cc - bb) / bb * 100 if bb else 0.0
    out["category_revenue_change_pct"] = movers
    return out

# ----------------------------------------------------------------- agent
# Explicit graph nodes in pure Python (no LangGraph claim): each node is a
# function, edges are the sequence below, with a refusal exit.


def investigate(case: Case, question: str = "Why did revenue move last week?") -> Investigation:
    t0 = time.perf_counter()
    inv = Investigation(case_id=case.case_id, verdict="not_enough_evidence",
                        confidence=0.0, kpi_change_pct=0.0)

    # Node 1: understand question -> metric = revenue, current 7d vs prior 7d
    # Node 2: select metric definition
    # Node 3: generate SQL from templates, Node 4: validate read-only,
    # Node 5: run SQL
    combined = pd.concat([case.baseline.assign(period="baseline"),
                          case.current.assign(period="current")],
                         ignore_index=True)
    try:
        trend = run_sql(combined, SQL_TEMPLATES["revenue_trend"])
        inv.sql_used.append(SQL_TEMPLATES["revenue_trend"].strip())
        _ = run_sql(case.current, SQL_TEMPLATES["decomposition"])
        inv.sql_used.append(SQL_TEMPLATES["decomposition"].strip())
        inv.sql_ok = len(trend) > 0
    except Exception as exc:  # SQL failure is evidence, not a crash
        inv.sql_ok = False
        inv.evidence.append(f"SQL execution failed: {exc}")

    # Node 6: data quality + definition checks
    inv.checks = run_checks(case)
    failed = {ch.name: ch for ch in inv.checks if ch.status == "fail"}

    # Node 7: business decomposition
    inv.decomposition = decompose(case)
    inv.kpi_change_pct = inv.decomposition["revenue_per_day_change_pct"]
    orders_chg = inv.decomposition["orders_per_day_change_pct"]
    aov_chg = inv.decomposition["revenue_per_order_change_pct"]

    # Node 8: verdict with evidence + confidence
    verdict, confidence, evidence = _decide(case, failed, inv.kpi_change_pct,
                                           orders_chg, aov_chg, inv.decomposition)
    inv.verdict, inv.confidence, inv.evidence = verdict, confidence, evidence
    inv.explanation = explain(inv, case)
    inv.latency_ms = (time.perf_counter() - t0) * 1000
    return inv


def _decide(case, failed, kpi_chg, orders_chg, aov_chg, decomp):
    ev = [f"Revenue per day moved {kpi_chg:+.1f}% vs baseline week "
          f"(orders/day {orders_chg:+.1f}%, revenue/order {aov_chg:+.1f}%)."]

    # refusal exits first: weak windows or no real move
    if "baseline_days" in failed or "current_days" in failed:
        ev.append("Comparison window is too short to trust a verdict.")
        return "not_enough_evidence", 0.85, ev
    severe = [n for n in failed if n not in ("baseline_days", "current_days")]
    if abs(kpi_chg) < 4 and not severe:
        ev.append("Move is inside normal weekly noise and no data check failed.")
        return "not_enough_evidence", 0.80, ev

    logging_hits = [n for n in failed if n.startswith(
        ("duplicate", "near_duplicate", "null_customer", "new_"))
        or n == "extra_window_days"]
    # status rename shows up as new_status_values + missing_status_values
    pipeline_hits = [n for n in failed if n in
                     ("missing_days", "last_day_completeness",
                      "expected_window_days", "stale_day_overlap")]
    missing_partition = [n for n in failed if n.startswith("missing_")
                         and n != "missing_days" and n != "missing_status_values"]
    definition_hits = [n for n in failed if n.startswith("definition_")]

    # conflicting strong signals with unknown definition metadata -> refuse
    if (not case.definition_known and definition_hits
            and abs(orders_chg) > 12):
        ev.append("Reported revenue does not reconcile AND order volume also "
                  "moved sharply, with no definition record. Two causes "
                  "cannot be separated honestly.")
        return "not_enough_evidence", 0.75, ev

    if "stale_day_overlap" in failed:
        ev.append(failed["stale_day_overlap"].detail)
        return "pipeline_freshness_issue", 0.90, ev

    if logging_hits:
        for n in logging_hits:
            ev.append(failed[n].detail)
        return "logging_tracking_bug", 0.92, ev

    if pipeline_hits or missing_partition:
        for n in pipeline_hits + missing_partition:
            ev.append(failed[n].detail)
        return "pipeline_freshness_issue", 0.90, ev

    if definition_hits:
        for n in definition_hits:
            ev.append(failed[n].detail)
        ev.append("Order volume and basket behaviour do not explain the move; "
                  "the formula behind the number changed.")
        return "definition_changed", 0.90, ev

    if abs(kpi_chg) >= 6:
        worst = min(decomp["category_revenue_change_pct"].items(),
                    key=lambda kv: kv[1])
        ev.append(f"All data-quality, freshness and definition checks passed. "
                  f"Biggest category mover: {worst[0]} {worst[1]:+.1f}% revenue/day.")
        if decomp["current"]["returned_share"] - decomp["baseline"]["returned_share"] > 0.04:
            ev.append("Returned share rose sharply, consistent with a real "
                      "returns problem, not a reporting change.")
        if decomp["current"]["avg_discount"] - decomp["baseline"]["avg_discount"] > 0.05:
            ev.append("Average discount rose sharply, consistent with real "
                      "deeper discounting.")
        return "real_business_change", 0.88, ev

    ev.append("Move is small and no check explains it cleanly.")
    return "not_enough_evidence", 0.70, ev


def explain(inv: Investigation, case: Case) -> str:
    """Deterministic explanation. The verdict never depends on an LLM."""
    label = VERDICT_LABELS[inv.verdict]
    lines = [f"Verdict: {label} (confidence {inv.confidence:.0%})."]
    lines.extend(inv.evidence)
    if inv.verdict == "real_business_change":
        lines.append("Action: treat it as business signal; brief stakeholders "
                     "with the decomposition, not a data fix.")
    elif inv.verdict == "not_enough_evidence":
        lines.append("Action: do not brief this number yet; collect a full "
                     "window or the missing definition record first.")
    else:
        lines.append("Action: fix the data/definition issue and restate the "
                     "KPI before any business decision.")
    return " ".join(lines)


# ------------------------------------------- optional Groq explanation layer
# Groq only rewrites the explanation from evidence that is already
# computed. Verdict, SQL, numbers and confidence never depend on it.
# The key is read only from the GROQ_API_KEY environment variable and is
# never printed, logged or stored.

GROQ_DEFAULT_MODEL = "openai/gpt-oss-20b"
GROQ_FALLBACK_MODEL = "openai/gpt-oss-120b"


def groq_model() -> str:
    """Model name: GROQ_MODEL env override, else the approved default."""
    return os.environ.get("GROQ_MODEL", "").strip() or GROQ_DEFAULT_MODEL


def groq_status() -> dict:
    """Safe status for UI display. Never includes the key itself."""
    return {"key_detected": bool(os.environ.get("GROQ_API_KEY", "").strip()),
            "model": groq_model()}


@dataclass
class ExplanationResult:
    text: str
    source: str  # "groq" | "deterministic_fallback"
    model: str | None = None
    status: str = ""


def _fallback(inv: Investigation, case: Case, reason: str) -> ExplanationResult:
    return ExplanationResult(
        text=explain(inv, case), source="deterministic_fallback",
        model=None,
        status=f"Deterministic fallback used: {reason}. "
               "Groq did not write this explanation.")


def build_groq_messages(inv: Investigation, case: Case) -> list[dict]:
    """Prompt built only from already-computed structured evidence."""
    payload = {
        "case_title": case.title,
        "verdict": VERDICT_LABELS[inv.verdict],
        "confidence_pct": round(inv.confidence * 100),
        "revenue_per_day_change_pct": round(inv.kpi_change_pct, 1),
        "orders_per_day_change_pct": round(
            inv.decomposition.get("orders_per_day_change_pct", 0.0), 1),
        "revenue_per_order_change_pct": round(
            inv.decomposition.get("revenue_per_order_change_pct", 0.0), 1),
        "category_revenue_change_pct": {
            k: round(v, 1) for k, v in
            inv.decomposition.get("category_revenue_change_pct", {}).items()},
        "evidence": inv.evidence,
        "failed_checks": [{"check": c.name, "detail": c.detail}
                          for c in inv.checks if c.status == "fail"],
        "passed_check_count": sum(1 for c in inv.checks
                                  if c.status == "pass"),
    }
    system = (
        "You rewrite a KPI investigation result as a short stakeholder "
        "explanation. Rules: use ONLY the numbers and evidence supplied; "
        "do not invent causes, numbers or context; keep the verdict "
        "exactly unchanged and state it in the first sentence; mention "
        "the confidence; end with the recommended action implied by the "
        "evidence; 90-140 words; plain human language, no buzzwords.")
    user = ("Rewrite this investigation for a business stakeholder:\n"
            + json.dumps(payload, indent=2))
    return [{"role": "system", "content": system},
            {"role": "user", "content": user}]


def _is_model_not_found(exc: Exception) -> bool:
    if getattr(exc, "status_code", None) == 404:
        return True
    text = str(exc).lower()
    return "model_not_found" in text or "model not found" in text


def _response_text(response) -> str:
    try:
        content = response.choices[0].message.content
    except (AttributeError, IndexError, TypeError):
        try:
            content = response["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            return ""
    return (content or "").strip()


def _call_groq(client, model: str, messages: list[dict]) -> str:
    response = client.chat.completions.create(
        model=model, messages=messages, temperature=0.2, max_tokens=400)
    return _response_text(response)


def explain_with_groq(inv: Investigation, case: Case, client=None,
                      model: str | None = None) -> ExplanationResult:
    """Groq-written explanation, or an honest deterministic fallback.

    Falls back (and says so) when: no GROQ_API_KEY, the groq package is
    missing, the API errors, the response is empty, or the response does
    not contain the verdict label. On a 404/model_not_found for the
    configured model, retries once with openai/gpt-oss-120b.
    A client may be injected for tests; then no key is required.
    """
    model = model or groq_model()
    if client is None:
        api_key = os.environ.get("GROQ_API_KEY", "").strip()
        if not api_key:
            return _fallback(inv, case, "GROQ_API_KEY is not set")
        try:
            from groq import Groq
        except ImportError:
            return _fallback(inv, case, "groq package is not installed "
                             "(pip install groq)")
        client = Groq(api_key=api_key)

    messages = build_groq_messages(inv, case)
    used_model = model
    try:
        text = _call_groq(client, model, messages)
    except Exception as exc:  # API/network error: never break the verdict
        if _is_model_not_found(exc) and model != GROQ_FALLBACK_MODEL:
            try:
                text = _call_groq(client, GROQ_FALLBACK_MODEL, messages)
                used_model = GROQ_FALLBACK_MODEL
            except Exception as exc2:
                return _fallback(inv, case,
                                 f"Groq API error ({type(exc2).__name__})")
        else:
            return _fallback(inv, case,
                             f"Groq API error ({type(exc).__name__})")

    if not text:
        return _fallback(inv, case, "Groq returned an empty response")
    if VERDICT_LABELS[inv.verdict].lower() not in text.lower():
        return _fallback(inv, case,
                         "Groq response did not keep the verdict label")
    return ExplanationResult(
        text=text, source="groq", model=used_model,
        status=f"Explanation written by Groq ({used_model}) from the "
               "computed evidence. Verdict, SQL and numbers are "
               "deterministic and unchanged.")

# ------------------------------------------------------------- evaluation


def evaluate(cases: list[Case]) -> tuple[pd.DataFrame, dict]:
    rows = []
    for case in cases:
        inv = investigate(case)
        rows.append({
            "case_id": case.case_id,
            "title": case.title,
            "fault": case.fault,
            "ground_truth": case.ground_truth,
            "predicted": inv.verdict,
            "correct": inv.verdict == case.ground_truth,
            "confidence": inv.confidence,
            "kpi_change_pct": round(inv.kpi_change_pct, 2),
            "sql_ok": inv.sql_ok,
            "latency_ms": round(inv.latency_ms, 2),
            "evidence": " | ".join(inv.evidence),
        })
    results = pd.DataFrame(rows)
    real = results[results.ground_truth == "real_business_change"]
    weak = results[results.ground_truth == "not_enough_evidence"]
    summary = {
        "cases": int(len(results)),
        "verdict_accuracy": float(results.correct.mean()),
        "root_cause_accuracy": float(results.correct.mean()),
        "sql_execution_success": float(results.sql_ok.mean()),
        "false_alarm_rate": float((real.predicted != "real_business_change").mean())
        if len(real) else 0.0,
        "refusal_accuracy": float((weak.predicted == "not_enough_evidence").mean())
        if len(weak) else 0.0,
        "mean_confidence_correct": float(results.loc[results.correct, "confidence"].mean()),
        "mean_latency_ms": float(results.latency_ms.mean()),
    }
    return results, summary


def confusion_matrix(results: pd.DataFrame) -> pd.DataFrame:
    cm = pd.crosstab(results.ground_truth, results.predicted)
    return cm.reindex(index=VERDICTS, columns=VERDICTS, fill_value=0)
