"""Build kpi_forensics_agent.ipynb (standalone, no src imports)."""
import json
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


md("""
# KPI Forensics Agent
### Did the business really change, or did the data lie?

A Gen AI Data Analyst flagship project. The agent investigates a KPI jump or
drop and verdicts: real business change, metric definition changed,
logging/tracking bug, pipeline/freshness issue, or not enough evidence.

**Data honesty:** every row in this notebook is synthetic (seed 42),
generated below. It describes no real company. The verdict, SQL, numbers
and confidence are deterministic and offline. An optional Groq layer
(openai/gpt-oss-20b) can rewrite the explanation from computed evidence
when GROQ_API_KEY is set; it never decides the verdict.
""")
md("## 1. Setup")
code("import re\nimport time\nimport numpy as np\nimport pandas as pd\nimport matplotlib.pyplot as plt")
code("pd.set_option('display.width', 120)\nSEED = 42\nrng = np.random.default_rng(SEED)")
code("CATEGORIES = ['Electronics', 'Fashion', 'Grocery', 'Home', 'Beauty']\nCITIES = ['Delhi', 'Mumbai', 'Bengaluru', 'Hyderabad', 'Chennai', 'Pune']\nCHANNELS = ['App', 'Web', 'Marketplace']")

md("## 2. Generate synthetic orders (180 days)")
code("cat_price = {'Electronics': 5200, 'Fashion': 1600, 'Grocery': 750, 'Home': 2400, 'Beauty': 950}")
code("""
rows = []
order_id = 100000
start = pd.Timestamp('2025-01-01')
for d in range(180):
    date = start + pd.Timedelta(days=d)
    weekend = 1.22 if date.weekday() >= 5 else 1.0
    trend = 1.0 + 0.0009 * d
    wave = 1.0 + 0.06 * np.sin(2 * np.pi * d / 7)
    n = int(rng.normal(430 * weekend * trend * wave, 26))
    cats = rng.choice(CATEGORIES, size=n, p=[.24, .26, .22, .15, .13])
    cities = rng.choice(CITIES, size=n, p=[.24, .22, .20, .13, .11, .10])
    chans = rng.choice(CHANNELS, size=n, p=[.48, .34, .18])
    status = rng.choice(['completed', 'cancelled', 'returned'], size=n, p=[.88, .07, .05])
    base = np.array([cat_price[c] for c in cats], dtype=float)
    gross = np.round(rng.lognormal(mean=np.log(base), sigma=0.42), 2)
    discount = np.round(rng.beta(2.0, 9.0, size=n), 4)
    customers = rng.integers(50000, 90000, size=n)
    hours = rng.integers(0, 24, size=n)
    for i in range(n):
        order_id += 1
        net = gross[i] * (1 - discount[i]) if status[i] == 'completed' else 0.0
        rows.append({'order_id': order_id, 'customer_id': int(customers[i]),
                     'order_date': date, 'order_hour': int(hours[i]),
                     'category': cats[i], 'city': cities[i], 'channel': chans[i],
                     'status': status[i], 'gross_amount': float(gross[i]),
                     'discount_pct': float(discount[i]),
                     'net_revenue': round(float(net), 2),
                     'reported_revenue': round(float(net), 2)})
print('rows generated:', len(rows))
""")
code("df = pd.DataFrame(rows)\ndf.head()")
code("# realistic baseline: ~1% missing customer ids\nmask = rng.random(len(df)) < 0.01\ndf.loc[mask, 'customer_id'] = np.nan\ndf['customer_id'].isna().mean()")

md("## 3. Data understanding")
code("df.shape")
code("df.dtypes")
code("df['order_date'].min(), df['order_date'].max(), df['order_date'].nunique()")
code("df.describe(include='number').T")
code("df['status'].value_counts(normalize=True)")
code("df['category'].value_counts(normalize=True)")
code("df['channel'].value_counts(normalize=True)")
code("df['city'].value_counts(normalize=True)")
code("daily = df.groupby('order_date').agg(orders=('order_id', 'count'), revenue=('reported_revenue', 'sum'))\ndaily.head(10)")
code("daily['revenue'].describe()")
code("""
plt.figure(figsize=(11, 3.5))
plt.plot(daily.index, daily['revenue'])
plt.title('Daily reported revenue (synthetic)')
plt.ylabel('Rs')
plt.tight_layout()
plt.show()
""")
code("""
plt.figure(figsize=(11, 3.5))
plt.plot(daily.index, daily['orders'])
plt.title('Daily orders (synthetic)')
plt.tight_layout()
plt.show()
""")

md("## 4. Cleaning and quality checks on the clean data")
code("df.isna().sum()")
code("df.duplicated(subset=['order_id']).sum()")
code("(df['gross_amount'] <= 0).sum()")
code("df['discount_pct'].describe()")
code("# revenue must be zero for cancelled/returned under definition v1\ndf.groupby('status')['reported_revenue'].agg(['count', 'sum', 'mean'])")
code("# check: reported == net for completed orders\ncompleted = df[df['status'] == 'completed']\n(completed['reported_revenue'] - completed['net_revenue']).abs().max()")

md("## 5. Metric definition registry")
md("""
A KPI is not just a column. It has a formula, exclusions, grain and owner.
Definition drift = the formula changed, so old and new numbers no longer
compare, even if the business did nothing.
""")
code("""
METRIC_DEFINITIONS = {
    'revenue_v1': 'SUM(net_revenue) where status = completed',
    'revenue_v2_gross': 'SUM(gross_amount) where status = completed',
    'revenue_v2_all_status': 'SUM(net) for all statuses',
    'revenue_v2_shipping': 'SUM(net_revenue * 1.08) where status = completed',
    'revenue_v2_no_marketplace': 'SUM(net_revenue) completed, channel != Marketplace',
}
METRIC_DEFINITIONS
""")

md("## 6. Baseline week vs current week")
code("""
max_date = df['order_date'].max()
current0 = df[df['order_date'] > max_date - pd.Timedelta(days=7)].copy()
baseline0 = df[(df['order_date'] <= max_date - pd.Timedelta(days=7)) &
               (df['order_date'] > max_date - pd.Timedelta(days=14))].copy()
len(baseline0), len(current0)
""")
code("baseline0['reported_revenue'].sum() / 7, current0['reported_revenue'].sum() / 7")

md("## 7. Fault injection: 30 labelled cases")
md("""
Each case injects one known fault into the current week (or a real business
change, or a weak-evidence trap). Ground truth is known, so the agent can be
scored honestly.
""")
code("cases = []\ncase_rng = np.random.default_rng(SEED + 7)")
code("""
def add_case(cid, title, truth, fault, mutate, after='revenue_v1', known=True):
    cur = mutate(current0.copy()).reset_index(drop=True)
    cases.append({'case_id': cid, 'title': title, 'ground_truth': truth,
                  'fault': fault, 'baseline': baseline0.copy().reset_index(drop=True),
                  'current': cur, 'definition_before': 'revenue_v1',
                  'definition_after': after, 'definition_known': known})
""")
code("""
def drop_frac(frac, where=None):
    def f(cur):
        idx = cur.index if where is None else cur.index[where(cur)]
        drop = case_rng.choice(idx, size=int(len(idx) * frac), replace=False)
        return cur.drop(index=drop)
    return f
""")
md("### Real business change (6)")
code("add_case('C01', 'Demand drop 30%', 'real_business_change', 'real_demand_drop', drop_frac(0.30))")
code("""
add_case('C02', 'AOV drop 25%', 'real_business_change', 'real_aov_drop',
         lambda c: c.assign(gross_amount=c.gross_amount * 0.75,
                            net_revenue=c.net_revenue * 0.75,
                            reported_revenue=c.reported_revenue * 0.75))
""")
code("add_case('C03', 'Electronics collapse', 'real_business_change', 'real_category_drop', drop_frac(0.60, lambda c: c.category == 'Electronics'))")
code("add_case('C04', 'App channel drop', 'real_business_change', 'real_channel_drop', drop_frac(0.50, lambda c: c.channel == 'App'))")
code("""
def deeper_discount(c):
    d = np.minimum(c.discount_pct + 0.18, 0.85)
    net = np.where(c.status == 'completed', c.gross_amount * (1 - d), 0)
    return c.assign(discount_pct=d, net_revenue=net, reported_revenue=net)
add_case('C05', 'Deeper discounting', 'real_business_change', 'real_discount_increase', deeper_discount)
""")
code("""
def returns_spike(c):
    c = c.copy()
    idx = c.index[c.status == 'completed']
    flip = case_rng.choice(idx, size=int(len(idx) * 0.14), replace=False)
    c.loc[flip, 'status'] = 'returned'
    c.loc[flip, ['net_revenue', 'reported_revenue']] = 0.0
    return c
add_case('C06', 'Returns spike', 'real_business_change', 'real_returns_spike', returns_spike)
""")
md("### Definition changed (6)")
code("add_case('C07', 'Gross instead of net', 'definition_changed', 'gross_vs_net', lambda c: c.assign(reported_revenue=np.where(c.status == 'completed', c.gross_amount, 0)), after='revenue_v2_gross')")
code("add_case('C08', 'Cancelled included', 'definition_changed', 'cancelled_included', lambda c: c.assign(reported_revenue=c.gross_amount * (1 - c.discount_pct)), after='revenue_v2_all_status')")
code("add_case('C09', 'Returned included', 'definition_changed', 'returned_included', lambda c: c.assign(reported_revenue=np.where(c.status != 'cancelled', c.gross_amount * (1 - c.discount_pct), 0)), after='revenue_v2_all_status')")
code("add_case('C10', 'Shipping included', 'definition_changed', 'shipping_included', lambda c: c.assign(reported_revenue=c.reported_revenue * 1.08), after='revenue_v2_shipping')")
code("add_case('C11', 'Marketplace excluded', 'definition_changed', 'channel_filter_added', lambda c: c.assign(reported_revenue=np.where(c.channel == 'Marketplace', 0, c.reported_revenue)), after='revenue_v2_no_marketplace')")
code("add_case('C12', 'Gross, metadata missing', 'definition_changed', 'gross_vs_net_unknown_meta', lambda c: c.assign(reported_revenue=np.where(c.status == 'completed', c.gross_amount, 0)), after='revenue_v2_gross', known=False)")
md("### Logging / tracking bug (7)")
code("add_case('C13', 'Duplicate events', 'logging_tracking_bug', 'duplicate_events', lambda c: pd.concat([c, c.sample(frac=0.25, random_state=1)], ignore_index=True))")
code("add_case('C14', 'Null customer spike', 'logging_tracking_bug', 'null_customer_spike', lambda c: c.assign(customer_id=np.where(case_rng.random(len(c)) < 0.42, np.nan, c.customer_id)))")
code("add_case('C15', 'Category renamed', 'logging_tracking_bug', 'category_rename', lambda c: c.assign(category=c.category.replace({'Electronics': 'Consumer Electronics'})))")
code("add_case('C16', 'Channel renamed', 'logging_tracking_bug', 'channel_rename', lambda c: c.assign(channel=c.channel.replace({'App': 'Mobile App'})))")
code("""
add_case('C17', 'Status code changed', 'logging_tracking_bug', 'status_code_change',
         lambda c: c.assign(status=c.status.replace({'completed': 'COMPLETE'}),
                            reported_revenue=np.where(c.status == 'completed', 0, c.reported_revenue)))
""")
code("add_case('C18', 'Timezone shift', 'logging_tracking_bug', 'timezone_shift', lambda c: c.assign(order_date=np.where(c.order_hour >= 18, c.order_date + pd.Timedelta(days=1), c.order_date)))")
code("""
def dup_new_ids(c):
    dup = c.sample(frac=0.22, random_state=3).copy()
    dup['order_id'] = dup['order_id'] + 900000
    return pd.concat([c, dup], ignore_index=True)
add_case('C19', 'Double-fire fresh ids', 'logging_tracking_bug', 'duplicate_new_ids', dup_new_ids)
""")
md("### Pipeline / freshness issue (6)")
code("add_case('C20', 'Missing day', 'pipeline_freshness_issue', 'missing_day', lambda c: c[c.order_date != c.order_date.max() - pd.Timedelta(days=2)])")
code("""
def partial_load(c):
    cut = c.order_date.max() - pd.Timedelta(days=2)
    return pd.concat([c[c.order_date <= cut],
                      c[c.order_date > cut].sample(frac=0.40, random_state=2)],
                     ignore_index=True)
add_case('C21', 'Partial load', 'pipeline_freshness_issue', 'partial_load', partial_load)
""")
code("add_case('C22', 'Late load', 'pipeline_freshness_issue', 'late_load', lambda c: c[c.order_date != c.order_date.max()])")
code("add_case('C23', 'Grocery partition missing', 'pipeline_freshness_issue', 'missing_category_partition', lambda c: c[c.category != 'Grocery'])")
code("add_case('C24', 'Bengaluru partition missing', 'pipeline_freshness_issue', 'missing_city_partition', lambda c: c[c.city != 'Bengaluru'])")
code("""
def stale_repeat(c):
    last = c.order_date.max()
    prev = c[c.order_date == last - pd.Timedelta(days=1)].copy()
    prev['order_date'] = last
    return pd.concat([c[c.order_date != last], prev], ignore_index=True)
add_case('C25', 'Stale repeat day', 'pipeline_freshness_issue', 'stale_repeat', stale_repeat)
""")
md("### Not enough evidence (5)")
code("add_case('C26', 'Noise move', 'not_enough_evidence', 'noise_move', drop_frac(0.02))")
code("add_case('C27', 'Only two days', 'not_enough_evidence', 'short_current_window', lambda c: c[c.order_date > c.order_date.max() - pd.Timedelta(days=2)])")
code("""
def conflicting(c):
    c = c.drop(index=case_rng.choice(c.index, size=int(len(c) * 0.25), replace=False)).copy()
    c['reported_revenue'] = np.where(c.status == 'completed', c.gross_amount, 0)
    return c
add_case('C28', 'Conflicting signals', 'not_enough_evidence', 'conflicting_signals', conflicting, after='revenue_v2_gross', known=False)
""")
code("add_case('C29', 'Short baseline', 'not_enough_evidence', 'short_baseline', lambda c: c)")
code("""
c29 = cases[28]
c29['baseline'] = c29['baseline'][
    c29['baseline'].order_date > c29['baseline'].order_date.max() - pd.Timedelta(days=2)
].reset_index(drop=True)
""")
code("add_case('C30', 'No move', 'not_enough_evidence', 'no_move', lambda c: c)")
code("len(cases), pd.Series([c['ground_truth'] for c in cases]).value_counts().to_dict()")

md("## 8. SQL safety: read-only guard")
code("""
FORBIDDEN = re.compile(r'\\b(insert|update|delete|drop|alter|truncate|create|replace|merge|grant|revoke|copy|attach|pragma|vacuum)\\b', re.I)
def validate_sql(sql):
    if not sql or not sql.strip():
        return False, 'empty query'
    body = sql.strip().rstrip(';').strip()
    if ';' in body:
        return False, 'multiple statements not allowed'
    if not re.match(r'(?is)^(select|with)\\b', body):
        return False, 'only SELECT / WITH allowed'
    hit = FORBIDDEN.search(body)
    if hit:
        return False, f'forbidden keyword: {hit.group(0)}'
    return True, 'ok'
""")
code("validate_sql('SELECT COUNT(*) FROM orders')")
code("validate_sql('DELETE FROM orders')")
code("validate_sql('SELECT * FROM orders; DROP TABLE orders')")
code("""
SQL_TEMPLATES = {
    'revenue_trend': 'SELECT order_date, COUNT(*) AS orders, SUM(reported_revenue) AS revenue FROM orders GROUP BY order_date ORDER BY order_date',
    'decomposition': 'SELECT category, COUNT(*) AS orders, SUM(reported_revenue) AS revenue FROM orders GROUP BY category ORDER BY revenue DESC',
}
SQL_TEMPLATES
""")
code("""
def run_sql(frame, sql):
    ok, reason = validate_sql(sql)
    if not ok:
        raise ValueError(f'SQL rejected: {reason}')
    try:
        import duckdb
        con = duckdb.connect(':memory:')
        con.register('orders', frame)
        return con.execute(sql).fetchdf()
    except ImportError:
        import sqlite3
        con = sqlite3.connect(':memory:')
        frame.to_sql('orders', con, index=False)
        return pd.read_sql_query(sql, con)
""")
code("run_sql(current0, SQL_TEMPLATES['decomposition'])")

md("## 9. Agent checks (graph nodes in plain Python)")
md("Nodes: understand question → select definition → generate SQL → validate → run → quality checks → decomposition → verdict. No LangGraph claim; the graph is explicit functions.")
code("""
def share(frame, col):
    return frame[col].value_counts(normalize=True).to_dict()
""")
code("""
def run_checks(case):
    b, c = case['baseline'], case['current']
    checks = []
    def add(name, status, detail, value=0.0):
        checks.append({'name': name, 'status': status, 'detail': detail, 'value': value})
    b_days, c_days = b.order_date.nunique(), c.order_date.nunique()
    add('baseline_days', 'pass' if b_days >= 5 else 'fail', f'baseline has {b_days} days', b_days)
    add('current_days', 'pass' if c_days >= 5 else 'fail', f'current has {c_days} days', c_days)
    full = pd.date_range(c.order_date.min(), c.order_date.max(), freq='D') if c_days else []
    missing = len(full) - c_days
    add('missing_days', 'fail' if missing >= 1 else 'pass', f'{missing} calendar day(s) missing', missing)
    b_daily = len(b) / max(b_days, 1)
    last_ratio = len(c[c.order_date == c.order_date.max()]) / b_daily if b_daily else 0
    add('last_day_completeness', 'fail' if last_ratio < 0.55 else 'pass',
        f'last day rows are {last_ratio:.0%} of baseline daily average', last_ratio)
    add('expected_window_days', 'fail' if 5 <= c_days < 7 else 'pass',
        f'current window has {c_days} of expected 7 days', c_days)
    add('extra_window_days', 'fail' if c_days > 7 else 'pass',
        f'current window spans {c_days} days, more than 7', c_days)
    if c_days >= 2:
        last_ids = set(c[c.order_date == c.order_date.max()].order_id)
        prev_ids = set(c[c.order_date == c.order_date.max() - pd.Timedelta(days=1)].order_id)
        overlap = len(last_ids & prev_ids) / max(len(last_ids), 1)
    else:
        overlap = 0.0
    add('stale_day_overlap', 'fail' if overlap > 0.5 else 'pass',
        f'{overlap:.0%} of last-day order ids repeat previous day', overlap)
    dup_rate = 1 - c.order_id.nunique() / max(len(c), 1)
    add('duplicate_order_ids', 'fail' if dup_rate > 0.03 else 'pass',
        f'duplicate order_id rate {dup_rate:.1%}', dup_rate)
    key_cols = ['customer_id', 'order_date', 'category', 'city', 'channel', 'gross_amount']
    ndup = c.duplicated(subset=key_cols).mean()
    b_ndup = b.duplicated(subset=key_cols).mean()
    add('near_duplicate_rows', 'fail' if ndup - b_ndup > 0.05 else 'pass',
        f'near-duplicate rate {ndup:.1%} vs baseline {b_ndup:.1%}', float(ndup - b_ndup))
    null_c = c.customer_id.isna().mean()
    add('null_customer_rate', 'fail' if null_c > 0.12 else 'pass',
        f'null customer_id {null_c:.1%}', float(null_c))
    for col in ['category', 'channel', 'city', 'status']:
        bs, cs = share(b, col), share(c, col)
        new_vals = {k: v for k, v in cs.items() if k not in bs and v > 0.04}
        gone_vals = {k: v for k, v in bs.items() if k not in cs and v > 0.04}
        if new_vals:
            add(f'new_{col}_values', 'fail', f'new {col} value(s): ' + ', '.join(new_vals), max(new_vals.values()))
        if gone_vals:
            add(f'missing_{col}_values', 'fail', f'{col} value(s) disappeared: ' + ', '.join(gone_vals), max(gone_vals.values()))
    recomputed = c.loc[c.status == 'completed', 'net_revenue'].sum()
    mismatch = (c.reported_revenue.sum() - recomputed) / recomputed if recomputed else 0.0
    add('definition_reconciliation', 'fail' if abs(mismatch) > 0.03 else 'pass',
        f'reported revenue is {mismatch:+.1%} vs recomputed net completed', float(mismatch))
    if case['definition_known'] and case['definition_before'] != case['definition_after']:
        add('definition_version', 'fail', f"definition changed {case['definition_before']} -> {case['definition_after']}", 1.0)
    elif not case['definition_known']:
        add('definition_version', 'warn', 'definition version not recorded', 0.0)
    else:
        add('definition_version', 'pass', 'definition unchanged', 0.0)
    return checks
""")
code("pd.DataFrame(run_checks(cases[12]))  # C13 duplicate events")
code("""
def decompose(case):
    out = {}
    for label, frame in [('baseline', case['baseline']), ('current', case['current'])]:
        days = max(frame.order_date.nunique(), 1)
        out[label] = {'orders_per_day': len(frame) / days,
                      'revenue_per_day': frame.reported_revenue.sum() / days,
                      'revenue_per_order': frame.reported_revenue.sum() / max(len(frame), 1),
                      'returned_share': float((frame.status == 'returned').mean()),
                      'avg_discount': float(frame.discount_pct.mean())}
    for key in ['orders_per_day', 'revenue_per_day', 'revenue_per_order']:
        base = out['baseline'][key]
        out[key + '_change_pct'] = (out['current'][key] - base) / base * 100 if base else 0.0
    movers = {}
    for cat in CATEGORIES:
        bb = case['baseline'][case['baseline'].category == cat].reported_revenue.sum() / max(case['baseline'].order_date.nunique(), 1)
        cc = case['current'][case['current'].category == cat].reported_revenue.sum() / max(case['current'].order_date.nunique(), 1)
        movers[cat] = (cc - bb) / bb * 100 if bb else 0.0
    out['category_revenue_change_pct'] = movers
    return out
""")
code("decompose(cases[0])")

md("## 10. Verdict logic")
code("""
def decide(case, failed, kpi_chg, orders_chg, aov_chg, decomp):
    ev = [f'Revenue/day {kpi_chg:+.1f}%, orders/day {orders_chg:+.1f}%, revenue/order {aov_chg:+.1f}%.']
    if 'baseline_days' in failed or 'current_days' in failed:
        ev.append('Comparison window too short to trust a verdict.')
        return 'not_enough_evidence', 0.85, ev
    severe = [n for n in failed if n not in ('baseline_days', 'current_days')]
    if abs(kpi_chg) < 4 and not severe:
        ev.append('Move inside normal weekly noise, no check failed.')
        return 'not_enough_evidence', 0.80, ev
    logging_hits = [n for n in failed if n.startswith(('duplicate', 'near_duplicate', 'null_customer', 'new_')) or n == 'extra_window_days']
    pipeline_hits = [n for n in failed if n in ('missing_days', 'last_day_completeness', 'expected_window_days', 'stale_day_overlap')]
    missing_partition = [n for n in failed if n.startswith('missing_') and n not in ('missing_days', 'missing_status_values')]
    definition_hits = [n for n in failed if n.startswith('definition_')]
    if not case['definition_known'] and definition_hits and abs(orders_chg) > 12:
        ev.append('Revenue does not reconcile AND volume moved, no definition record. Refuse.')
        return 'not_enough_evidence', 0.75, ev
    if 'stale_day_overlap' in failed:
        ev.append(failed['stale_day_overlap']['detail'])
        return 'pipeline_freshness_issue', 0.90, ev
    if logging_hits:
        ev.extend(failed[n]['detail'] for n in logging_hits)
        return 'logging_tracking_bug', 0.92, ev
    if pipeline_hits or missing_partition:
        ev.extend(failed[n]['detail'] for n in pipeline_hits + missing_partition)
        return 'pipeline_freshness_issue', 0.90, ev
    if definition_hits:
        ev.extend(failed[n]['detail'] for n in definition_hits)
        return 'definition_changed', 0.90, ev
    if abs(kpi_chg) >= 6:
        worst = min(decomp['category_revenue_change_pct'].items(), key=lambda kv: kv[1])
        ev.append(f'All data checks passed. Biggest category mover: {worst[0]} {worst[1]:+.1f}%.')
        return 'real_business_change', 0.88, ev
    ev.append('Move is small and no check explains it cleanly.')
    return 'not_enough_evidence', 0.70, ev
""")
code("""
def investigate(case):
    t0 = time.perf_counter()
    combined = pd.concat([case['baseline'], case['current']], ignore_index=True)
    sql_ok = True
    try:
        run_sql(combined, SQL_TEMPLATES['revenue_trend'])
        run_sql(case['current'], SQL_TEMPLATES['decomposition'])
    except Exception:
        sql_ok = False
    checks = run_checks(case)
    failed = {ch['name']: ch for ch in checks if ch['status'] == 'fail'}
    decomp = decompose(case)
    verdict, confidence, evidence = decide(
        case, failed, decomp['revenue_per_day_change_pct'],
        decomp['orders_per_day_change_pct'], decomp['revenue_per_order_change_pct'], decomp)
    return {'case_id': case['case_id'], 'title': case['title'], 'fault': case['fault'],
            'ground_truth': case['ground_truth'], 'predicted': verdict,
            'correct': verdict == case['ground_truth'], 'confidence': confidence,
            'kpi_change_pct': round(decomp['revenue_per_day_change_pct'], 2),
            'sql_ok': sql_ok, 'latency_ms': round((time.perf_counter() - t0) * 1000, 2),
            'evidence': ' | '.join(evidence)}
""")
code("investigate(cases[0])")
code("investigate(cases[12])")
code("investigate(cases[27])")

md("## 11. Evaluation on all 30 cases")
code("results = pd.DataFrame([investigate(c) for c in cases])\nresults")
code("results['correct'].mean()")
code("results.groupby('ground_truth')['correct'].agg(['sum', 'count', 'mean'])")
code("""
VERDICTS = ['real_business_change', 'definition_changed', 'logging_tracking_bug',
            'pipeline_freshness_issue', 'not_enough_evidence']
cm = pd.crosstab(results['ground_truth'], results['predicted']).reindex(
    index=VERDICTS, columns=VERDICTS, fill_value=0)
cm
""")
code("""
plt.figure(figsize=(7, 5.5))
plt.imshow(cm.values, cmap='Blues')
plt.xticks(range(len(VERDICTS)), VERDICTS, rotation=30, ha='left')
plt.yticks(range(len(VERDICTS)), VERDICTS)
for i in range(len(VERDICTS)):
    for j in range(len(VERDICTS)):
        plt.text(j, i, cm.values[i, j], ha='center', va='center')
plt.title('Confusion matrix (synthetic fault suite)')
plt.tight_layout()
plt.show()
""")
code("""
real = results[results.ground_truth == 'real_business_change']
weak = results[results.ground_truth == 'not_enough_evidence']
summary = {
    'cases': len(results),
    'verdict_accuracy': float(results['correct'].mean()),
    'sql_execution_success': float(results['sql_ok'].mean()),
    'false_alarm_rate': float((real['predicted'] != 'real_business_change').mean()),
    'refusal_accuracy': float((weak['predicted'] == 'not_enough_evidence').mean()),
    'mean_latency_ms': float(results['latency_ms'].mean()),
}
summary
""")
md("""
**Honest reading:** accuracy here is on this project's own synthetic fault
suite with known ground truth. It proves the checks catch the injected
faults; it does not claim the same accuracy on real company data, where
faults are messier and definition records are often missing.
""")
code("results[~results['correct']]")

md("## 12. Business insights from the investigation pattern")
code("""
# Which fault family moves the KPI most in this suite?
results.groupby('ground_truth')['kpi_change_pct'].agg(['min', 'max', 'mean'])
""")
code("""
plt.figure(figsize=(9, 4))
results.boxplot(column='kpi_change_pct', by='ground_truth', rot=20)
plt.title('KPI move size by true cause (synthetic suite)')
plt.suptitle('')
plt.tight_layout()
plt.show()
""")
md("""
Insight: move size alone cannot tell the cause. A definition change can move
revenue more than a real demand drop. That is why the agent checks
definitions, freshness and logging before it explains the business.
""")


md("""
## 13. Optional Groq explanation layer

Groq only rewrites the finished investigation for stakeholders. It gets
the already-computed verdict, confidence, decomposition, evidence and
failed checks, and must use only those numbers, invent no causes, and
keep the verdict unchanged. No key, an API error, an empty response, or
a response that drops the verdict label all fall back to the
deterministic explanation, labelled as a fallback.

- Default model: `openai/gpt-oss-20b`
- 404 / model-not-found only: retry once with `openai/gpt-oss-120b`
- Override: `GROQ_MODEL` environment variable
- Key: only from `GROQ_API_KEY` in the environment, never in code

In VS Code PowerShell: `$env:GROQ_API_KEY="your-key-here"` then run the
dashboard. Never paste the key into chat or commit it.
""")
code("""
import os
groq_key_detected = bool(os.environ.get('GROQ_API_KEY', '').strip())
groq_model_name = os.environ.get('GROQ_MODEL', '').strip() or 'openai/gpt-oss-20b'
print('GROQ_API_KEY detected:', 'yes' if groq_key_detected else 'no')
print('Groq model:', groq_model_name)
""")
code("""
# The prompt carries only computed evidence. The verdict is fixed before
# Groq ever sees it, and the reply is rejected if it drops the label.
def build_groq_messages(verdict_label, confidence, evidence):
    system = ('Rewrite this KPI investigation for a stakeholder. Use only '
              'the supplied numbers and evidence, invent no causes, keep '
              'the verdict exactly unchanged and state it first.')
    user = f"Verdict: {verdict_label} (confidence {confidence:.0%}). Evidence: " + ' '.join(evidence)
    return [{'role': 'system', 'content': system},
            {'role': 'user', 'content': user}]

def groq_reply_is_valid(text, verdict_label):
    return bool(text and text.strip()) and verdict_label.lower() in text.lower()

demo_messages = build_groq_messages('Logging / tracking bug', 0.92,
                                    ['Duplicate order_id rate jumped to 8.1%.'])
print(demo_messages[0]['content'][:80], '...')
print('valid reply check:', groq_reply_is_valid(
    'Verdict: Logging / tracking bug. Duplicates explain the jump.',
    'Logging / tracking bug'))
print('invalid reply check:', groq_reply_is_valid(
    'Revenue moved, trust me.', 'Logging / tracking bug'))
""")
code("""
# Real call shape (not executed here; the dashboard does this live).
# from groq import Groq
# client = Groq(api_key=os.environ['GROQ_API_KEY'])
# reply = client.chat.completions.create(
#     model=groq_model_name, messages=demo_messages,
#     temperature=0.2, max_tokens=400)
# text = reply.choices[0].message.content
# On a 404/model_not_found error, retry once with openai/gpt-oss-120b.
# Then accept text only if groq_reply_is_valid(text, verdict_label),
# otherwise show the deterministic explanation labelled as fallback.
print('Groq call is optional and guarded; verdict stays deterministic.')
""")

md("## 14. Write the Streamlit dashboard file")
md("The final part generates `streamlit_app.py` next to this notebook. The dashboard imports the tested `kpi_forensics.py` module in the project zip; this notebook itself stays standalone.")
streamlit_code = (ROOT / "streamlit_app.py").read_text()
chunks = [streamlit_code[i:i + 6000] for i in range(0, len(streamlit_code), 6000)]
code("streamlit_parts = []")
for chunk in chunks:
    code(f"streamlit_parts.append({chunk!r})")
code("""
with open('streamlit_app.py', 'w') as f:
    f.write(''.join(streamlit_parts))
print('streamlit_app.py written')
""")
md("""
## 15. How to run
1. Open this folder in VS Code.
2. `pip install -r requirements.txt`
3. Run this notebook top to bottom.
4. Optional Groq explanation: in PowerShell run
   `$env:GROQ_API_KEY="your-key-here"` (never paste the key in chat)
5. `streamlit run streamlit_app.py`
6. `pytest tests -q`
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12"},
}
out = ROOT / "kpi_forensics_agent.ipynb"
out.write_text(nbf.writes(nb))
print(f"wrote {out} with {len(cells)} cells")
