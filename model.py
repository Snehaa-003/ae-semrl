from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
from itertools import combinations

app = Flask(__name__)
CORS(app)


# ─────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────
def col_of(symbol):
    return symbol.rsplit("=", 1)[0]

def type_of(col):
    col_l = col.lower()
    if "sales" in col_l:   return "sales"
    if "revenue" in col_l: return "revenue"
    return "other"

def product_of(col):
    parts = col.replace("_", "-").split("-")
    return [p.upper() for p in reversed(parts) if p][0]


# ─────────────────────────────────────────────────────────────────
# DATASET TYPE DETECTION
# ─────────────────────────────────────────────────────────────────
def detect_financial_dataset(df):
    cols_l = [c.lower() for c in df.columns]
    price_hits  = sum(1 for c in cols_l if any(k in c for k in
                      ["price", "open", "high", "low", "close", "cap"]))
    volume_hits = sum(1 for c in cols_l if "volume" in c or "vol" in c)
    return price_hits >= 2 or (price_hits >= 1 and volume_hits >= 1)

def detect_sales_revenue_dataset(df):
    sales_cols = [c for c in df.columns if "sales" in c.lower()]
    rev_cols   = [c for c in df.columns if "revenue" in c.lower()]
    return len(sales_cols) >= 2 and len(rev_cols) >= 2

def detect_quantity_basket(df):
    METRIC_KEYWORDS = ["sales", "revenue", "price", "open", "high", "low", "close",
                       "volume", "cap", "rate", "score", "index", "pct", "change",
                       "total", "count", "avg", "mean", "sum", "ratio", "amount"]
    num_df = df.select_dtypes(include=np.number)
    if num_df.shape[1] < 2:
        return False
    metric_cols = sum(1 for c in num_df.columns
                      if any(kw in c.lower() for kw in METRIC_KEYWORDS))
    non_metric = num_df.shape[1] - metric_cols
    return non_metric >= (num_df.shape[1] * 0.6)

def detect_dataset_type(df):
    num_cols = df.select_dtypes(include=np.number).columns
    str_cols = df.select_dtypes(include=["object", "string"]).columns
    if len(str_cols) > len(num_cols):
        return "market"
    return "numeric"

def clean_indian_numbers(df):
    for col in df.columns:
        if pd.api.types.is_string_dtype(df[col]):
            cleaned = df[col].astype(str).str.replace(",", "")
            converted = pd.to_numeric(cleaned, errors="coerce")
            if converted.notna().sum() > 0.5 * len(df):
                df[col] = converted
    return df


# ─────────────────────────────────────────────────────────────────
# SEMANTIC MEANING GENERATOR
# ─────────────────────────────────────────────────────────────────
FINANCIAL_STATE_PHRASES = {
    ("gap",                "high"): "Bitcoin's price jumped up overnight",
    ("gap",                "low"):  "Bitcoin's price barely moved overnight",
    ("intraday_change",    "high"): "the price rose during the trading day",
    ("intraday_change",    "low"):  "the price fell during the trading day",
    ("intraday_change_pct","high"): "the day's price gain was stronger than usual",
    ("intraday_change_pct","low"):  "the day's price gain was weaker than usual",
    ("price_spread",       "high"): "the price swung widely during the day (high volatility)",
    ("price_spread",       "low"):  "the price barely moved during the day (low volatility)",
    ("price_roc",          "high"): "the day ended with a strong positive return",
    ("price_roc",          "low"):  "the day ended with a negative or weak return",
    ("vol_ratio",          "high"): "more people were trading than usual",
    ("vol_ratio",          "low"):  "fewer people were trading than usual",
    ("above_ma7",          "high"): "the price was in a short-term uptrend",
    ("above_ma7",          "low"):  "the price was in a short-term downtrend",
    ("above_ma14",         "high"): "the price was in a longer-term uptrend",
    ("above_ma14",         "low"):  "the price was in a longer-term downtrend",
    ("Volume",             "high"): "trading volume was high",
    ("Volume",             "low"):  "trading volume was low",
    ("Market Cap",         "high"): "Bitcoin's total market value was high",
    ("Market Cap",         "low"):  "Bitcoin's total market value was low",
    ("Opening_price",      "high"): "the day started at a high price",
    ("Opening_price",      "low"):  "the day started at a low price",
    ("Closing_price",      "high"): "the day closed at a high price",
    ("Closing_price",      "low"):  "the day closed at a low price",
    ("High_price",         "high"): "the peak price of the day was high",
    ("High_price",         "low"):  "the peak price of the day was low",
    ("Low_price",          "high"): "even the lowest price of the day was above average",
    ("Low_price",          "low"):  "the lowest price of the day was below average",
    ("percent_change_24h", "high"): "the 24-hour price change was positive",
    ("percent_change_24h", "low"):  "the 24-hour price change was negative",
}

def generate_meaning(rule_dict, dataset_type):
    rule_str = rule_dict["rule"]
    conf     = rule_dict["confidence"]

    if conf >= 0.95:   tendency = "almost always"
    elif conf >= 0.80: tendency = "very likely"
    elif conf >= 0.65: tendency = "likely"
    else:              tendency = "somewhat likely"

    pct = int(conf * 100)

    ant_str, cons_str = rule_str.split(" → ")
    ant_parts = [p.strip() for p in ant_str.split(" + ")]

    def parse_sym(sym):
        if "=" in sym:
            col, state = sym.rsplit("=", 1)
            return col.strip(), state.strip()
        return sym.strip(), None

    antecedents          = [parse_sym(p) for p in ant_parts]
    cons_col, cons_state = parse_sym(cons_str)

    if dataset_type == "financial":
        def fin_phrase(col, state):
            return FINANCIAL_STATE_PHRASES.get((col, state), f"{col} was {state}")
        ant_phrases = [fin_phrase(c, s) for c, s in antecedents]
        cons_phrase = fin_phrase(cons_col, cons_state)
        if len(ant_phrases) == 2:
            ant_text = f"{ant_phrases[0]}, and {ant_phrases[1]}"
        else:
            ant_text = ant_phrases[0]
        return (f"On days when {ant_text} — "
                f"it is {tendency} ({pct}%) that {cons_phrase}.")

    elif dataset_type == "sales_revenue":
        def sr_label(col, state):
            t = "sales" if "sales" in col.lower() else "revenue"
            p = col.split("-")[-1] if "-" in col else col
            return f"{state} {t} of {p}"
        ant_descs = [sr_label(c, s) for c, s in antecedents]
        cons_desc = sr_label(cons_col, cons_state)
        ant_text  = " and ".join(ant_descs)
        return (f"When there is {ant_text}, it {tendency} "
                f"lead to {cons_desc} ({pct}% of the time).")

    elif dataset_type == "quantity_basket":
        ant_high = [c for c, s in antecedents if s == "high"]
        ant_low  = [c for c, s in antecedents if s == "low"]
        def join_items(items):
            return " and ".join(items)
        parts = []
        if ant_high:
            parts.append(f"more {join_items(ant_high)}")
        if ant_low:
            parts.append(f"less {join_items(ant_low)}")
        ant_clause = " but ".join(parts) if len(parts) == 2 else parts[0]
        if cons_state == "high":
            cons_clause = f"they are {tendency} ({pct}%) to also buy more {cons_col}"
        else:
            cons_clause = f"they are {tendency} ({pct}%) to buy less {cons_col}"
        return f"When a customer buys {ant_clause}, {cons_clause}."

    elif dataset_type == "market":
        def basket_label(col, state):
            if state == "high": return f"high quantities of {col}"
            if state == "low":  return f"low quantities of {col}"
            return col
        ant_items = [basket_label(c, s) for c, s in antecedents]
        ant_text  = " and ".join(ant_items)
        if cons_state == "high":
            cons_text = f"a {tendency} tendency to also purchase high quantities of {cons_col}"
        elif cons_state == "low":
            cons_text = f"a {tendency} tendency to purchase low quantities of {cons_col}"
        else:
            cons_text = f"a {tendency} tendency to also purchase {cons_col}"
        return f"If a customer buys {ant_text}, there is {cons_text}."

    else:
        ant_descs = [f"{c} is {s}" for c, s in antecedents]
        ant_text  = " and ".join(ant_descs)
        cons_text = f"{cons_col} is {cons_state}"
        return (f"When {ant_text}, it is {tendency} "
                f"({pct}% of the time) that {cons_text}.")


# ─────────────────────────────────────────────────────────────────
# SUGGESTION GENERATOR
# ─────────────────────────────────────────────────────────────────
def generate_suggestions(rules, dataset_type):
    if not rules or isinstance(rules, str):
        return []

    suggestions = []

    def col_of(s):  return s.rsplit("=", 1)[0]
    def state_of(s): return s.rsplit("=", 1)[1]

    def parse_rule(r):
        ant_str, cons_str = r["rule"].split(" → ")
        ants = [(s.rsplit("=",1)[0].strip(), s.rsplit("=",1)[1].strip()) for s in ant_str.split(" + ")]
        cons_col, cons_state = cons_str.rsplit("=", 1)
        return ants, cons_col.strip(), cons_state.strip()

    if dataset_type == "quantity_basket":
        bundle_done = set()
        promote_done = set()
        for r in rules:
            ants, cons_col, cons_state = parse_rule(r)
            ant_high = [c for c,s in ants if s=="high"]
            ant_low  = [c for c,s in ants if s=="low"]
            if r["lift"] >= 1.5 and r["confidence"] >= 0.75 and cons_state=="high" and ant_high:
                all_prods = ant_high + [cons_col]
                key = frozenset(all_prods)
                if key not in bundle_done:
                    bundle_done.add(key)
                    suggestions.append(
                        f"🛒 Bundle {' + '.join(all_prods)} together — customers who buy more of one "
                        f"tend to buy more of the others ({int(r['confidence']*100)}% of the time).")
                if len(bundle_done) >= 2: break
        for r in rules:
            ants, cons_col, cons_state = parse_rule(r)
            ant_high = [c for c,s in ants if s=="high"]
            ant_low  = [c for c,s in ants if s=="low"]
            if r["lift"] >= 1.5 and ant_low and ant_high and cons_state=="high":
                key = frozenset([ant_low[0], cons_col])
                if key not in promote_done:
                    promote_done.add(key)
                    suggestions.append(
                        f"📢 Promote {cons_col} alongside {ant_high[0]} — customers buying more {ant_high[0]} "
                        f"but less {ant_low[0]} are very likely to also pick up {cons_col} ({int(r['confidence']*100)}%).")
                if len(promote_done) >= 2: break
        high_rules = [r for r in rules
                      if all(state_of(s)=="high" for s in r["rule"].split(" → ")[0].split(" + "))
                      and state_of(r["rule"].split(" → ")[1])=="high"]
        if high_rules:
            top = high_rules[0]
            ants, cons_col, _ = parse_rule(top)
            prods = [c for c,s in ants] + [cons_col]
            suggestions.append(
                f"📦 Keep {', '.join(prods)} well-stocked together — they appear in the same basket "
                f"in {int(top['support']*100)}% of all transactions.")
        weak = sorted(rules, key=lambda x: x["lift"])
        weak_done = set()
        for r in weak:
            if r["lift"] >= 1.3: break
            ants, cons_col, _ = parse_rule(r)
            cols = tuple(sorted([c for c,s in ants] + [cons_col]))
            if cols not in weak_done:
                weak_done.add(cols)
                suggestions.append(
                    f"⚠️ {' and '.join(c for c,s in ants)} show a weak connection to {cons_col} "
                    f"(lift: {r['lift']}) — avoid forced bundling as customers don't naturally pair these.")
                break

    elif dataset_type == "sales_revenue":
        def prod(col): return col.split("-")[-1] if "-" in col else col
        for r in [x for x in rules if x.get("type")=="Sales→Sales"][:2]:
            ants, cons_col, cons_state = parse_rule(r)
            ant_high = [prod(c) for c,s in ants if s=="high"]
            cp = prod(cons_col)
            if cons_state == "low" and ant_high:
                suggestions.append(
                    f"⚠️ When {' and '.join(ant_high)} sell well, {cp} sales tend to drop — "
                    f"these products may be competing for the same customers. Consider separate targeting strategies.")
            elif cons_state == "high" and ant_high:
                suggestions.append(
                    f"📈 Strong sales of {' and '.join(ant_high)} are linked to high {cp} sales — "
                    f"consider running joint promotions to amplify this effect.")
        rev_rules = [x for x in rules if x.get("type")=="Sales→OwnRevenue"]
        if rev_rules:
            top = rev_rules[0]
            ants, cons_col, cons_state = parse_rule(top)
            low_sales = [prod(c) for c,s in ants if s=="low"]
            cp = prod(cons_col)
            if cons_state == "low" and low_sales:
                suggestions.append(
                    f"💰 Low sales of {low_sales[0]} almost always leads to low revenue of {cp} — "
                    f"boosting {low_sales[0]} volume is critical to protecting {cp} revenue.")
        cross = [x for x in rules if x.get("type")=="SalesRevPair→OtherRevenue"]
        if cross:
            top = cross[0]
            ants, cons_col, cons_state = parse_rule(top)
            ap = list(set(prod(c) for c,s in ants))
            cp = prod(cons_col)
            suggestions.append(
                f"🔗 {ap[0]}'s sales and revenue performance directly influences {cp} revenue — "
                f"monitor {ap[0]} as a leading indicator for {cp}.")
        top = rules[0]
        ants, cons_col, cons_state = parse_rule(top)
        low_prods = [prod(c) for c,s in ants if s=="low"]
        cp = prod(cons_col)
        if low_prods and cons_state == "low":
            suggestions.append(
                f"🎯 Most consistent pattern: when {low_prods[0]} sales are low, {cp} revenue drops — "
                f"set a sales floor target for {low_prods[0]} to prevent revenue loss in {cp}.")

    elif dataset_type == "financial":
        PLAIN_COL = {
            "gap": "overnight price gap", "intraday_change": "intraday price move",
            "intraday_change_pct": "intraday % change", "price_spread": "price range",
            "price_roc": "daily return", "vol_ratio": "relative volume",
            "above_ma7": "short-term trend", "above_ma14": "long-term trend",
            "Volume": "trading volume", "Market Cap": "market cap",
            "Opening_price": "opening price", "Closing_price": "closing price",
            "High_price": "day high", "Low_price": "day low",
            "percent_change_24h": "24h price change",
        }
        def pname(col): return PLAIN_COL.get(col, col)
        buy = [r for r in rules if "price_roc=high" in r["rule"] or "intraday_change=high" in r["rule"]]
        if buy:
            top = buy[0]
            ants, _, _ = parse_rule(top)
            conds = [f"{pname(c)} is {'high' if s=='high' else 'low'}" for c,s in ants]
            suggestions.append(
                f"📈 Buy Signal: When {' and '.join(conds)}, Bitcoin almost always ends the day with "
                f"strong gains ({int(top['confidence']*100)}%). These are historically strong bullish conditions.")
        vol_mc = [r for r in rules if "Volume=high" in r["rule"] and "Market Cap=high" in r["rule"]]
        if vol_mc:
            suggestions.append(
                f"💹 Volume Spike Alert: High trading volume combined with elevated prices strongly predicts "
                f"a high market cap ({int(vol_mc[0]['confidence']*100)}%). Watch volume spikes as early signals of valuation surges.")
        vol_warn = [r for r in rules if "price_spread=high" in r["rule"]]
        if vol_warn:
            suggestions.append(
                f"⚠️ High Volatility Day: Wide price swings during the day are linked to extreme price behaviour — "
                f"on volatile days, use caution and consider tighter stop-losses or smaller position sizes.")
        down = [r for r in rules if "price_roc=low" in r["rule"] or
                ("Closing_price=low" in r["rule"] and "Opening_price=low" in r["rule"])]
        if down:
            top = down[0]
            ants, _, _ = parse_rule(top)
            conds = [f"{pname(c)} is {'high' if s=='high' else 'low'}" for c,s in ants]
            suggestions.append(
                f"📉 Bearish Signal: When {' and '.join(conds)}, prices almost always stay suppressed "
                f"({int(top['confidence']*100)}%). Avoid opening long positions under these conditions.")
        trend = [r for r in rules if "above_ma7=high" in r["rule"] or "above_ma14=high" in r["rule"]]
        if trend:
            suggestions.append(
                f"🔍 Trend Confirmation: When Bitcoin trades above its moving average with high volume, "
                f"strong market cap follows. Use moving average crossovers as entry confirmation signals.")
        quiet = [r for r in rules if "price_spread=low" in r["rule"] and "High_price=low" in r["rule"]]
        if quiet:
            top = quiet[0]
            suggestions.append(
                f"😴 Low-Volatility Pattern: On days with a narrow price range and low price floor, "
                f"the day's peak is also consistently low ({int(top['confidence']*100)}%) — "
                f"low-volatility days rarely produce breakout moves. Wait for volume confirmation before entering.")

    return suggestions[:7]


# ─────────────────────────────────────────────────────────────────
# PURE-PYTHON APRIORI
# ─────────────────────────────────────────────────────────────────
def run_apriori(transactions, min_support=0.1, min_confidence=0.5,
                min_lift=1.1, rule_validator=None, dataset_type="general"):
    if not transactions:
        return []

    all_items = sorted(set(item for t in transactions for item in t))
    n         = len(transactions)

    def sup(itemset):
        s = frozenset(itemset)
        return sum(1 for t in transactions if s.issubset(t)) / n

    freq1 = {frozenset([i]): sup([i]) for i in all_items}
    freq1 = {k: v for k, v in freq1.items() if v >= min_support}

    freq2 = {}
    for a, b in combinations(freq1, 2):
        ab = a | b
        s  = sup(ab)
        if s >= min_support:
            freq2[ab] = s

    results = []
    seen    = set()

    for pair, pair_sup in freq2.items():
        pair_cols = [col_of(s) for s in pair]

        for sym_c in all_items:
            cons_col_name = col_of(sym_c)
            item_fs = frozenset([sym_c])

            if item_fs.issubset(pair):     continue
            if cons_col_name in pair_cols: continue

            if rule_validator:
                valid, rule_type = rule_validator(pair, sym_c)
                if not valid:
                    continue
            else:
                rule_type = "General"

            full     = pair | item_fs
            full_sup = sup(full)
            if full_sup < min_support:
                continue

            conf   = full_sup / pair_sup
            prob_c = freq1.get(item_fs, sup(item_fs))
            lift   = conf / prob_c if prob_c > 0 else 0

            if conf < min_confidence or lift < min_lift:
                continue

            key = (tuple(sorted(pair)), sym_c)
            if key in seen:
                continue
            seen.add(key)

            ant_str   = " + ".join(sorted(pair))
            rule_dict = {
                "rule":       f"{ant_str} → {sym_c}",
                "type":       rule_type,
                "support":    round(full_sup, 3),
                "confidence": round(conf, 3),
                "lift":       round(lift, 3),
            }
            rule_dict["meaning"] = generate_meaning(rule_dict, dataset_type)
            results.append(rule_dict)

    results.sort(key=lambda x: -x["lift"])
    return results


# ─────────────────────────────────────────────────────────────────
# DOMAIN RULE VALIDATOR — SALES / REVENUE
# ─────────────────────────────────────────────────────────────────
def is_valid_sales_revenue_rule(ant_syms, cons_sym):
    ant_cols  = [col_of(s) for s in ant_syms]
    cons_col  = col_of(cons_sym)
    ant_types = [type_of(c) for c in ant_cols]
    cons_type = type_of(cons_col)
    cons_prod = product_of(cons_col)
    ant_prods = [product_of(c) for c in ant_cols]

    if all(t == "sales" for t in ant_types) and cons_type == "sales":
        if cons_prod not in ant_prods:
            return True, "Sales→Sales"

    if all(t == "sales" for t in ant_types) and cons_type == "revenue":
        if cons_prod in ant_prods:
            return True, "Sales→OwnRevenue"

    if set(ant_types) == {"sales", "revenue"}:
        sp = {product_of(c) for c in ant_cols if type_of(c) == "sales"}
        rp = {product_of(c) for c in ant_cols if type_of(c) == "revenue"}
        if sp & rp and cons_type == "revenue" and cons_prod not in rp:
            return True, "SalesRevPair→OtherRevenue"

    return False, None


# ─────────────────────────────────────────────────────────────────
# DATASET ANALYZERS
# ─────────────────────────────────────────────────────────────────
def analyze_financial(df):
    df = clean_indian_numbers(df)
    df = df.drop(columns=[c for c in df.columns
                           if pd.api.types.is_string_dtype(df[c])], errors="ignore")
    df = df.drop(columns=[c for c in df.columns
                           if "unnamed" in c.lower()], errors="ignore")
    if df.shape[1] < 2:
        return []

    cols_l = {c.lower(): c for c in df.columns}
    def find(*keywords):
        for kw in keywords:
            for cl, orig in cols_l.items():
                if kw in cl: return orig
        return None

    open_col  = find("open")
    high_col  = find("high")
    low_col   = find("low")
    close_col = find("clos")
    vol_col   = find("volume", "vol")

    df  = df.sort_index().reset_index(drop=True)
    eng = df.copy()

    if high_col and low_col:
        eng["price_spread"] = df[high_col] - df[low_col]
    if close_col and open_col:
        eng["intraday_change"]     = df[close_col] - df[open_col]
        eng["intraday_change_pct"] = (eng["intraday_change"] / df[open_col]) * 100
        eng["prev_close"]          = df[close_col].shift(1)
        eng["gap"]                 = df[open_col] - eng["prev_close"]
    if vol_col:
        eng["vol_ma5"]   = df[vol_col].rolling(5).mean().shift(1)
        eng["vol_ratio"] = df[vol_col] / eng["vol_ma5"]
    if close_col:
        eng["close_ma7"]  = df[close_col].rolling(7).mean().shift(1)
        eng["above_ma7"]  = (df[close_col] > eng["close_ma7"]).astype(float)
        eng["close_ma14"] = df[close_col].rolling(14).mean().shift(1)
        eng["above_ma14"] = (df[close_col] > eng["close_ma14"]).astype(float)
        eng["price_roc"]  = df[close_col].pct_change(1) * 100

    eng = eng.drop(columns=["prev_close", "vol_ma5", "close_ma7", "close_ma14"],
                   errors="ignore")
    eng = eng.dropna()
    if len(eng) < 30:
        return []

    col_means    = eng.mean()
    transactions = []
    for _, row in eng.iterrows():
        items = frozenset(
            f"{col}={'high' if row[col] > col_means[col] else 'low'}"
            for col in eng.columns if pd.notna(row[col])
        )
        transactions.append(items)

    return run_apriori(transactions, min_support=0.05, min_confidence=0.55,
                       min_lift=1.2, dataset_type="financial")


def analyze_sales_revenue(df):
    num_df = df.select_dtypes(include=np.number)
    num_df = num_df.drop(columns=[c for c in num_df.columns
                                   if "unnamed" in c.lower()], errors="ignore")
    col_means    = num_df.mean()
    transactions = []
    for _, row in num_df.iterrows():
        items = frozenset(
            f"{col}={'high' if row[col] > col_means[col] else 'low'}"
            for col in num_df.columns if pd.notna(row[col])
        )
        transactions.append(items)

    return run_apriori(transactions, min_support=0.05, min_confidence=0.5,
                       min_lift=1.05, rule_validator=is_valid_sales_revenue_rule,
                       dataset_type="sales_revenue")


def analyze_quantity_basket(df):
    num_df = df.select_dtypes(include=np.number)
    num_df = num_df.drop(columns=[c for c in num_df.columns
                                   if "unnamed" in c.lower()], errors="ignore")
    if num_df.shape[1] < 2:
        return []

    col_means    = num_df.mean()
    transactions = []
    for _, row in num_df.iterrows():
        items = frozenset(
            f"{col}={'high' if row[col] > col_means[col] else 'low'}"
            for col in num_df.columns if pd.notna(row[col])
        )
        transactions.append(items)

    return run_apriori(transactions, min_support=0.1, min_confidence=0.6,
                       min_lift=1.1, dataset_type="quantity_basket")


def analyze_market(df):
    transactions = []
    for _, row in df.iterrows():
        items = frozenset(
            str(val).strip()
            for val in row
            if pd.notna(val) and str(val).strip() != ""
        )
        if items:
            transactions.append(items)
    if not transactions:
        return []
    return run_apriori(transactions, min_support=0.05, min_confidence=0.5,
                       min_lift=1.1, dataset_type="market")


def analyze_numeric(df):
    df     = clean_indian_numbers(df)
    num_df = df.select_dtypes(include=np.number)
    num_df = num_df.drop(columns=[c for c in num_df.columns
                                   if "unnamed" in c.lower()], errors="ignore")
    if num_df.shape[1] < 2:
        return []

    col_means    = num_df.mean()
    transactions = []
    for _, row in num_df.iterrows():
        items = frozenset(
            f"{col}={'high' if row[col] > col_means[col] else 'low'}"
            for col in num_df.columns if pd.notna(row[col])
        )
        transactions.append(items)

    return run_apriori(transactions, min_support=0.1, min_confidence=0.6,
                       min_lift=1.1, dataset_type="general")


# ─────────────────────────────────────────────────────────────────
# MAIN UPLOAD ROUTE
# ─────────────────────────────────────────────────────────────────
@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"})

    file = request.files["file"]
    try:
        df = pd.read_csv(file)
    except Exception:
        return jsonify({"error": "Invalid CSV file"})

    if df.empty or df.shape[1] < 2:
        return jsonify({"type": "rules",
                        "data": "Dataset too small — need at least 2 columns"})

    df = clean_indian_numbers(df)

    if detect_financial_dataset(df):
        active_type = "financial"
        rules = analyze_financial(df)
    elif detect_sales_revenue_dataset(df):
        active_type = "sales_revenue"
        rules = analyze_sales_revenue(df)
    elif detect_quantity_basket(df):
        active_type = "quantity_basket"
        rules = analyze_quantity_basket(df)
    else:
        dtype = detect_dataset_type(df)
        if dtype == "market":
            active_type = "market"
            rules = analyze_market(df)
        else:
            active_type = "general"
            rules = analyze_numeric(df)

    if not rules:
        return jsonify({
            "type": "rules",
            "data": "No strong rules found — dataset may not have clear patterns"
        })

    suggestions = generate_suggestions(rules, active_type)
    return jsonify({"type": "rules", "data": rules, "suggestions": suggestions})


if __name__ == "__main__":
    app.run(debug=True)