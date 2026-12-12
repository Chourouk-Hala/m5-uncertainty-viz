"""Step 2: pick 10 items, fit LightGBM (Tweedie), estimate NB dispersion, draw 1000 sample paths.

Fit A (days < d_1830) gives the number of trees and, on d_1858..d_1913, the dispersion k.
Fit B (days < d_1914) forecasts the test window. Days are drawn independently given mu.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd

from common import (CATEGORICAL, ES_START, FEATURES, HORIZON, K_DAYS, K_START, OUTPUTS, PROCESSED, SEED,
                    TEST_START)

SELECTION_DAYS = 365
N_HIGH, N_INTERMITTENT = 5, 5
ZERO_SHARE_RANGE = (0.60, 0.85)
MAX_ZERO_RUN = 28             # longer zero runs look like stockouts
MAX_ZERO_RUN_HIGH = 3
MAX_PER_DEPT = 2

N_SAMPLES = 1000
QUANTILES = [0.025, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975]
SHRINK_M0 = 50                # weight on the item's own alpha: m / (m + 50)
N_VOLUME_GROUPS = 10
ALPHA_RANGE = (1e-3, 2.0)     # alpha = 1/k, so k in [0.5, 1000]
TARGET_PROBS = [0.20, 0.35, 0.50, 0.65, 0.80]
PROB_RANGE = (0.10, 0.90)

LGB_PARAMS = dict(objective="tweedie", tweedie_variance_power=1.1, metric="tweedie",
                  learning_rate=0.08, num_leaves=127,
                  min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
                  lambda_l2=0.1, seed=SEED, deterministic=True, force_row_wise=True, num_threads=8,
                  verbose=-1)
MAX_ROUNDS, EARLY_STOP = 1500, 50


def load() -> pd.DataFrame:
    df = pd.read_parquet(PROCESSED / "ca1_long.parquet")
    for c in CATEGORICAL:
        df[c] = df[c].astype("category")
    return df


def model_rows(df: pd.DataFrame) -> pd.DataFrame:
    lags = ["lag_28", "lag_35", "roll_mean_7", "roll_mean_28"]
    return df[(df["day"] >= df["first_sale_day"]) & df[lags].notna().all(axis=1)]


def longest_zero_run(sales: np.ndarray) -> int:
    best = run = 0
    for s in sales:
        run = run + 1 if s == 0 else 0
        best = max(best, run)
    return best


def item_stats(df: pd.DataFrame) -> pd.DataFrame:
    w = df[df["day"].between(TEST_START - SELECTION_DAYS, TEST_START - 1) & (df["day"] >= df["first_sale_day"])]
    g = w.sort_values("day").groupby("item_id", observed=True)
    return pd.DataFrame({
        "dept_id": g["dept_id"].first(),
        "n_days": g.size(),
        "mean_daily_sales": g["sales"].mean(),
        "zero_share": g["sales"].apply(lambda s: (s == 0).mean()),
        "longest_zero_run": g["sales"].apply(lambda s: longest_zero_run(s.to_numpy())),
    }).reset_index()


def select_items(stats: pd.DataFrame) -> pd.DataFrame:
    full = stats[stats["n_days"] == SELECTION_DAYS]            # on sale for the whole window
    high = full[full["longest_zero_run"] <= MAX_ZERO_RUN_HIGH].nlargest(N_HIGH, "mean_daily_sales") \
        .assign(group="high-volume")
    lo, hi = ZERO_SHARE_RANGE
    pool = full[full["zero_share"].between(lo, hi) & (full["longest_zero_run"] <= MAX_ZERO_RUN)]
    pool = pool.sort_values("mean_daily_sales", ascending=False)
    inter = pool.groupby("dept_id", observed=True).head(MAX_PER_DEPT).head(N_INTERMITTENT).assign(group="intermittent")
    return pd.concat([high, inter], ignore_index=True).astype({"item_id": str, "dept_id": str})


SELECTION_RULE = (
    f"Items on sale for all of the last {SELECTION_DAYS} training days (d_{TEST_START - SELECTION_DAYS}..d_{TEST_START - 1}). "
    f"High-volume: no zero run longer than {MAX_ZERO_RUN_HIGH} days (longer = stockout); the {N_HIGH} with the "
    f"highest mean daily sales. Intermittent: zero-sales share in "
    f"[{ZERO_SHARE_RANGE[0]}, {ZERO_SHARE_RANGE[1]}] and no zero run longer than {MAX_ZERO_RUN} days; "
    f"the {N_INTERMITTENT} with the highest mean daily sales, at most {MAX_PER_DEPT} per department."
)


def fit(train: pd.DataFrame, valid: pd.DataFrame | None, rounds: int) -> lgb.Booster:
    dtrain = lgb.Dataset(train[FEATURES], train["sales"], categorical_feature=CATEGORICAL, free_raw_data=False)
    if valid is None:
        return lgb.train(LGB_PARAMS, dtrain, num_boost_round=rounds)
    dvalid = lgb.Dataset(valid[FEATURES], valid["sales"], reference=dtrain)
    return lgb.train(LGB_PARAMS, dtrain, num_boost_round=rounds, valid_sets=[dvalid],
                     callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False), lgb.log_evaluation(100)])


def window(df: pd.DataFrame, start: int, days: int = HORIZON) -> pd.DataFrame:
    return df[df["day"].between(start, start + days - 1)]


def rmsse_scale(df: pd.DataFrame, before: int) -> pd.Series:
    h = df[(df["day"] < before) & (df["day"] >= df["first_sale_day"])].sort_values(["item_id", "day"])
    diff2 = h.groupby("item_id", observed=True)["sales"].diff() ** 2
    return diff2.groupby(h["item_id"], observed=True).mean()


def point_metrics(w: pd.DataFrame, scale: pd.Series) -> pd.DataFrame:
    err = w["pred"] - w["sales"]
    g = pd.DataFrame({"item_id": w["item_id"], "ae": err.abs(), "se": err ** 2,
                      "pred": w["pred"], "sales": w["sales"]}).groupby("item_id", observed=True)
    m = pd.DataFrame({"mean_actual": g["sales"].mean(), "mean_pred": g["pred"].mean(),
                      "MAE": g["ae"].mean(), "RMSE": np.sqrt(g["se"].mean())})
    m["RMSSE"] = np.sqrt(g["se"].mean() / scale.reindex(m.index))
    m["bias"] = g["pred"].sum() / g["sales"].sum()
    return m


def mom_alpha(y: np.ndarray, mu: np.ndarray) -> float:
    # var = mu + alpha * mu^2; <= 0 means no overdispersion
    return float(np.sum((y - mu) ** 2 - mu) / np.sum(mu ** 2))


def dispersion(val: pd.DataFrame, selected: pd.DataFrame) -> pd.DataFrame:
    val = val.assign(item_id=val["item_id"].astype(str))
    per_item = val.groupby("item_id").apply(
        lambda g: pd.Series({"dept_id": str(g["dept_id"].iloc[0]), "mean_pred": g["pred"].mean(),
                             "m": g["pred"].sum(),
                             "alpha_raw": mom_alpha(g["sales"].to_numpy(float), g["pred"].to_numpy())}),
        include_groups=False).astype({"mean_pred": float, "m": float, "alpha_raw": float})
    # pool: one MoM alpha per volume decile from all its residuals (not a median of item alphas)
    per_item["volume_decile"] = pd.qcut(per_item["mean_pred"].rank(method="first"), N_VOLUME_GROUPS,
                                        labels=range(1, N_VOLUME_GROUPS + 1)).astype(int)
    v = val.merge(per_item["volume_decile"], left_on="item_id", right_index=True)
    pool = v.groupby("volume_decile").apply(
        lambda g: mom_alpha(g["sales"].to_numpy(float), g["pred"].to_numpy()), include_groups=False)
    d = per_item.loc[selected["item_id"].astype(str)].copy()
    d["alpha_pool"] = d["volume_decile"].map(pool).astype(float)
    d["weight"] = d["m"] / (d["m"] + SHRINK_M0)
    shrunk = d["weight"] * d["alpha_raw"].clip(lower=0) + (1 - d["weight"]) * d["alpha_pool"].clip(lower=0)
    d["alpha"] = shrunk.clip(*ALPHA_RANGE)
    d["alpha_uncapped"] = shrunk
    d["k_uncapped"] = np.where(shrunk > 0, 1 / shrunk, np.inf)
    d["hit_clip"] = np.select([shrunk < ALPHA_RANGE[0], shrunk > ALPHA_RANGE[1]],
                              ["near-Poisson floor (k=1000)", "overdispersion cap (k=0.5)"], "no")
    d["k_raw"] = np.where(d["alpha_raw"] > 0, 1 / d["alpha_raw"], np.inf)
    d["k_pool"] = np.where(d["alpha_pool"] > 0, 1 / d["alpha_pool"], np.inf)
    d["k"] = 1 / d["alpha"]
    pool_table = per_item.groupby("volume_decile").agg(items=("m", "size"), min_mean_pred=("mean_pred", "min"),
                                                       max_mean_pred=("mean_pred", "max"))
    pool_table["alpha_pool"] = pool
    pool_table["k_pool"] = np.where(pool > 0, 1 / pool, np.inf)
    return d.rename_axis("item_id").reset_index(), pool_table


def draw_item(mu: np.ndarray, k: float, item_index: int) -> np.ndarray:
    # own stream per item, so adding or reordering items elsewhere doesn't change its draws
    rng = np.random.default_rng([SEED, item_index])
    return rng.negative_binomial(k, k / (k + mu), size=(N_SAMPLES, len(mu)))


def draw_samples(test: pd.DataFrame, disp: pd.DataFrame) -> pd.DataFrame:
    out = []
    for i, row in enumerate(disp.itertuples()):
        t = test[test["item_id"] == row.item_id].sort_values("day")
        draws = draw_item(t["pred"].to_numpy(), row.k, i)
        out.append(pd.DataFrame({"item_id": row.item_id, "sample": np.repeat(np.arange(N_SAMPLES), len(t)),
                                 "day": np.tile(t["day"].to_numpy(), N_SAMPLES),
                                 "date": np.tile(t["date"].to_numpy(), N_SAMPLES),
                                 "demand": draws.ravel()}))
    return pd.concat(out, ignore_index=True)


def quantile_table(samples: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    q = samples.groupby(["item_id", "day"])["demand"].quantile(QUANTILES).unstack()
    q.columns = [f"q{round(p * 1000):03d}" for p in QUANTILES]
    base = test.set_index(["item_id", "day"])[["date", "sales", "pred"]].rename(
        columns={"sales": "actual", "pred": "mean_pred"})
    return base.join(q, how="inner").reset_index()


def stock_levels(samples: pd.DataFrame, selected: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for i, item in enumerate(selected.itertuples()):
        s_item = samples[samples["item_id"] == item.item_id]
        for week in range(4):
            days = range(TEST_START + 7 * week, TEST_START + 7 * week + 7)
            totals = s_item[s_item["day"].isin(days)].groupby("sample")["demand"].sum().to_numpy()
            step = 5 if item.group == "high-volume" else 1
            target = TARGET_PROBS[(i + week) % len(TARGET_PROBS)]
            cands = np.arange(0, totals.max() + step, step)
            probs = np.array([(totals > s).mean() for s in cands])
            ok = (probs >= PROB_RANGE[0]) & (probs <= PROB_RANGE[1])
            best = np.argmin(np.where(ok, np.abs(probs - target), np.inf)) if ok.any() else None
            rows.append({"item_id": item.item_id, "group": item.group, "week": week + 1,
                         "first_day": days[0], "last_day": days[-1], "target_prob": target,
                         "stock_level": int(cands[best]) if best is not None else None,
                         "true_prob": float(probs[best]) if best is not None else None,
                         "rule": STOCK_RULE})
    return pd.DataFrame(rows)


def k_sensitivity(test: pd.DataFrame, disp: pd.DataFrame, stock: pd.DataFrame) -> pd.DataFrame:
    # capped items only; same stream as draw_samples, so only k differs
    rows = []
    for i, row in enumerate(disp.itertuples()):
        if row.hit_clip == "no":
            continue
        t = test[test["item_id"] == row.item_id].sort_values("day")
        mu, days = t["pred"].to_numpy(), t["day"].to_numpy()
        capped, uncapped = draw_item(mu, row.k, i), draw_item(mu, row.k_uncapped, i)
        for s in stock[stock["item_id"] == row.item_id].itertuples():
            cols = (days >= s.first_day) & (days <= s.last_day)
            p_cap = (capped[:, cols].sum(axis=1) > s.stock_level).mean()
            p_unc = (uncapped[:, cols].sum(axis=1) > s.stock_level).mean()
            rows.append({"item_id": row.item_id, "week": s.week, "stock_level": s.stock_level,
                         "k_capped": row.k, "k_uncapped": row.k_uncapped,
                         "p_capped": p_cap, "p_uncapped": p_unc, "change": p_unc - p_cap})
    return pd.DataFrame(rows)


SPIKE_UNITS = 10


def spike_days(df: pd.DataFrame, val: pd.DataFrame, items: list[str]) -> pd.DataFrame:
    w = df[df["item_id"].astype(str).isin(items) & df["day"].between(TEST_START - SELECTION_DAYS, TEST_START - 1)
           & (df["sales"] >= SPIKE_UNITS)].copy()
    w["item_id"] = w["item_id"].astype(str)
    pred = val.assign(item_id=val["item_id"].astype(str)).set_index(["item_id", "day"])["pred"]
    w["in_k_window"] = w["day"] >= K_START
    w["pred_fit_a"] = [pred.get((i, d), np.nan) for i, d in zip(w["item_id"], w["day"])]
    return w[["item_id", "day", "date", "sales", "event_name_1", "snap_CA", "in_k_window", "pred_fit_a"]] \
        .sort_values(["item_id", "day"]).reset_index(drop=True)


STOCK_RULE = ("s = whole number (multiple of 5 for high-volume items) with P(7-day total > s) in [0.1, 0.9], "
              "closest to a target cycling 0.20/0.35/0.50/0.65/0.80 by item and week; P from the 1000 sample paths")


def main() -> None:
    OUTPUTS.mkdir(exist_ok=True)
    df = load()
    rows = model_rows(df)

    stats = item_stats(df)
    selected = select_items(stats)
    print("Selection rule:", SELECTION_RULE)
    print(selected.to_string(index=False, float_format="%.3f"))
    selected.assign(rule=SELECTION_RULE).to_csv(OUTPUTS / "selected_items.csv", index=False)
    sel_ids = set(selected["item_id"])

    es_end, k_end = K_START - 1, K_START + K_DAYS - 1
    print(f"\nFit A: train d_<{ES_START} ({(rows['day'] < ES_START).sum():,} rows), early stopping on "
          f"d_{ES_START}..d_{es_end}, metrics and k on d_{K_START}..d_{k_end}")
    print(f"learning rate {LGB_PARAMS['learning_rate']}, early-stopping metric: {LGB_PARAMS['metric']} deviance "
          f"(variance power {LGB_PARAMS['tweedie_variance_power']}), patience {EARLY_STOP} rounds, max {MAX_ROUNDS}")
    train_a, es_val = rows[rows["day"] < ES_START], window(rows, ES_START).copy()
    model_a = fit(train_a, es_val, MAX_ROUNDS)
    n_trees = model_a.best_iteration
    print(f"best iteration: {n_trees} (tweedie deviance on the early-stopping window: "
          f"{model_a.best_score['valid_0']['tweedie']:.4f})")
    val = window(rows, K_START, K_DAYS).copy()
    val["pred"] = model_a.predict(val[FEATURES], num_iteration=n_trees)

    metrics = point_metrics(val, rmsse_scale(df, ES_START))
    overall = pd.DataFrame([{**metrics[["MAE", "RMSE", "RMSSE"]].mean().to_dict(),
                             "mean_actual": val["sales"].mean(), "mean_pred": val["pred"].mean(),
                             "bias": val["pred"].sum() / val["sales"].sum()}],
                           index=[f"ALL {metrics.shape[0]} items (mean)"])
    metrics.index = metrics.index.astype(str)
    sel_metrics = metrics.loc[selected["item_id"]]
    val_table = pd.concat([sel_metrics, overall])
    print(f"\nValidation metrics on d_{K_START}..d_{k_end} (out of sample, fit A, not used for early stopping):")
    print(val_table.to_string(float_format="%.3f"))
    val_table.rename_axis("item_id").to_csv(OUTPUTS / "validation_metrics.csv")

    disp, pool_table = dispersion(val, selected)
    print("\nVolume-decile pools (all CA_1 items):")
    print(pool_table.to_string(float_format="%.3f"))
    pool_table.to_csv(OUTPUTS / "dispersion_pools.csv")
    print(f"\nDispersion (alpha = 1/k; pool = one method-of-moments alpha per decile of mean predicted sales; "
          f"weight on item = m/(m+{SHRINK_M0}), m = expected units in the {K_DAYS}-day window; "
          f"alpha clipped to {ALPHA_RANGE}):")
    print(disp[["item_id", "volume_decile", "m", "alpha_raw", "k_raw", "alpha_pool", "k_pool", "weight", "k",
                "hit_clip"]].to_string(index=False, float_format="%.3f"))
    disp = disp.merge(selected[["item_id", "group"]], on="item_id")
    disp.to_csv(OUTPUTS / "dispersion.csv", index=False)
    kw = val[val["item_id"].isin(sel_ids)][["item_id", "day", "date", "sales", "pred"]]
    kw.astype({"item_id": str}).to_parquet(OUTPUTS / "k_window_predictions.parquet", index=False)

    print(f"\nFit B: train d_<{TEST_START} with {n_trees} trees, predict d_{TEST_START}..d_{TEST_START + HORIZON - 1}")
    model_b = fit(rows[rows["day"] < TEST_START], None, n_trees)
    test = window(rows, TEST_START)
    test = test[test["item_id"].isin(sel_ids)].copy()
    test["pred"] = model_b.predict(test[FEATURES])
    test["item_id"] = test["item_id"].astype(str)

    samples = draw_samples(test, disp)
    samples.to_parquet(OUTPUTS / "samples.parquet", index=False)
    quantile_table(samples, test).to_parquet(OUTPUTS / "quantiles.parquet", index=False)

    check = sanity(samples, test, disp)
    print("\nSample check over the 28 test days (mean of daily values):")
    print(check.to_string(index=False, float_format="%.3f"))

    stock = stock_levels(samples, selected)
    stock.to_csv(OUTPUTS / "stock_levels.csv", index=False)
    print("\nStock levels (rule in stock_levels.csv):")
    print(stock.drop(columns="rule").to_string(index=False, float_format="%.3f"))

    capped = disp.loc[disp["hit_clip"] != "no", "item_id"].tolist()
    print(f"\nItems on a clip limit (pre-specified rule, kept): {capped or 'none'}")
    sens = k_sensitivity(test, disp, stock)
    sens.to_csv(OUTPUTS / "k_sensitivity.csv", index=False)
    print("k sensitivity: P(7-day demand > stock level) with capped vs uncapped shrunk k:")
    print(sens.to_string(index=False, float_format="%.3f"))

    spikes = spike_days(df, val, capped)
    spikes.to_csv(OUTPUTS / "spike_days.csv", index=False)
    print(f"\nSpike days (sales >= {SPIKE_UNITS}) of the capped items, last {SELECTION_DAYS} training days "
          f"(in_k_window: d_{K_START}..d_{k_end}; pred_fit_a: fit A's predicted mean that day):")
    print(spikes.to_string(index=False, float_format="%.2f"))


def sanity(samples: pd.DataFrame, test: pd.DataFrame, disp: pd.DataFrame) -> pd.DataFrame:
    s = samples.groupby(["item_id", "day"])["demand"].agg(["mean", "var"]).reset_index()
    s = s.merge(test[["item_id", "day", "pred"]], on=["item_id", "day"]).merge(disp[["item_id", "k"]], on="item_id")
    s["nb_var"] = s["pred"] + s["pred"] ** 2 / s["k"]
    g = s.groupby("item_id")
    return pd.DataFrame({"pred_mean": g["pred"].mean(), "sample_mean": g["mean"].mean(),
                         "ratio": g["mean"].mean() / g["pred"].mean(),
                         "nb_var": g["nb_var"].mean(), "sample_var": g["var"].mean()}).reset_index()


if __name__ == "__main__":
    main()
