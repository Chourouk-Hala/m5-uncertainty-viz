"""Step 3: calibration and point accuracy on the test window d_1914..d_1941.

Bands use inclusive bounds. With counts, a perfect model covers more than the nominal share, so each
coverage is compared with the model's own expected coverage.
"""
import numpy as np
import pandas as pd

from common import OUTPUTS, PROCESSED, SEED, TEST_START

BANDS = {"50%": (0.25, 0.75), "95%": (0.025, 0.975)}
N_PIT_BINS = 10


def load():
    samples = pd.read_parquet(OUTPUTS / "samples.parquet")
    quant = pd.read_parquet(OUTPUTS / "quantiles.parquet")
    disp = pd.read_csv(OUTPUTS / "dispersion.csv")
    return samples, quant, disp


def groups(disp: pd.DataFrame) -> dict[str, list[str]]:
    capped = disp.loc[disp["hit_clip"] != "no", "item_id"].tolist()
    return {"all": disp["item_id"].tolist(),
            "high-volume": disp.loc[disp["group"] == "high-volume", "item_id"].tolist(),
            "intermittent": disp.loc[disp["group"] == "intermittent", "item_id"].tolist(),
            "capped k (intermittent)": capped}


def daily_units(samples: pd.DataFrame, quant: pd.DataFrame):
    wide = samples.pivot_table(index=["item_id", "day"], columns="sample", values="demand").sort_index()
    actual = quant.set_index(["item_id", "day"])["actual"].reindex(wide.index)
    return wide.index.to_frame(index=False).rename(columns={"day": "unit"}), actual.to_numpy(), wide.to_numpy()


def weekly_units(samples: pd.DataFrame, quant: pd.DataFrame):
    week = lambda d: (d - TEST_START) // 7 + 1
    s = samples.assign(unit=week(samples["day"])).groupby(["item_id", "unit", "sample"])["demand"].sum()
    wide = s.unstack("sample").sort_index()
    actual = quant.assign(unit=week(quant["day"])).groupby(["item_id", "unit"])["actual"].sum().reindex(wide.index)
    return wide.index.to_frame(index=False), actual.to_numpy(), wide.to_numpy()


def coverage_flags(actual: np.ndarray, draws: np.ndarray) -> pd.DataFrame:
    out = {}
    for name, (lo_p, hi_p) in BANDS.items():
        lo = np.quantile(draws, lo_p, axis=1)
        hi = np.quantile(draws, hi_p, axis=1)
        out[f"covered_{name}"] = (actual >= lo) & (actual <= hi)
        out[f"expected_{name}"] = ((draws >= lo[:, None]) & (draws <= hi[:, None])).mean(axis=1)
        out[f"below_{name}"] = actual < lo
        out[f"above_{name}"] = actual > hi
    return pd.DataFrame(out)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return np.nan, np.nan
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def summarise(flags: pd.DataFrame, keys: pd.DataFrame, grp: dict[str, list[str]], scale: str) -> pd.DataFrame:
    rows = []
    f = pd.concat([keys, flags], axis=1)
    for gname, items in grp.items():
        g = f[f["item_id"].isin(items)]
        for band in BANDS:
            k, n = int(g[f"covered_{band}"].sum()), len(g)
            lo, hi = wilson(k, n)
            rows.append({"scale": scale, "group": gname, "band": band, "n": n, "items": len(items),
                         "coverage": k / n, "ci95_low": lo, "ci95_high": hi,
                         "model_expected": g[f"expected_{band}"].mean(),
                         "share_below": g[f"below_{band}"].mean(), "share_above": g[f"above_{band}"].mean()})
    return pd.DataFrame(rows)


def by_item(flags: pd.DataFrame, keys: pd.DataFrame, scale: str) -> pd.DataFrame:
    f = pd.concat([keys, flags], axis=1).groupby("item_id")
    out = pd.DataFrame({"n": f.size()})
    for band in BANDS:
        out[f"coverage_{band}"] = f[f"covered_{band}"].mean()
        out[f"expected_{band}"] = f[f"expected_{band}"].mean()
    return out.assign(scale=scale).reset_index()


def randomized_pit(actual: np.ndarray, draws: np.ndarray, seed: int = SEED) -> np.ndarray:
    # u = F(y-1) + V * (F(y) - F(y-1)), V ~ U(0,1)
    f_y = (draws <= actual[:, None]).mean(axis=1)
    f_ym1 = (draws <= actual[:, None] - 1).mean(axis=1)
    v = np.random.default_rng([seed, 3]).uniform(size=len(actual))
    return f_ym1 + v * (f_y - f_ym1)


def pit_table(pit: np.ndarray, keys: pd.DataFrame, grp: dict[str, list[str]]) -> pd.DataFrame:
    edges = np.linspace(0, 1, N_PIT_BINS + 1)
    rows = {}
    for gname, items in grp.items():
        mask = keys["item_id"].isin(items).to_numpy()
        counts, _ = np.histogram(pit[mask], bins=edges)
        rows[gname] = counts / mask.sum()
    t = pd.DataFrame(rows, index=[f"{a:.1f}-{b:.1f}" for a, b in zip(edges[:-1], edges[1:])])
    return t.rename_axis("pit_bin")


def point_accuracy(quant: pd.DataFrame, disp: pd.DataFrame) -> pd.DataFrame:
    hist = pd.read_parquet(PROCESSED / "ca1_long.parquet", columns=["item_id", "day", "sales", "first_sale_day"])
    hist = hist[hist["item_id"].isin(disp["item_id"]) & (hist["day"] < TEST_START)
                & (hist["day"] >= hist["first_sale_day"])].sort_values(["item_id", "day"])
    scale = (hist.groupby("item_id")["sales"].diff() ** 2).groupby(hist["item_id"]).mean()
    err = quant["mean_pred"] - quant["actual"]
    g = quant.assign(ae=err.abs(), se=err ** 2).groupby("item_id")
    out = pd.DataFrame({"mean_actual": g["actual"].mean(), "mean_pred": g["mean_pred"].mean(),
                        "MAE": g["ae"].mean(), "RMSSE": np.sqrt(g["se"].mean() / scale.reindex(g.size().index)),
                        "bias": g["mean_pred"].sum() / g["actual"].sum()})
    return out.join(disp.set_index("item_id")[["group", "k", "hit_clip"]]).reset_index()


def weekly_variance_ratio(disp: pd.DataFrame) -> pd.DataFrame:
    """mean(r^2 / V) per week on the k window, r = sum(actual - mu), V = sum(mu + mu^2/k).
    ~1 if independent days explain the weekly spread. Uncentred r also picks up bias; see ratio_centred."""
    from scipy.stats import chi2

    kw = pd.read_parquet(OUTPUTS / "k_window_predictions.parquet")
    hv = disp.loc[disp["group"] == "high-volume", ["item_id", "k"]]
    kw = kw.merge(hv, on="item_id")
    start = kw["day"].min()
    kw["week"] = (kw["day"] - start) // 7 + 1
    kw["resid"] = kw["sales"] - kw["pred"]
    kw["nb_var"] = kw["pred"] + kw["pred"] ** 2 / kw["k"]
    w = kw.groupby(["item_id", "week"]).agg(r=("resid", "sum"), V=("nb_var", "sum"), days=("day", "size"))
    assert (w["days"] == 7).all(), "k window must split into whole weeks"
    w = w.reset_index()
    w["z2"] = w["r"] ** 2 / w["V"]
    w["z2_centred"] = (w["r"] - w.groupby("item_id")["r"].transform("mean")) ** 2 / w["V"]

    def row(name: str, g: pd.DataFrame, n_items: int) -> dict:
        n = len(g)
        out = {"item_id": name, "weeks": n, "mean_weekly_resid": g["r"].mean(), "mean_model_sd": np.sqrt(g["V"]).mean()}
        for col, df_ in [("z2", n), ("z2_centred", n - n_items)]:
            s = g[col].sum()
            label = "ratio" if col == "z2" else "ratio_centred"
            out[label] = s / df_
            out[f"{label}_ci95_low"] = s / chi2.ppf(0.975, df_)
            out[f"{label}_ci95_high"] = s / chi2.ppf(0.025, df_)
        return out

    rows = [row(i, g, 1) for i, g in w.groupby("item_id")]
    rows.append(row("pooled (5 high-volume items)", w, w["item_id"].nunique()))
    return pd.DataFrame(rows)


def main() -> None:
    samples, quant, disp = load()
    grp = groups(disp)

    tables, items = [], []
    pit_daily = None
    for scale, unit_fn in [("daily", daily_units), ("7-day total", weekly_units)]:
        keys, actual, draws = unit_fn(samples, quant)
        flags = coverage_flags(actual, draws)
        tables.append(summarise(flags, keys, grp, scale))
        items.append(by_item(flags, keys, scale))
        if scale == "daily":
            pit_daily = pit_table(randomized_pit(actual, draws), keys, grp)

    calib = pd.concat(tables, ignore_index=True)
    calib.to_csv(OUTPUTS / "calibration.csv", index=False)
    per_item = pd.concat(items, ignore_index=True)
    per_item.to_csv(OUTPUTS / "coverage_by_item.csv", index=False)
    pit_daily.to_csv(OUTPUTS / "pit.csv")
    acc = point_accuracy(quant, disp)
    acc.to_csv(OUTPUTS / "point_accuracy.csv", index=False)

    pd.set_option("display.width", 200)
    print("Coverage on the test window d_1914..d_1941 (inclusive bounds; model_expected = the "
          "model's own probability of covering, given discreteness; ci95 = Wilson interval of the observed share):")
    print(calib.to_string(index=False, float_format="%.3f"))
    print("\nCoverage per item:")
    print(per_item.pivot(index="item_id", columns="scale",
                         values=["coverage_50%", "expected_50%", "coverage_95%", "expected_95%"])
          .to_string(float_format="%.2f"))
    print("\nRandomized PIT, daily values (share per bin; 0.10 each if calibrated):")
    print(pit_daily.to_string(float_format="%.3f"))
    print("\nPoint accuracy of the predicted mean (test window):")
    print(acc.to_string(index=False, float_format="%.3f"))
    overall = acc.groupby("group")[["MAE", "RMSSE"]].mean()
    print("\nMean over items:")
    print(overall.to_string(float_format="%.3f"))

    vr = weekly_variance_ratio(disp)
    vr.to_csv(OUTPUTS / "weekly_variance_ratio.csv", index=False)
    print("\nWeekly variance ratio, high-volume items, k window d_1858..d_1913 (8 non-overlapping weeks, fit A):")
    print(vr.to_string(index=False, float_format="%.2f"))


if __name__ == "__main__":
    main()
