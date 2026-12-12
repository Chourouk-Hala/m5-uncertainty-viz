"""Step 4: fan chart, quantile dotplot and HOPs for each item-week, plus the docs/ gallery.

python src/04_charts.py [--examples] [--no-gif]
"""
import argparse
import io
import json
import shutil

import altair as alt
import kaleido
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from PIL import Image

from common import FIGURES, OUTPUTS, ROOT, TEST_START

# Okabe-Ito
BLUE, BAND_95, BAND_80, BAND_50, MEDIAN = "#0072B2", "#d6e6f4", "#a6c8e6", "#5b9bd0", "#08306b"
STOCK, ACTUAL = "#D55E00", "#000000"
FONT = "Helvetica, Arial, sans-serif"

N_DOTS = 20
N_FRAMES, FRAME_MS = 50, 400
WIDTH, HEIGHT = 520, 300


def load():
    samples = pd.read_parquet(OUTPUTS / "samples.parquet")
    samples["week"] = (samples["day"] - TEST_START) // 7 + 1
    quant = pd.read_parquet(OUTPUTS / "quantiles.parquet")
    quant["week"] = (quant["day"] - TEST_START) // 7 + 1
    stock = pd.read_csv(OUTPUTS / "stock_levels.csv")
    return samples, quant, stock


def cumulative_paths(samples: pd.DataFrame, item: str, week: int) -> pd.DataFrame:
    s = samples[(samples["item_id"] == item) & (samples["week"] == week)].sort_values(["sample", "day"]).copy()
    s["cum"] = s.groupby("sample")["demand"].cumsum()
    return s


def actual_path(quant: pd.DataFrame, item: str, week: int) -> pd.DataFrame:
    a = quant[(quant["item_id"] == item) & (quant["week"] == week)].sort_values("day").copy()
    a["cum"] = a["actual"].cumsum()
    return a


def week_label(paths: pd.DataFrame) -> str:
    d = pd.to_datetime(paths["date"])
    return f"{d.min():%a %d %b} – {d.max():%a %d %b %Y}"


def day_labels(dates: pd.Series) -> list[str]:
    return [f"{d:%a}|{d:%d %b}" for d in pd.to_datetime(dates)]


def is_high_volume(stock_row) -> bool:
    return stock_row.group == "high-volume"


MISS_RULE = ("miss: per group, the item-week whose actual 7-day total is farthest outside the 50% band "
             "of the sampled 7-day totals, distance in band widths")
TYPICAL_RULE = ("typical: per group, the item-week whose actual 7-day total is closest to the median of the "
                "sampled 7-day totals, measured by its mid-rank percentile among the 1000 totals (closest to 50%)")


def example_item_weeks(samples: pd.DataFrame, quant: pd.DataFrame, stock: pd.DataFrame) -> pd.DataFrame:
    tot = samples.groupby(["item_id", "week", "sample"])["demand"].sum().unstack()
    act = quant.groupby(["item_id", "week"])["actual"].sum().reindex(tot.index)
    lo, med, hi = (tot.quantile(p, axis=1) for p in (0.25, 0.50, 0.75))
    below = tot.lt(act, axis=0).mean(axis=1)
    equal = tot.eq(act, axis=0).mean(axis=1)
    d = pd.DataFrame({"lo": lo, "median": med, "hi": hi, "actual": act,
                      "distance": np.maximum(lo - act, act - hi) / (hi - lo),
                      "percentile": below + equal / 2}).reset_index()
    d = stock[["item_id", "week", "group"]].merge(d, on=["item_id", "week"])      # ties: stock order
    miss = d[d["distance"] > 0].sort_values("distance", ascending=False, kind="stable").groupby("group").head(1)
    typ = d.assign(gap=(d["percentile"] - 0.5).abs()).sort_values("gap", kind="stable").groupby("group").head(1)
    out = pd.concat([miss.assign(kind="miss", rule=MISS_RULE), typ.drop(columns="gap").assign(kind="typical", rule=TYPICAL_RULE)])
    return out.sort_values(["group", "kind"]).reset_index(drop=True)


def base_config(chart: alt.Chart) -> alt.Chart:
    return (chart.configure_view(stroke=None)
                 .configure_axis(labelFont=FONT, titleFont=FONT, labelFontSize=11, titleFontSize=12,
                                 grid=False, domainColor="#888", tickColor="#888")
                 .configure_title(font=FONT, fontSize=14, subtitleFontSize=11, anchor="start",
                                  subtitleColor="#444")
                 .configure_legend(labelFont=FONT, titleFont=FONT))


def titles(item: str, stock_row, paths: pd.DataFrame, chart_name: str, subtitle_extra: list[str]):
    return alt.TitleParams(
        f"{item}: will demand over 7 days exceed {stock_row.stock_level} units?",
        subtitle=[f"{chart_name}. Week {stock_row.week}: {week_label(paths)}."] + subtitle_extra)


def fan_chart(paths: pd.DataFrame, actual: pd.DataFrame | None, stock_row, item: str) -> alt.Chart:
    by_day = paths.groupby(["day", "date"])["cum"]
    q = by_day.quantile([0.025, 0.10, 0.25, 0.50, 0.75, 0.90, 0.975]).unstack().reset_index()
    q.columns = ["day", "date", "q025", "q100", "q250", "q500", "q750", "q900", "q975"]
    q["dlabel"] = day_labels(q["date"])
    q = q.drop(columns="date")                     # vl-convert can't serialise dates
    order = q["dlabel"].tolist()
    x = alt.X("dlabel:O", title=None, sort=order, scale=alt.Scale(type="point", padding=0.15),
              axis=alt.Axis(labelAngle=0, labelExpr="split(datum.label, '|')", labelLineHeight=13))
    y_title = "Cumulative demand since start of week (units)"
    base = alt.Chart(q)
    bands = [base.mark_area(color=c, opacity=1).encode(x=x, y=alt.Y(f"{lo}:Q", title=y_title), y2=f"{hi}:Q")
             for c, lo, hi in [(BAND_95, "q025", "q975"), (BAND_80, "q100", "q900"), (BAND_50, "q250", "q750")]]
    median = base.mark_line(color=MEDIAN, strokeWidth=2).encode(x=x, y="q500:Q")
    rule = alt.Chart(pd.DataFrame({"s": [stock_row.stock_level]})).mark_rule(
        color=STOCK, strokeDash=[6, 4], strokeWidth=2).encode(y="s:Q")
    rule_label = alt.Chart(pd.DataFrame({"s": [stock_row.stock_level], "dlabel": [order[0]],
                                         "t": [f"stock level {stock_row.stock_level}"]})).mark_text(
        color=STOCK, align="left", dy=-7, fontSize=11, font=FONT).encode(x=x, y="s:Q", text="t:N")
    layers = bands + [median, rule, rule_label]
    extra = ["Bands: 50%, 80% and 95% of sample paths (darkest = 50%). Line: median."]
    if actual is not None:
        a = actual.assign(dlabel=day_labels(actual["date"]))[["dlabel", "cum"]]
        layers.append(alt.Chart(a).mark_line(color=ACTUAL, strokeWidth=2, point=alt.OverlayMarkDef(
            color=ACTUAL, size=30)).encode(x=x, y="cum:Q"))
        end = a.tail(1).assign(t=lambda d: [f"actual {int(v)}" for v in d["cum"]])
        layers.append(alt.Chart(end).mark_text(color=ACTUAL, align="right", dx=-6, dy=-10, fontSize=11,
                                               font=FONT, fontWeight="bold").encode(x=x, y="cum:Q", text="t:N"))
        extra.append("Black: actual cumulative demand.")
    chart = alt.layer(*layers).properties(width=WIDTH, height=HEIGHT,
                                          title=titles(item, stock_row, paths, "Fan chart", extra))
    return base_config(chart)


DAILY_WIDTH = 700


def daily_fan_chart(quant: pd.DataFrame, item: str, group: str) -> alt.Chart:
    q = quant[quant["item_id"] == item].sort_values("day").copy()
    q["dlabel"] = day_labels(q["date"])
    q["week"] = (q["day"] - TEST_START) // 7 + 1
    q = q.drop(columns="date")
    order = q["dlabel"].tolist()
    mondays = [lab for lab in order if lab.startswith("Mon")]
    step = DAILY_WIDTH / len(order)
    x = alt.X("dlabel:O", title=None, sort=order, scale=alt.Scale(type="point", padding=0.5),
              axis=alt.Axis(values=mondays, labelAngle=0, labelExpr="split(datum.label, '|')", labelLineHeight=13))
    base = alt.Chart(q)
    y_title = "Daily demand (units)"
    bands = [base.mark_area(color=c).encode(x=x, y=alt.Y(f"{lo}:Q", title=y_title), y2=f"{hi}:Q")
             for c, lo, hi in [(BAND_95, "q025", "q975"), (BAND_80, "q100", "q900"), (BAND_50, "q250", "q750")]]
    median = base.mark_line(color=MEDIAN, strokeWidth=1.5).encode(x=x, y="q500:Q")
    actual = base.mark_circle(color=ACTUAL, size=28, opacity=1).encode(x=x, y="actual:Q")
    weeks = pd.DataFrame({"dlabel": mondays, "t": [f"week {i}" for i in range(1, len(mondays) + 1)]})
    seps = alt.Chart(weeks.iloc[1:]).mark_rule(color="#999", strokeDash=[2, 3], xOffset=-step / 2).encode(x=x)
    wk_text = alt.Chart(weeks).mark_text(color="#555", align="left", baseline="top", dx=-step / 2 + 4, fontSize=11,
                                         font=FONT).encode(x=x, y=alt.value(2), text="t:N")
    d = pd.to_datetime(quant.loc[quant["item_id"] == item, "date"])
    title = alt.TitleParams(
        f"{item} ({group}): daily forecast and actual sales, {d.min():%d %b} – {d.max():%d %b %Y}",
        subtitle=["Bands: 50%, 80% and 95% of the sample paths for each day (darkest = 50%). Line: median. "
                  "Black dots: actual daily sales.",
                  "Shown for context only; the comparison uses the 7-day totals."])
    chart = alt.layer(*bands, median, seps, wk_text, actual).properties(width=DAILY_WIDTH, height=HEIGHT, title=title)
    return base_config(chart)


def dot_quantiles(totals: np.ndarray) -> np.ndarray:
    p = (np.arange(1, N_DOTS + 1) - 0.5) / N_DOTS
    return np.quantile(totals, p, method="inverted_cdf")


def stack_dots(values: np.ndarray, stock_level: int, width: int) -> pd.DataFrame:
    # edge at stock + 0.5, so no bin straddles the stock line
    edge0 = stock_level + 0.5
    bin_idx = np.floor((values - edge0) / width).astype(int)
    centre = edge0 + (bin_idx + 0.5) * width
    df = pd.DataFrame({"value": values, "x": centre}).sort_values("value")
    df["stack"] = df.groupby("x").cumcount() + 1
    return df


def dotplot(totals: np.ndarray, actual_total: float | None, stock_row, item: str, paths: pd.DataFrame) -> alt.Chart:
    width = 5 if is_high_volume(stock_row) else 1
    values = dot_quantiles(totals)
    dots = stack_dots(values, stock_row.stock_level, width)
    edge = stock_row.stock_level + 0.5
    assert (dots["x"] > edge).sum() == (values > stock_row.stock_level).sum(), \
        f"{item} week {stock_row.week}: dots right of the stock line do not match quantiles above the stock level"
    assert not ((dots["x"] - width / 2 < edge) & (dots["x"] + width / 2 > edge)).any(), "a bin straddles the stock line"
    lo = min(dots["x"].min(), stock_row.stock_level) - 2 * width
    hi = max(dots["x"].max(), stock_row.stock_level, actual_total if actual_total is not None else -np.inf) + 2 * width
    n_bins = (hi - lo) / width
    dot_px = max(6, min(22, 0.85 * WIDTH / n_bins))
    max_stack = int(dots["stack"].max())
    height = int(max(120, (max_stack + 2) * dot_px * 1.1))
    x = alt.X("x:Q", title="Total demand over the 7 days (units)", scale=alt.Scale(domain=[lo, hi], nice=False))
    y_scale = alt.Scale(domain=[0, max_stack + 1.5])
    y = alt.Y("stack:Q", axis=None, scale=y_scale)
    layers = [alt.Chart(dots).mark_circle(color=BLUE, opacity=1, size=dot_px ** 2 * 0.785).encode(x=x, y=y)]
    layers.append(alt.Chart(pd.DataFrame({"x": [edge]})).mark_rule(color=STOCK, strokeDash=[6, 4], strokeWidth=2)
                  .encode(x="x:Q"))
    layers.append(alt.Chart(pd.DataFrame({"x": [edge], "y": [max_stack + 1.2],
                                          "t": [f"stock level {stock_row.stock_level}"]}))
                  .mark_text(color=STOCK, align="left", dx=5, fontSize=11, font=FONT).encode(x="x:Q", y=alt.Y("y:Q", scale=y_scale, axis=None), text="t:N"))
    extra = ["Each dot is a 5% chance (20 dots). Dots right of the dashed line: demand above the stock level."]
    if actual_total is not None:
        a = pd.DataFrame({"x": [actual_total], "y0": [0], "y1": [max_stack + 0.6], "t": [f"actual {int(actual_total)}"]})
        layers.append(alt.Chart(a).mark_rule(color=ACTUAL, strokeWidth=2).encode(x="x:Q", y=alt.Y("y0:Q", scale=y_scale, axis=None), y2="y1:Q"))
        layers.append(alt.Chart(a).mark_text(color=ACTUAL, align="center", dy=-8, fontSize=11, font=FONT,
                                             fontWeight="bold").encode(x="x:Q", y=alt.Y("y1:Q", scale=y_scale, axis=None), text="t:N"))
        extra.append("Black line: actual 7-day total.")
    chart = alt.layer(*layers).properties(width=WIDTH, height=height,
                                          title=titles(item, stock_row, paths, "Quantile dotplot", extra))
    return base_config(chart)


def hops_figure(paths: pd.DataFrame, actual: pd.DataFrame | None, stock_row, item: str) -> go.Figure:
    shown = paths[paths["sample"] < N_FRAMES]
    dates = pd.to_datetime(shown["date"].drop_duplicates().sort_values()).to_list()
    y_max = max(shown["cum"].max(), stock_row.stock_level, actual["cum"].max() if actual is not None else 0) * 1.08

    def path_trace(sample: int) -> go.Scatter:
        p = shown[shown["sample"] == sample]
        return go.Scatter(x=dates, y=p["cum"].to_list(), mode="lines+markers", name="one possible week",
                          line=dict(color=BLUE, width=3), marker=dict(size=7, color=BLUE))

    static = [go.Scatter(x=[dates[0], dates[-1]], y=[stock_row.stock_level] * 2, mode="lines",
                         name=f"stock level {stock_row.stock_level}", line=dict(color=STOCK, width=2, dash="dash"))]
    if actual is not None:
        static.append(go.Scatter(x=dates, y=actual["cum"].to_list(), mode="lines+markers", name="actual",
                                 line=dict(color=ACTUAL, width=2), marker=dict(size=6, color=ACTUAL)))
    n_static = len(static)
    fig = go.Figure(data=static + [path_trace(0)],
                    frames=[go.Frame(data=[path_trace(i)], traces=[n_static], name=str(i),
                                     layout=dict(annotations=[frame_note(i)])) for i in range(N_FRAMES)])
    title = (f"<b>{item}: will demand over 7 days exceed {stock_row.stock_level} units?</b>"
             f"<br><span style='font-size:11px;color:#444'>Hypothetical outcome plot. Week {stock_row.week}: "
             f"{week_label(paths)}.<br>Each frame is one possible week: cumulative demand from one sample path."
             "</span>")
    fig.update_layout(
        title=dict(text=title, x=0.02, xanchor="left", y=0.97, yanchor="top", font=dict(size=14)),
        font=dict(family=FONT, size=12, color="#222"), plot_bgcolor="white", paper_bgcolor="white",
        width=WIDTH + 140, height=HEIGHT + 190, margin=dict(t=110, b=110, l=80, r=40),
        xaxis=dict(tickvals=dates, ticktext=[f"{d:%a}<br>{d:%d %b}" for d in dates], showgrid=False,
                   linecolor="#888", ticks="outside", tickcolor="#888"),
        yaxis=dict(title="Cumulative demand since start of week (units)", range=[0, y_max], fixedrange=True,
                   showgrid=False, linecolor="#888", ticks="outside", tickcolor="#888"),
        legend=dict(orientation="h", y=-0.22, x=0, yanchor="top"), annotations=[frame_note(0)],
        updatemenus=[dict(type="buttons", direction="left", showactive=False, x=1.0, y=-0.22,
                          xanchor="right", yanchor="top", buttons=[
            dict(label="Play", method="animate",
                 args=[None, dict(frame=dict(duration=FRAME_MS, redraw=False), transition=dict(duration=0),
                                  fromcurrent=True, mode="immediate")]),
            dict(label="Pause", method="animate",
                 args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")])])])
    return fig


def frame_note(i: int) -> dict:
    return dict(text=f"outcome {i + 1} of {N_FRAMES}", xref="paper", yref="paper", x=1.0, y=1.02,
                xanchor="right", showarrow=False, font=dict(size=11, color="#444"))


LOOP_JS = """
var gd = document.getElementById('{plot_id}');
function loop() {
  Plotly.animate(gd, null, {frame: {duration: %d, redraw: false}, transition: {duration: 0}, mode: 'immediate'})
    .then(function () { Plotly.animate(gd, ['0'], {frame: {duration: 0}, mode: 'immediate'}).then(loop); });
}
loop();
""" % FRAME_MS


def hops_gif(fig: go.Figure, out_path) -> None:
    images = []
    n_static = len(fig.data) - 1
    for fr in fig.frames:
        f = go.Figure(data=list(fig.data[:n_static]) + list(fr.data), layout=fig.layout)
        f.layout.updatemenus = ()
        f.update_layout(annotations=fr.layout.annotations)
        images.append(Image.open(io.BytesIO(f.to_image(format="png", scale=1.5))).convert("RGB"))
    images[0].save(out_path, save_all=True, append_images=images[1:], duration=FRAME_MS, loop=0, optimize=True)


def render(item: str, week: int, samples, quant, stock, gif: bool) -> dict:
    stock_row = stock[(stock["item_id"] == item) & (stock["week"] == week)].iloc[0]
    paths = cumulative_paths(samples, item, week)
    actual = actual_path(quant, item, week)
    totals = paths.groupby("sample")["demand"].sum().to_numpy()
    actual_total = float(actual["actual"].sum())
    stem = f"{item}_w{week}"
    written = []
    FIGURES.mkdir(parents=True, exist_ok=True)
    fan = fan_chart(paths, actual, stock_row, item)
    dots = dotplot(totals, actual_total, stock_row, item, paths)
    hops = hops_figure(paths, actual, stock_row, item)
    for name, chart in [("fan", fan), ("dotplot", dots)]:
        chart.save(str(FIGURES / f"{stem}_{name}.png"), scale_factor=2)
        chart.save(str(FIGURES / f"{stem}_{name}.html"))
        written += [FIGURES / f"{stem}_{name}.png"]
    hops.write_html(str(FIGURES / f"{stem}_hops.html"), include_plotlyjs="cdn", auto_play=False,
                    post_script=LOOP_JS)
    if gif:
        hops_gif(hops, FIGURES / f"{stem}_hops.gif")
        written.append(FIGURES / f"{stem}_hops.gif")
    level = int(stock_row.stock_level)
    shown = paths[paths["sample"] < N_FRAMES].groupby("sample")["demand"].sum().to_numpy()
    p_true, p_dots, p_hops = share_above(totals, level), share_above(dot_quantiles(totals), level), share_above(shown, level)
    assert abs(p_true - stock_row.true_prob) < 1e-12, f"{stem}: P differs from stock_levels.csv"
    hops_end = np.array([fr.data[0].y[-1] for fr in hops.frames])
    assert len(hops_end) == N_FRAMES and abs(share_above(hops_end, level) - p_hops) < 1e-12, f"{stem}: HOPs frames"
    se = np.sqrt(p_true * (1 - p_true) / N_FRAMES)
    return {"item_id": item, "week": week, "group": stock_row.group, "stock_level": level,
            "p_samples_1000": p_true, "p_dotplot_20": p_dots, "p_hops_50": p_hops,
            "hops_z": (p_hops - p_true) / se if se > 0 else np.nan,
            "actual_total": actual_total, "files": [str(p.relative_to(FIGURES)) for p in written]}


def share_above(totals: np.ndarray, level: int) -> float:
    # strictly above, as in stock_levels.csv
    return float((np.asarray(totals) > level).mean())


DOCS = ROOT / "docs"
DAY1 = pd.Timestamp("2011-01-29")                # d_1


def build_docs(stock: pd.DataFrame, probs: pd.DataFrame) -> None:
    # chart HTML -> docs/charts/, item-week list -> docs/gallery.js
    dst = DOCS / "charts"
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for f in sorted(FIGURES.glob("*.html")):
        shutil.copyfile(f, dst / f.name)
    p = probs.set_index(["item_id", "week"])
    rows = []
    for r in stock.itertuples():
        first, last = DAY1 + pd.Timedelta(days=int(r.first_day) - 1), DAY1 + pd.Timedelta(days=int(r.last_day) - 1)
        pr = p.loc[(r.item_id, r.week)]
        rows.append({"item_id": r.item_id, "week": int(r.week), "group": r.group, "stock_level": int(r.stock_level),
                     "dates": f"{first:%a %d %b} – {last:%a %d %b %Y}", "stem": f"{r.item_id}_w{int(r.week)}",
                     "p_samples": round(float(pr["p_samples_1000"]), 3), "p_dotplot": round(float(pr["p_dotplot_20"]), 3),
                     "p_hops": round(float(pr["p_hops_50"]), 3), "actual_total": int(pr["actual_total"])})
    (DOCS / "gallery.js").write_text("// Generated by src/04_charts.py.\n"
                                     f"const ITEM_WEEKS = {json.dumps(rows, indent=1, ensure_ascii=False)};\n",
                                     encoding="utf-8")
    print(f"docs/: {len(rows)} item-weeks, chart files copied to docs/charts/")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--examples", action="store_true", help="only the README example item-weeks")
    ap.add_argument("--no-gif", action="store_true")
    args = ap.parse_args()
    samples, quant, stock = load()
    kaleido.start_sync_server()          # otherwise each GIF frame starts a new browser
    try:
        run(args, samples, quant, stock)
    finally:
        kaleido.stop_sync_server()


def run(args, samples, quant, stock) -> None:
    examples = example_item_weeks(samples, quant, stock)
    print("README examples:")
    print(examples.drop(columns="rule").to_string(index=False, float_format="%.2f"))
    for r in (MISS_RULE, TYPICAL_RULE):
        print("  " + r)
    examples.to_csv(OUTPUTS / "readme_examples.csv", index=False)
    example_keys = set(zip(examples["item_id"], examples["week"]))
    todo = sorted(example_keys) if args.examples else list(zip(stock["item_id"], stock["week"]))

    groups = stock.drop_duplicates("item_id").set_index("item_id")["group"]
    FIGURES.mkdir(parents=True, exist_ok=True)
    for item in dict.fromkeys(i for i, _ in todo):
        chart = daily_fan_chart(quant, item, groups[item])
        chart.save(str(FIGURES / f"{item}_daily_fan.png"), scale_factor=2)
        chart.save(str(FIGURES / f"{item}_daily_fan.html"))
    print(f"daily fan charts: {len(dict.fromkeys(i for i, _ in todo))} items")

    rows = []
    for item, week in todo:
        gif = not args.no_gif and (item, week) in example_keys
        rows.append(render(item, int(week), samples, quant, stock, gif))
    print(f"item-weeks rendered: {len(rows)} (GIFs: {sum(k in example_keys for k in todo)})")
    shown = pd.DataFrame(rows).drop(columns="files")
    shown["diff_dotplot"] = shown["p_dotplot_20"] - shown["p_samples_1000"]
    shown["diff_hops"] = shown["p_hops_50"] - shown["p_samples_1000"]
    shown["hops_flag"] = np.where(shown["hops_z"].abs() > 3, "beyond 3 SD", "")
    print("\nP(7-day demand > stock level) as each chart can show it:")
    print(shown.to_string(index=False, float_format="%.3f"))
    if not args.examples:
        shown.to_csv(OUTPUTS / "chart_probabilities.csv", index=False)
        print("\nmax |dotplot - samples|: %.3f   max |HOPs - samples|: %.3f   mean |HOPs - samples|: %.3f"
              % (shown["diff_dotplot"].abs().max(), shown["diff_hops"].abs().max(), shown["diff_hops"].abs().mean()))
        z = shown["hops_z"]
        print("HOPs gap in SD units, (shown - P) / sqrt(P(1-P)/50): SD %.2f, |z| > 2: %d, |z| > 3: %d (flagged)"
              % (z.std(), (z.abs() > 2).sum(), (z.abs() > 3).sum()))
        build_docs(stock, shown)


if __name__ == "__main__":
    main()
