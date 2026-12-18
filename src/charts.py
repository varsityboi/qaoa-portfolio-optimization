"""Altair chart builders for the dashboard (restrained, single-accent style)."""

import altair as alt
import numpy as np
import pandas as pd

ACCENT = "#2370cd"       # the one accent colour
NEUTRAL = "#8f8f8f"      # secondary marks
FAINT = "#d4d4d4"        # de-emphasised marks
TEXT = "#191919"
TEXT_MUTED = "#666666"
GRID = "#ececec"
DIVERGING = ["#d84a4b", "#efefef", "#2370cd"]  # negative, zero, positive

FONT = "Source Sans Pro, sans-serif"


def _style(chart, height):
    return (
        chart.properties(height=height)
        .configure_view(stroke=None)
        .configure_axis(
            labelColor=TEXT_MUTED, titleColor=TEXT_MUTED, gridColor=GRID,
            domainColor=FAINT, tickColor=FAINT, labelFont=FONT, titleFont=FONT,
            titleFontWeight="normal", labelFontSize=11, titleFontSize=12,
        )
        .configure_legend(
            labelColor=TEXT, titleColor=TEXT_MUTED, labelFont=FONT,
            titleFont=FONT, titleFontWeight="normal", orient="top",
            labelFontSize=12, symbolSize=90,
        )
        .configure_header(labelColor=TEXT, labelFont=FONT, labelFontSize=12)
    )


# ---------------------------------------------------------------- data

def growth_small_multiples(prices, columns=4, width=200):
    """Growth of $1 per asset, one panel each, shared y scale."""
    growth = prices / prices.iloc[0]
    df = growth.reset_index(names="Date").melt(
        "Date", var_name="Asset", value_name="Growth")
    base = alt.Chart(df).encode(
        x=alt.X("Date:T", title=None, axis=alt.Axis(format="%b %y",
                                                     tickCount=3)),
        y=alt.Y("Growth:Q", title="Growth of $1",
                axis=alt.Axis(tickCount=4)),
    )
    line = base.mark_line(color=ACCENT, strokeWidth=1.5)
    hover = base.mark_point(opacity=0, size=60).encode(
        tooltip=[alt.Tooltip("Asset:N"), alt.Tooltip("Date:T"),
                 alt.Tooltip("Growth:Q", format=".2f")])
    rule = alt.Chart(df).mark_rule(color=FAINT, strokeDash=[3, 3]).encode(
        y=alt.datum(1))
    chart = (rule + line + hover).properties(width=width, height=110).facet(
        facet=alt.Facet("Asset:N", title=None,
                        sort=list(prices.columns)),
        columns=columns,
    )
    return (
        chart.configure_view(stroke=None)
        .configure_axis(labelColor=TEXT_MUTED, titleColor=TEXT_MUTED,
                        gridColor=GRID, domainColor=FAINT, tickColor=FAINT,
                        titleFontWeight="normal", labelFontSize=10)
        .configure_header(labelColor=TEXT, labelFontSize=12,
                          labelFontWeight="bold")
    )


def risk_return_scatter(stats, height=320):
    base = alt.Chart(stats).encode(
        x=alt.X("Volatility:Q", title="Annualised volatility",
                axis=alt.Axis(format="%"), scale=alt.Scale(zero=False)),
        y=alt.Y("Return:Q", title="Annualised return",
                axis=alt.Axis(format="%")),
        tooltip=[alt.Tooltip("Asset:N"),
                 alt.Tooltip("Return:Q", format=".1%"),
                 alt.Tooltip("Volatility:Q", format=".1%")],
    )
    points = base.mark_circle(size=90, color=ACCENT, opacity=0.9,
                              stroke="white", strokeWidth=2)
    labels = base.mark_text(align="left", dx=8, dy=-6, color=TEXT,
                            fontSize=12).encode(text="Asset:N")
    zero = alt.Chart().mark_rule(color=FAINT).encode(y=alt.datum(0))
    return _style(zero + points + labels, height)


def correlation_heatmap(corr, height=320):
    order = list(corr.columns)
    df = corr.reset_index(names="A").melt("A", var_name="B", value_name="r")
    base = alt.Chart(df).encode(
        x=alt.X("B:N", title=None, sort=order,
                axis=alt.Axis(labelAngle=0, domain=False, ticks=False)),
        y=alt.Y("A:N", title=None, sort=order,
                axis=alt.Axis(domain=False, ticks=False)),
    )
    cells = base.mark_rect(stroke="white", strokeWidth=2).encode(
        color=alt.Color("r:Q", title="Correlation",
                        scale=alt.Scale(domain=[-1, 0, 1], range=DIVERGING),
                        legend=alt.Legend(orient="right", gradientLength=160)),
        tooltip=[alt.Tooltip("A:N", title="Asset"),
                 alt.Tooltip("B:N", title="vs"),
                 alt.Tooltip("r:Q", title="Correlation", format=".2f")],
    )
    text = base.mark_text(fontSize=10).encode(
        text=alt.Text("r:Q", format=".2f"),
        color=alt.condition("abs(datum.r) > 0.6", alt.value("white"),
                            alt.value(TEXT)),
    )
    return _style(cells + text, height)


# --------------------------------------------------------- experiment

def convergence_chart(trace, ground_energy, height=300):
    df = pd.DataFrame(trace)
    line = alt.Chart(df).mark_line(color=ACCENT, strokeWidth=2).encode(
        x=alt.X("evaluation:Q", title="Cost function evaluation"),
        y=alt.Y("energy:Q", title="Expected QUBO energy ⟨H⟩",
                scale=alt.Scale(zero=False)),
    )
    hover = alt.selection_point(fields=["evaluation"], nearest=True,
                                on="pointerover", empty=False)
    points = alt.Chart(df).mark_point(size=60, filled=True, color=ACCENT)\
        .encode(
            x="evaluation:Q", y="energy:Q",
            opacity=alt.condition(hover, alt.value(1), alt.value(0)),
            tooltip=[alt.Tooltip("evaluation:Q", title="Evaluation"),
                     alt.Tooltip("energy:Q", title="⟨H⟩", format=".4f")],
        ).add_params(hover)
    ground = pd.DataFrame({"y": [ground_energy],
                           "x": [df["evaluation"].max()],
                           "label": ["Ground-state energy"]})
    rule = alt.Chart(ground).mark_rule(color=NEUTRAL, strokeDash=[4, 4])\
        .encode(y="y:Q")
    label = alt.Chart(ground).mark_text(
        align="right", baseline="bottom", dy=-4, color=TEXT_MUTED,
        fontSize=11).encode(x="x:Q", y="y:Q", text="label:N")
    return _style(rule + label + line + points, height)


SAMPLE_CATEGORIES = ["Optimal", "Other valid", "Invalid size"]


def sample_distribution_chart(samples, height=None):
    df = pd.DataFrame(samples)
    df["Portfolio"] = df["tickers"].apply(", ".join)
    df["Category"] = np.where(
        df["optimal"], SAMPLE_CATEGORIES[0],
        np.where(df["feasible"], SAMPLE_CATEGORIES[1], SAMPLE_CATEGORIES[2]))
    chart = alt.Chart(df).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("probability:Q", title="Measurement probability",
                axis=alt.Axis(format="%")),
        y=alt.Y("Portfolio:N", title=None, sort="-x",
                axis=alt.Axis(labelLimit=260, labelOverlap=False,
                              labelFontSize=11)),
        color=alt.Color("Category:N", title=None,
                        scale=alt.Scale(domain=SAMPLE_CATEGORIES,
                                        range=[ACCENT, NEUTRAL, FAINT]),
                        legend=alt.Legend(columns=2, orient="top")),
        tooltip=[alt.Tooltip("Portfolio:N"),
                 alt.Tooltip("bitstring:N", title="Bitstring"),
                 alt.Tooltip("probability:Q", title="Probability",
                             format=".2%"),
                 alt.Tooltip("qubo_energy:Q", title="QUBO energy",
                             format=".4f"),
                 alt.Tooltip("Category:N")],
    )
    return _style(chart, height or alt.Step(20))


# --------------------------------------------------------- playground

def landscape_chart(landscape, tickers, height=340):
    df = landscape.copy()
    df["State"] = np.where(df["feasible"], "Valid (k assets)",
                           "Invalid (wrong size)")
    df["Portfolio"] = df["bitstring"].apply(
        lambda b: ", ".join(t for t, x in zip(tickers, b) if x == "1") or "—")
    rng = np.random.default_rng(0)
    df["jitter"] = rng.uniform(-0.32, 0.32, len(df))
    df["x"] = df["num_selected"] + df["jitter"]
    ground = df.loc[[df["qubo_energy"].idxmin()]]

    n = int(df["num_selected"].max())
    points = alt.Chart(df).mark_circle(size=28, opacity=0.8).encode(
        x=alt.X("x:Q", title="Number of assets selected",
                scale=alt.Scale(domain=[-0.6, n + 0.6]),
                axis=alt.Axis(values=list(range(n + 1)), format="d",
                              grid=False)),
        y=alt.Y("qubo_energy:Q", title="QUBO energy"),
        color=alt.Color("State:N", title=None,
                        scale=alt.Scale(domain=["Valid (k assets)",
                                                "Invalid (wrong size)"],
                                        range=[ACCENT, FAINT])),
        tooltip=[alt.Tooltip("Portfolio:N"),
                 alt.Tooltip("num_selected:Q", title="Assets"),
                 alt.Tooltip("qubo_energy:Q", title="QUBO energy",
                             format=".4f"),
                 alt.Tooltip("objective:Q", title="Objective (no penalty)",
                             format=".4f")],
    )
    ring = alt.Chart(ground).mark_point(
        size=220, color=TEXT, strokeWidth=1.5).encode(
        x="x:Q", y="qubo_energy:Q",
        tooltip=[alt.Tooltip("Portfolio:N", title="Ground state"),
                 alt.Tooltip("qubo_energy:Q", format=".4f")])
    return _style(points + ring, height)


def feasible_frontier_chart(landscape, tickers, height=340):
    df = landscape[landscape["feasible"]].copy()
    df["Portfolio"] = df["bitstring"].apply(
        lambda b: ", ".join(t for t, x in zip(tickers, b) if x == "1"))
    best = df.loc[[df["objective"].idxmin()]]
    enc = dict(
        x=alt.X("eq_volatility:Q", title="Volatility (equal weight)",
                axis=alt.Axis(format="%"), scale=alt.Scale(zero=False)),
        y=alt.Y("eq_return:Q", title="Expected return (equal weight)",
                axis=alt.Axis(format="%"), scale=alt.Scale(zero=False)),
        tooltip=[alt.Tooltip("Portfolio:N"),
                 alt.Tooltip("eq_return:Q", title="Return", format=".1%"),
                 alt.Tooltip("eq_volatility:Q", title="Volatility",
                             format=".1%"),
                 alt.Tooltip("objective:Q", title="Objective",
                             format=".4f")],
    )
    points = alt.Chart(df).mark_circle(size=40, color=NEUTRAL, opacity=0.6)\
        .encode(**enc)
    star = alt.Chart(best).mark_circle(size=140, color=ACCENT, stroke="white",
                                       strokeWidth=2).encode(**enc)
    label = alt.Chart(best).mark_text(align="left", dx=10, color=TEXT,
                                      fontSize=12, text="Optimum")\
        .encode(x=enc["x"], y=enc["y"])
    return _style(points + star + label, height)


# ------------------------------------------------------------- history

def history_scatter(df, x, y, y_format, height=300):
    chart = alt.Chart(df).mark_circle(size=80, color=ACCENT, opacity=0.85,
                                      stroke="white", strokeWidth=2).encode(
        x=alt.X(f"{x}:Q", title=x, scale=alt.Scale(zero=False)),
        y=alt.Y(f"{y}:Q", title=y, axis=alt.Axis(format=y_format)),
        tooltip=[alt.Tooltip("ID:N"), alt.Tooltip(f"{x}:Q"),
                 alt.Tooltip(f"{y}:Q", format=y_format),
                 alt.Tooltip("Optimizer:N"), alt.Tooltip("Time:T")],
    )
    return _style(chart, height)
