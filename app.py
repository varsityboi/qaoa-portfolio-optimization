"""QAOA Portfolio Optimization: research dashboard.

Run from this folder:

    streamlit run app.py

The command-line scripts in src/ are unchanged and still run on their own.
"""

import json
import multiprocessing
import os
import re
import sys
import time
import traceback
import uuid
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from math import comb
from pathlib import Path
from queue import Empty

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import charts  # noqa: E402
from data_loader import stocks as DEFAULT_TICKERS, download_stock_data  # noqa: E402
from experiment import (  # noqa: E402
    DEFAULT_CONFIG, MAX_ASSETS, MIN_ASSETS, data_fingerprint,
    energy_landscape, expected_evaluations, experiment_id, init_worker,
    landscape_summary, market_statistics, run_experiment_in_worker, warm_up,
)
from history import load_history, save_history, summary_frame  # noqa: E402
from qaoa_optimizer import OPTIMIZERS  # noqa: E402

HISTORY_PATH = Path(os.environ.get(
    "QAOA_HISTORY_PATH", ROOT / "results" / "experiment_history.json"))
PERIODS = {"1y": "1 year", "2y": "2 years", "3y": "3 years", "5y": "5 years"}
SHOT_OPTIONS = [256, 512, 1024, 2048, 4096, 8192]
PERSIST = "session"  # keep widget values when switching tabs

# =================================================================== state

def init_state():
    ss = st.session_state
    ss.setdefault("data_tickers", tuple(DEFAULT_TICKERS))
    ss.setdefault("data_period", "2y")
    ss.setdefault("last_result", None)
    for name, value in DEFAULT_CONFIG.items():
        ss.setdefault(f"run_{name}", value)
    ss.setdefault("pg_num_selected", DEFAULT_CONFIG["num_selected"])
    ss.setdefault("pg_risk_aversion", DEFAULT_CONFIG["risk_aversion"])
    ss.setdefault("pg_penalty", DEFAULT_CONFIG["penalty"])
    ss.setdefault("hist_x", "Layers p")
    ss.setdefault("hist_y", "P(optimal)")


def flash(message):
    """Queue a toast to show on the next run (usable from callbacks)."""
    st.session_state["_flash"] = message


def show_flash():
    message = st.session_state.pop("_flash", None)
    if message:
        st.toast(message)


# ==================================================================== data

@st.cache_data(ttl="6h", max_entries=20,
               show_spinner="Downloading price data from Yahoo Finance…")
def load_prices(tickers, period):
    return download_stock_data(period=period, tickers=list(tickers))


@st.cache_data(max_entries=20, show_spinner=False)
def load_market(tickers, period):
    """Prices plus derived statistics, computed once per dataset."""
    prices = load_prices(tickers, period)
    daily, mu, cov = market_statistics(prices)
    return prices, daily, mu, cov, data_fingerprint(prices, period)


@st.cache_data(max_entries=64, show_spinner=False)
def cached_landscape(mu, cov, k, risk_aversion, penalty):
    landscape = energy_landscape(mu, cov, k, risk_aversion, penalty)
    return landscape, landscape_summary(landscape)


def get_market():
    """Return the active dataset, or show a readable error and None."""
    ss = st.session_state
    try:
        return load_market(ss.data_tickers, ss.data_period)
    except Exception as exc:  # network errors, bad tickers, ...
        st.error(f"Price data could not be loaded. {exc}",
                 icon=":material/error:")
        st.caption("Check your internet connection, or change the tickers "
                   "or period on the Dashboard tab and load again.")
        return None


def parse_tickers(raw):
    items = [t.strip().upper() for t in re.split(r"[,;\s]+", raw) if t.strip()]
    tickers = list(dict.fromkeys(items))
    bad = [t for t in tickers if not re.fullmatch(r"[A-Z0-9.\-^=]{1,15}", t)]
    if bad:
        return None, f"Invalid ticker symbol(s): {', '.join(bad)}."
    if not MIN_ASSETS <= len(tickers) <= MAX_ASSETS:
        return None, (f"Enter between {MIN_ASSETS} and {MAX_ASSETS} tickers "
                      f"(one qubit per asset). You entered {len(tickers)}.")
    return tickers, None


# ================================================================= history

def get_history():
    ss = st.session_state
    if "history" not in ss:
        ss.history, ss.history_warning = load_history(HISTORY_PATH)
    return ss.history


def add_to_history(entry):
    entries = get_history()
    entries.append(entry)
    try:
        save_history(HISTORY_PATH, entries)
    except OSError as exc:
        st.warning(f"The result is kept for this session but could not be "
                   f"saved to disk: {exc}")


# ============================================================= formatting

def pct(value, digits=1):
    return "—" if value is None else f"{value:.{digits}%}"


def joined(tickers):
    return ", ".join(tickers) if tickers else "none"


def section(title, caption=None):
    st.markdown(f"##### {title}")
    if caption:
        st.caption(caption)


# =============================================================== results

def render_result(result):
    q, c, land = result["qaoa"], result["classical"], result["landscape"]
    cfg, data = result["config"], result["data"]
    k = cfg["num_selected"]

    st.markdown(f"#### Experiment `{result['id']}`")
    st.caption(
        f"{result['num_qubits']} assets ({data['start']} to {data['end']}) · "
        f"k = {k} · λ = {cfg['risk_aversion']:g} · P = {cfg['penalty']:g} · "
        f"p = {cfg['reps']} · {cfg['shots']} shots · {cfg['optimizer']}, "
        f"max {cfg['maxiter']} iterations · seed {cfg['seed']} · "
        f"recorded {result['timestamp'].replace('T', ' ')[:16]} UTC"
    )

    if not land["ground_feasible"]:
        st.warning(
            f"With P = {cfg['penalty']:g} the lowest-energy QUBO state is not "
            f"a {k}-asset portfolio, so even a perfect QAOA run cannot return "
            f"a valid answer. Use P above {land['min_penalty']:.3f}.",
            icon=":material/warning:")
    elif not q["feasible"]:
        st.warning(
            f"QAOA returned an invalid portfolio: {len(q['tickers'])} assets "
            f"instead of {k}. Try more layers, more iterations or a larger "
            "budget penalty.", icon=":material/warning:")

    rank = (f"{q['rank']} of {land['num_feasible']}"
            if q["rank"] is not None else "—")
    m = st.columns(4)
    m[0].metric("Matches classical optimum",
                "Yes" if q["matches_optimum"] else "No")
    m[1].metric("Rank among valid portfolios", rank,
                help="Position of the QAOA portfolio when all valid "
                     "portfolios are sorted by objective (1 = optimal).")
    m[2].metric("Optimality gap", pct(q.get("normalized_gap"), 1),
                help="Where the QAOA portfolio's objective falls between the "
                     "best (0%) and worst (100%) valid portfolio.")
    m[3].metric("QAOA runtime", f"{q['runtime_s']:.1f} s",
                help=f"Classical exhaustive search took "
                     f"{c['runtime_s'] * 1000:.1f} ms.")

    ratio = q["prob_optimal"] / land["prob_optimal_uniform"]
    m = st.columns(4)
    m[0].metric("P(optimal portfolio)", pct(q["prob_optimal"], 2),
                help="Probability that one measurement of the optimized "
                     "circuit yields the optimal portfolio.")
    m[1].metric("vs. random guessing", f"{ratio:.1f}×",
                help=f"Uniform random bitstrings find the optimum with "
                     f"probability {pct(land['prob_optimal_uniform'], 2)}.")
    m[2].metric("P(valid portfolio)", pct(q["prob_feasible"]),
                help=f"Probability of measuring exactly {k} assets. Random "
                     f"guessing: {pct(land['prob_feasible_uniform'])}.")
    m[3].metric("Cost evaluations", q["evaluations"],
                help="Circuit executions used by the classical optimizer.")

    st.caption(
        "QAOA reports the lowest-energy bitstring among all measured samples. "
        "P(optimal) and the ratio to random guessing show how strongly the "
        "optimized circuit itself concentrates on the optimum."
    )

    comparison = pd.DataFrame([
        {"Method": "Classical (exhaustive search)",
         "Portfolio": joined(c["tickers"]),
         "Return": c["eq_return"], "Volatility": c["eq_volatility"],
         "Objective": c["objective"]},
        {"Method": "QAOA",
         "Portfolio": joined(q["tickers"]),
         "Return": q["eq_return"], "Volatility": q["eq_volatility"],
         "Objective": q["objective"]},
    ])
    st.dataframe(
        comparison, hide_index=True, width="stretch",
        column_config={
            "Return": st.column_config.NumberColumn(
                "Return (equal weight)", format="percent",
                help="Annualised expected return of an equal-weight "
                     "portfolio of the selected assets."),
            "Volatility": st.column_config.NumberColumn(
                "Volatility (equal weight)", format="percent"),
            "Objective": st.column_config.NumberColumn(
                format="%.5f",
                help="xᵀΣx − λ·μᵀx, without the budget penalty. Lower is "
                     "better."),
        },
    )

    left, right = st.columns(2, gap="large")
    with left:
        section("Optimizer convergence",
                "Expected QUBO energy of the circuit at each evaluation. "
                "The dashed line is the exact minimum.")
        st.altair_chart(
            charts.convergence_chart(result["convergence"],
                                     land["ground_energy"]),
            width="stretch")
    with right:
        section("Measurement distribution",
                "The most frequently measured portfolios of the optimized "
                "circuit, plus the optimum whenever it was measured.")
        st.altair_chart(
            charts.sample_distribution_chart(result["top_samples"]),
            width="stretch")

    with st.expander("Optimized circuit parameters"):
        params = pd.DataFrame(
            list(q["optimal_parameters"].items()),
            columns=["Parameter", "Value"])
        st.dataframe(params, hide_index=True)
        st.caption("γ are cost-layer angles and β mixer-layer angles, one "
                   "pair per QAOA layer.")


# ================================================================== pages

def page_dashboard():
    ss = st.session_state

    section("Asset universe",
            "Each asset becomes one qubit. Prices are adjusted daily closes "
            "from Yahoo Finance and are cached for six hours.")
    with st.form("data_form", border=False):
        c1, c2, c3 = st.columns([6, 2, 1.2], vertical_alignment="bottom")
        raw = c1.text_input(
            "Tickers", value=", ".join(ss.data_tickers),
            help=f"Comma-separated Yahoo Finance symbols, {MIN_ASSETS} to "
                 f"{MAX_ASSETS} assets.")
        period = c2.selectbox(
            "Price history", list(PERIODS),
            index=list(PERIODS).index(ss.data_period),
            format_func=PERIODS.get)
        submitted = c3.form_submit_button("Load data", width="stretch")

    if submitted:
        tickers, error = parse_tickers(raw)
        if error:
            st.error(error, icon=":material/error:")
        elif (tuple(tickers), period) != (ss.data_tickers, ss.data_period):
            # Switch only if the new data loads; otherwise keep the old set.
            try:
                load_market(tuple(tickers), period)
                ss.data_tickers, ss.data_period = tuple(tickers), period
            except Exception as exc:
                st.error(f"Could not load the new selection. {exc} "
                         "The previously loaded data is still in use.",
                         icon=":material/error:")

    market = get_market()
    if market is None:
        return
    prices, _, mu, cov, meta = market
    n = len(meta["tickers"])

    m = st.columns(4)
    m[0].metric("Assets (qubits)", n)
    m[1].metric("Trading days", meta["num_days"])
    m[2].metric("Date range", f"{meta['start']} to {meta['end']}")
    m[3].metric("Experiments recorded", len(get_history()))

    st.divider()
    section("Price history", "Growth of $1 invested at the start of the "
                             "period. All panels share the same scale.")
    st.altair_chart(charts.growth_small_multiples(prices), width="content")

    stats = pd.DataFrame({
        "Asset": meta["tickers"],
        "Return": mu,
        "Volatility": np.sqrt(np.diag(cov)),
    })
    stats["Return / volatility"] = stats["Return"] / stats["Volatility"]

    left, right = st.columns(2, gap="large")
    with left:
        section("Risk and return", "Annualised from daily returns "
                                   "(252 trading days).")
        st.altair_chart(charts.risk_return_scatter(stats), width="stretch")
    with right:
        section("Correlation of daily returns",
                "Highly correlated assets add risk when held together.")
        corr = _correlation(cov, meta["tickers"])
        st.altair_chart(charts.correlation_heatmap(corr), width="stretch")

    left, right = st.columns(2, gap="large")
    with left:
        section("Asset statistics")
        st.dataframe(
            stats, hide_index=True, width="stretch",
            column_config={
                "Return": st.column_config.NumberColumn(
                    "Expected return", format="percent"),
                "Volatility": st.column_config.NumberColumn(format="percent"),
                "Return / volatility": st.column_config.NumberColumn(
                    format="%.2f"),
            })
    with right:
        section("Latest experiment")
        result = ss.last_result
        if result is None:
            st.caption("No experiment in this session yet. Open "
                       "**Run Experiment** to start one.")
        else:
            q = result["qaoa"]
            st.markdown(
                f"QAOA selected **{joined(q['tickers'])}**. "
                + ("This matches the classical optimum."
                   if q["matches_optimum"] else
                   f"The classical optimum is "
                   f"**{joined(result['classical']['tickers'])}**.")
            )
            m = st.columns(3)
            m[0].metric("P(optimal)", pct(q["prob_optimal"], 2))
            m[1].metric("P(valid)", pct(q["prob_feasible"]))
            m[2].metric("Runtime", f"{q['runtime_s']:.1f} s")

    with st.expander("Method and problem formulation"):
        st.markdown(
            "Choose exactly **k** of **n** assets. Each asset *i* is a binary "
            "variable $x_i$ (one qubit). The constrained problem is turned "
            "into an unconstrained QUBO with a quadratic budget penalty:")
        st.latex(r"\min_{x \in \{0,1\}^n}\; x^\top \Sigma x \;-\; "
                 r"\lambda\, \mu^\top x \;+\; P\Big(\sum_i x_i - k\Big)^2")
        st.markdown(
            "- $\\mu$: annualised expected returns, $\\Sigma$: annualised "
            "covariance matrix.\n"
            "- $\\lambda$ (*return weight*, `risk_aversion` in the code) "
            "trades expected return against variance.\n"
            "- $P$ (*budget penalty*) raises the energy of selections with "
            "the wrong number of assets.\n\n"
            "The QUBO is mapped to an Ising Hamiltonian and solved with QAOA "
            "(Qiskit, Aer simulator). The classical baseline enumerates all "
            "$\\binom{n}{k}$ valid portfolios and is exact.")


def _correlation(cov, tickers):
    sd = np.sqrt(np.diag(cov))
    return pd.DataFrame(cov / np.outer(sd, sd), index=tickers,
                        columns=tickers)


def reset_run_parameters():
    for name, value in DEFAULT_CONFIG.items():
        st.session_state[f"run_{name}"] = value
    flash("Parameters reset to defaults")


def page_run():
    ss = st.session_state
    market = get_market()
    if market is None:
        return
    _, _, mu, cov, meta = market
    tickers = meta["tickers"]
    n = len(tickers)

    # Keep k valid if the asset universe changed.
    ss.run_num_selected = int(min(max(ss.run_num_selected, 1), n - 1))

    controls, results = st.columns([1, 2.5], gap="large")

    with controls:
        with st.form("run_form", border=False):
            section("Portfolio problem")
            k = st.slider(
                "Assets to select (k)", 1, n - 1, key="run_num_selected",
                persist_state=PERSIST,
                help="Budget constraint: the portfolio must hold exactly k "
                     "of the loaded assets.")
            lam = st.slider(
                "Return weight λ", 0.0, 5.0, step=0.1,
                key="run_risk_aversion", persist_state=PERSIST,
                help="Objective: xᵀΣx − λ·μᵀx. Larger values favour expected "
                     "return over low variance (risk_aversion in the code).")
            penalty = st.number_input(
                "Budget penalty P", min_value=0.0, max_value=100.0,
                step=0.1, format="%.2f", key="run_penalty",
                persist_state=PERSIST,
                help="Weight of P·(Σx − k)², which pushes solutions toward "
                     "exactly k assets. Too small and the best QUBO state is "
                     "invalid; too large and it flattens the landscape. The "
                     "Parameter Playground shows the minimum safe value.")

            section("QAOA circuit")
            reps = st.slider(
                "Layers p", 1, 5, key="run_reps", persist_state=PERSIST,
                help="Number of cost + mixer layer pairs. More layers give a "
                     "more expressive circuit with 2p angles to optimize, "
                     "and take longer.")
            shots = st.select_slider(
                "Shots", SHOT_OPTIONS, key="run_shots", persist_state=PERSIST,
                help="Measurements per circuit evaluation on the Aer "
                     "simulator. More shots reduce sampling noise.")

            section("Classical optimizer")
            optimizer = st.selectbox(
                "Optimizer", list(OPTIMIZERS), key="run_optimizer",
                persist_state=PERSIST,
                help="Tunes the circuit angles. COBYLA and Nelder-Mead are "
                     "derivative-free; SPSA is robust to shot noise but "
                     "uses more evaluations.")
            maxiter = st.slider(
                "Max iterations", 10, 500, step=10, key="run_maxiter",
                persist_state=PERSIST,
                help="Upper limit on optimizer iterations.")
            seed = st.number_input(
                "Random seed", min_value=0, max_value=2**31 - 1, step=1,
                key="run_seed", persist_state=PERSIST,
                help="Seeds the simulator so results are reproducible. "
                     "Re-running identical settings reuses the saved result.")

            submitted = st.form_submit_button(
                "Run experiment", type="primary", width="stretch")

        st.button("Reset to defaults", on_click=reset_run_parameters,
                  width="stretch")
        st.caption(
            f"{n} qubits · {comb(n, ss.run_num_selected)} valid portfolios "
            f"among {2 ** n} bitstrings.")

    with results:
        if submitted:
            config = {
                "num_selected": int(k), "risk_aversion": float(lam),
                "penalty": float(penalty), "reps": int(reps),
                "shots": int(shots), "maxiter": int(maxiter),
                "optimizer": optimizer, "seed": int(seed),
            }
            run_or_reuse(config, mu, cov, tickers, meta)

        if ss.last_result is None:
            st.markdown("#### No results yet")
            st.caption("Set the parameters on the left and press **Run "
                       "experiment**. A run with the default settings takes "
                       "a few seconds.")
        else:
            render_result(ss.last_result)


@st.cache_resource(show_spinner=False)
def get_worker():
    """One long-lived simulator process, shared by all sessions.

    Running QAOA outside the web server process means a native crash in
    the simulator surfaces as an error message instead of stopping the app.
    Imports happen once, so later runs start immediately.
    """
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    pool = ProcessPoolExecutor(max_workers=1, mp_context=ctx,
                               initializer=init_worker, initargs=(queue,))
    pool.submit(warm_up)  # load Qiskit in the background
    return pool, queue


def execute_in_worker(args, on_stage, on_evaluation):
    pool, queue = get_worker()
    token = uuid.uuid4().hex
    future = pool.submit(run_experiment_in_worker, token, *args)

    def drain():
        while True:
            try:
                event = queue.get_nowait()
            except Empty:
                return
            if event[0] != token:
                continue  # progress from another session's run
            if event[1] == "stage":
                on_stage(event[2])
            else:
                on_evaluation(event[2], event[3])

    while not future.done():
        drain()
        time.sleep(0.1)
    drain()
    return future.result()


def run_or_reuse(config, mu, cov, tickers, meta):
    ss = st.session_state
    exp_id = experiment_id(meta, config)
    saved = next((e for e in get_history() if e["id"] == exp_id), None)
    if saved is not None:
        ss.last_result = saved
        st.info("This exact experiment (same data, parameters and seed) is "
                "already in the history, so the saved result is shown. "
                "Change the seed or any parameter to run it again.",
                icon=":material/history:")
        return

    expected = expected_evaluations(config["optimizer"], config["maxiter"])
    with st.status("Running experiment…", expanded=True) as status:
        stages = st.container()
        bar = st.progress(0.0, text="Preparing…")

        def on_stage(message):
            stages.markdown(f"- {message}")

        def on_evaluation(count, energy):
            bar.progress(min(count / expected, 0.99),
                         text=f"Evaluation {count} · ⟨H⟩ = {energy:.4f}")

        try:
            result = execute_in_worker(
                (mu, cov, tickers, meta, config), on_stage, on_evaluation)
        except BrokenProcessPool:
            get_worker.clear()  # start a fresh worker next time
            status.update(label="Experiment failed", state="error",
                          expanded=True)
            st.error("The quantum simulator process stopped unexpectedly. "
                     "The dashboard is unaffected; press Run experiment to "
                     "try again.", icon=":material/error:")
            return
        except Exception as exc:
            status.update(label="Experiment failed", state="error",
                          expanded=True)
            st.error(f"The experiment could not be completed: {exc}",
                     icon=":material/error:")
            with st.expander("Technical details"):
                st.code(traceback.format_exc(), language="text")
            return

        bar.progress(1.0, text=f"Done after {result['qaoa']['evaluations']} "
                               "evaluations")
        total = result["qaoa"]["runtime_s"] + result["classical"]["runtime_s"]
        status.update(label=f"Completed in {total:.1f} s", state="complete",
                      expanded=False)

    ss.last_result = result
    add_to_history(result)


def set_safe_penalty(mu, cov):
    ss = st.session_state
    _, summary = cached_landscape(mu, cov, ss.pg_num_selected,
                                  ss.pg_risk_aversion, ss.pg_penalty)
    ss.pg_penalty = float(np.ceil(summary["min_penalty"] * 1.1 * 100) / 100
                          + 0.01)
    flash(f"Penalty set to {ss.pg_penalty:.2f}")


def copy_to_run():
    ss = st.session_state
    ss.run_num_selected = ss.pg_num_selected
    ss.run_risk_aversion = ss.pg_risk_aversion
    ss.run_penalty = ss.pg_penalty
    flash("k, λ and P copied to Run Experiment")


def page_playground():
    ss = st.session_state
    market = get_market()
    if market is None:
        return
    _, _, mu, cov, meta = market
    tickers = meta["tickers"]
    n = len(tickers)
    ss.pg_num_selected = int(min(max(ss.pg_num_selected, 1), n - 1))

    st.caption(
        "See how the problem formulation shapes the energy landscape that "
        f"QAOA has to search. All {2 ** n} bitstrings are evaluated exactly "
        "(no quantum simulation), so changes apply instantly.")

    controls, body = st.columns([1, 2.5], gap="large")
    with controls:
        section("Formulation")
        st.slider("Assets to select (k)", 1, n - 1, key="pg_num_selected",
                  persist_state=PERSIST,
                  help="Budget: valid portfolios hold exactly k assets.")
        st.slider("Return weight λ", 0.0, 5.0, step=0.1,
                  key="pg_risk_aversion", persist_state=PERSIST,
                  help="Objective: xᵀΣx − λ·μᵀx. Larger values favour "
                       "expected return over low variance.")
        st.number_input("Budget penalty P", min_value=0.0, max_value=100.0,
                        step=0.05, format="%.2f", key="pg_penalty",
                        persist_state=PERSIST,
                        help="Weight of P·(Σx − k)². Watch the grey invalid "
                             "states rise as P increases.")
        st.button("Set P to minimum safe value", width="stretch",
                  on_click=set_safe_penalty, args=(mu, cov),
                  help="Smallest penalty (plus a 10% margin) for which the "
                       "lowest-energy state is the optimal valid portfolio.")
        st.button("Use these settings in Run Experiment", width="stretch",
                  type="primary", on_click=copy_to_run)

    k, lam, penalty = (ss.pg_num_selected, ss.pg_risk_aversion,
                       ss.pg_penalty)
    landscape, summary = cached_landscape(mu, cov, k, lam, penalty)

    with body:
        m = st.columns(4)
        m[0].metric("Valid portfolios", f"{summary['num_feasible']}",
                    help=f"C({n}, {k}) out of {summary['num_states']} "
                         "bitstrings.")
        m[1].metric("Lowest-energy state",
                    "Valid" if summary["ground_feasible"] else "Invalid",
                    help="Whether the QUBO minimum is a k-asset portfolio. "
                         "QAOA searches for this state.")
        m[2].metric("Minimum safe penalty", f"{summary['min_penalty']:.3f}",
                    help="For P above this value, every invalid selection "
                         "has higher energy than the optimal portfolio.")
        m[3].metric("Spectral gap", f"{summary['spectral_gap']:.4f}",
                    help="Energy difference between the two lowest QUBO "
                         "states. Smaller gaps make the optimum harder to "
                         "single out.")

        if summary["ground_feasible"]:
            st.markdown(
                ":material/check_circle: The QUBO minimum is the optimal "
                "portfolio: **"
                + joined([t for t, b in zip(tickers,
                                            summary["optimum_bitstring"])
                          if b == "1"]) + "**.")
        else:
            st.warning(
                f"P = {penalty:g} is too small: the QUBO minimum selects "
                f"{summary['ground_bitstring'].count('1')} assets instead of "
                f"{k}. Increase P above {summary['min_penalty']:.3f}.",
                icon=":material/warning:")

        left, right = st.columns(2, gap="large")
        with left:
            section("Energy landscape",
                    "Every bitstring by size. The ringed point is the "
                    "lowest-energy state.")
            st.altair_chart(charts.landscape_chart(landscape, tickers),
                            width="stretch")
        with right:
            section("Valid portfolios",
                    "Equal-weight risk and return of all k-asset "
                    "portfolios; the optimum depends on λ.")
            st.altair_chart(charts.feasible_frontier_chart(landscape,
                                                           tickers),
                            width="stretch")

        section("Best valid portfolios")
        best = landscape[landscape["feasible"]].nsmallest(10, "objective")
        table = pd.DataFrame({
            "Rank": range(1, len(best) + 1),
            "Portfolio": [joined([t for t, b in zip(tickers, bits)
                                  if b == "1"]) for bits in best["bitstring"]],
            "Return": best["eq_return"].to_numpy(),
            "Volatility": best["eq_volatility"].to_numpy(),
            "Objective": best["objective"].to_numpy(),
        })
        st.dataframe(
            table, hide_index=True, width="stretch",
            column_config={
                "Return": st.column_config.NumberColumn(
                    "Return (equal weight)", format="percent"),
                "Volatility": st.column_config.NumberColumn(
                    "Volatility (equal weight)", format="percent"),
                "Objective": st.column_config.NumberColumn(format="%.5f"),
            })


HISTORY_PARAMETERS = ["Layers p", "Shots", "Max iter", "λ", "Penalty",
                      "k", "Qubits", "Seed"]
HISTORY_METRICS = {"P(optimal)": ".1%", "P(valid)": ".1%", "Gap": ".1%",
                   "Evaluations": "d", "Runtime (s)": ".1f"}


@st.dialog("Clear experiment history")
def confirm_clear():
    entries = get_history()
    st.write(f"This permanently deletes all {len(entries)} saved "
             "experiments. Download a copy first if you need it.")
    c1, c2 = st.columns(2)
    if c1.button("Delete all", type="primary", width="stretch"):
        entries.clear()
        try:
            save_history(HISTORY_PATH, entries)
        except OSError as exc:
            st.error(f"Could not update the history file: {exc}")
            return
        flash("Experiment history cleared")
        st.rerun()
    if c2.button("Cancel", width="stretch"):
        st.rerun()


def page_history():
    ss = st.session_state
    entries = get_history()
    if ss.get("history_warning"):
        st.warning(ss.history_warning, icon=":material/warning:")

    if not entries:
        st.markdown("#### No experiments recorded")
        st.caption("Every completed run on the **Run Experiment** tab is "
                   "saved here automatically and kept between sessions.")
        return

    df = summary_frame(entries)
    st.caption(f"{len(df)} experiments, newest first, saved in "
               f"{HISTORY_PATH.name}. Select a row to see its "
               "full results.")

    event = st.dataframe(
        df, hide_index=True, width="stretch", key="history_table",
        on_select="rerun", selection_mode="single-row",
        height=min(420, 38 + 35 * len(df)),
        column_config={
            "Time": st.column_config.DatetimeColumn(
                "Time (UTC)", format="YYYY-MM-DD HH:mm"),
            "λ": st.column_config.NumberColumn(format="%.2f"),
            "Penalty": st.column_config.NumberColumn(format="%.2f"),
            "Valid": st.column_config.CheckboxColumn(),
            "Optimal": st.column_config.CheckboxColumn(),
            "Gap": st.column_config.NumberColumn(format="percent"),
            "P(optimal)": st.column_config.NumberColumn(format="percent"),
            "P(valid)": st.column_config.NumberColumn(format="percent"),
            "Runtime (s)": st.column_config.NumberColumn(format="%.1f"),
        })

    a = st.columns([1, 1, 1, 3])
    a[0].download_button(
        "Download CSV", df.to_csv(index=False), "experiment_history.csv",
        "text/csv", on_click="ignore", width="stretch")
    a[1].download_button(
        "Download JSON", json.dumps(entries, indent=1),
        "experiment_history.json", "application/json", on_click="ignore",
        width="stretch")
    if a[2].button("Clear history…", width="stretch"):
        confirm_clear()

    rows = event.selection.rows
    if rows:
        st.divider()
        render_result(entries[len(entries) - 1 - rows[0]])

    st.divider()
    section("Compare runs", "How a parameter relates to solution quality "
                            "across all recorded experiments.")
    c1, c2, _ = st.columns([1, 1, 2])
    x = c1.selectbox("Parameter", HISTORY_PARAMETERS, key="hist_x",
                     persist_state=PERSIST)
    y = c2.selectbox("Metric", list(HISTORY_METRICS), key="hist_y",
                     persist_state=PERSIST)
    if len(df) < 2:
        st.caption("Run at least two experiments to compare them.")
    else:
        st.altair_chart(charts.history_scatter(df, x, y, HISTORY_METRICS[y]),
                        width="stretch")


# =================================================================== main

PAGES = {
    "Dashboard": page_dashboard,
    "Run Experiment": page_run,
    "Parameter Playground": page_playground,
    "Experiment History": page_history,
}

PAGE_CSS = """
<style>
[data-testid="stMainBlockContainer"] { padding-top: 2rem; max-width: 1400px; }
</style>
"""


def main():
    st.set_page_config(page_title="QAOA Portfolio Optimization",
                       layout="wide")
    st.markdown(PAGE_CSS, unsafe_allow_html=True)

    init_state()
    show_flash()
    get_worker()  # start the simulator process early so runs start quickly

    st.markdown("## QAOA Portfolio Optimization")
    st.caption("Selecting k of n assets with the Quantum Approximate "
               "Optimization Algorithm, benchmarked against exact classical "
               "search.")

    # on_change="rerun" runs only the selected tab's code (lazy tabs);
    # binding to the URL keeps the current tab on page refresh.
    tabs = st.tabs(list(PAGES), key="tab", on_change="rerun",
                   bind="query-params")
    for tab, render in zip(tabs, PAGES.values()):
        if tab.open:
            with tab:
                render()


# Streamlit runs this file as __main__. The simulator worker process
# imports it as __mp_main__ and must not build the page.
if __name__ == "__main__":
    main()
