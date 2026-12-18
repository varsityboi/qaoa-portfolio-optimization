"""Experiment orchestration: classical baseline + QAOA, with metrics.

This module has no UI dependencies. It reuses the existing pipeline
(portfolio -> qubo -> qiskit_problem -> qaoa_optimizer) and adds the
bookkeeping the dashboard needs: energy landscapes, solution quality
metrics and JSON-serialisable experiment records.
"""

import hashlib
import json
import time
from datetime import datetime, timezone
from math import comb

import numpy as np
import pandas as pd

from portfolio import (
    calculate_returns,
    calculate_expected_returns,
    calculate_covariance
)
from classical_optimizer import find_best_portfolio
from qubo import construct_qubo
from qiskit_problem import create_qiskit_problem
from qaoa_optimizer import run_qaoa, OPTIMIZERS

MIN_ASSETS = 2
MAX_ASSETS = 12  # one qubit per asset; also bounds the 2^n landscape

DEFAULT_CONFIG = {
    "num_selected": 4,
    "risk_aversion": 1.0,
    "penalty": 1.0,
    "reps": 1,
    "shots": 1024,
    "maxiter": 50,
    "optimizer": "COBYLA",
    "seed": 42,
}

TOP_SAMPLES = 15


# ---------------------------------------------------------------- data

def market_statistics(prices):
    """Return (daily_returns, expected_returns ndarray, covariance ndarray)."""
    daily_returns = calculate_returns(prices)
    expected_returns = calculate_expected_returns(daily_returns).to_numpy()
    covariance = calculate_covariance(daily_returns)
    return daily_returns, expected_returns, covariance


def data_fingerprint(prices, period):
    """Identify a price dataset so results can be tied to the data used."""
    digest = hashlib.sha1()
    digest.update(",".join(map(str, prices.columns)).encode())
    digest.update(np.ascontiguousarray(prices.to_numpy()).tobytes())
    return {
        "tickers": [str(c) for c in prices.columns],
        "period": period,
        "start": prices.index[0].strftime("%Y-%m-%d"),
        "end": prices.index[-1].strftime("%Y-%m-%d"),
        "num_days": int(len(prices)),
        "hash": digest.hexdigest()[:12],
    }


def experiment_id(data_meta, config):
    payload = json.dumps(
        {"data": data_meta["hash"], "config": config}, sort_keys=True
    )
    return hashlib.sha1(payload.encode()).hexdigest()[:10]


# ------------------------------------------------------------ helpers

def bitstring(x):
    """Asset-ordered bitstring: character i is asset i (x_i)."""
    return "".join("1" if v > 0.5 else "0" for v in x)


def portfolio_objective(x, expected_returns, covariance, risk_aversion):
    """Objective without the budget penalty: x'Σx − λ μ'x."""
    x = np.asarray(x, dtype=float)
    return float(x @ covariance @ x - risk_aversion * expected_returns @ x)


def portfolio_profile(x, expected_returns, covariance):
    """Equal-weighted annual return and volatility of a selection."""
    x = np.asarray(x, dtype=float)
    k = x.sum()
    if k == 0:
        return 0.0, 0.0
    w = x / k
    return float(expected_returns @ w), float(np.sqrt(w @ covariance @ w))


def energy_landscape(expected_returns, covariance, num_selected,
                     risk_aversion, penalty):
    """Evaluate every one of the 2^n selections.

    qubo_energy equals x'Qx + constant from construct_qubo (validated by
    qubo.validate_qubo), computed here in vectorised form.
    """
    n = len(expected_returns)
    if n > MAX_ASSETS:
        raise ValueError(f"At most {MAX_ASSETS} assets are supported.")

    index = np.arange(2 ** n)
    X = ((index[:, None] >> np.arange(n)[::-1]) & 1).astype(float)

    variance = np.einsum("ij,jk,ik->i", X, covariance, X)
    total_return = X @ expected_returns
    objective = variance - risk_aversion * total_return
    count = X.sum(axis=1)
    qubo_energy = objective + penalty * (count - num_selected) ** 2

    labels = ["".join(map(str, row)) for row in X.astype(int)]

    return pd.DataFrame({
        "bitstring": labels,
        "num_selected": count.astype(int),
        "objective": objective,
        "qubo_energy": qubo_energy,
        "feasible": count == num_selected,
        "eq_return": np.divide(total_return, count, out=np.zeros(len(count)),
                               where=count > 0),
        "eq_volatility": np.sqrt(np.divide(variance, count ** 2,
                                           out=np.zeros(len(count)),
                                           where=count > 0)),
    })


def landscape_summary(landscape):
    feasible = landscape[landscape["feasible"]]
    infeasible = landscape[~landscape["feasible"]]
    optimum = feasible["objective"].min()

    ground = landscape.loc[landscape["qubo_energy"].idxmin()]

    # Smallest P for which every invalid selection sits above the optimum:
    # objective(x) + P (|x| − k)^2 > optimum  for all invalid x.
    if len(infeasible):
        k = int(feasible["num_selected"].iloc[0])
        violation = (infeasible["num_selected"] - k) ** 2
        min_penalty = max(
            0.0, float(((optimum - infeasible["objective"]) / violation).max())
        )
    else:
        min_penalty = 0.0

    energies = np.unique(np.round(landscape["qubo_energy"].to_numpy(), 12))
    gap = float(energies[1] - energies[0]) if len(energies) > 1 else 0.0

    return {
        "num_feasible": int(len(feasible)),
        "num_states": int(len(landscape)),
        "optimum_objective": float(optimum),
        "optimum_bitstring": feasible.loc[
            feasible["objective"].idxmin(), "bitstring"],
        "ground_bitstring": ground["bitstring"],
        "ground_energy": float(ground["qubo_energy"]),
        "ground_feasible": bool(ground["feasible"]),
        "min_penalty": min_penalty,
        "spectral_gap": gap,
    }


def tickers_for(bits, tickers):
    return [t for t, b in zip(tickers, bits) if b == "1"]


# --------------------------------------------------------- experiment

def validate_config(config, num_assets):
    k = config["num_selected"]
    if not MIN_ASSETS <= num_assets <= MAX_ASSETS:
        raise ValueError(
            f"Use between {MIN_ASSETS} and {MAX_ASSETS} assets "
            f"(currently {num_assets})."
        )
    if not 1 <= k < num_assets:
        raise ValueError(
            f"Assets to select must be between 1 and {num_assets - 1}."
        )
    if config["penalty"] < 0:
        raise ValueError("The budget penalty cannot be negative.")
    if config["reps"] < 1 or config["shots"] < 1 or config["maxiter"] < 1:
        raise ValueError("Layers, shots and iterations must be positive.")
    if config["optimizer"] not in OPTIMIZERS:
        raise ValueError(f"Unknown optimizer {config['optimizer']}.")


def expected_evaluations(optimizer, maxiter):
    """Rough number of cost evaluations, used only for progress display."""
    if optimizer == "SPSA":
        return 2 * maxiter + 50  # two evaluations per step + calibration
    return maxiter


def run_experiment(expected_returns, covariance, tickers, data_meta, config,
                   on_stage=None, on_evaluation=None):
    """Run the classical baseline and QAOA for one configuration.

    on_stage(message) and on_evaluation(count, expected_energy) are optional
    progress hooks. Returns a JSON-serialisable record.
    """
    n = len(tickers)
    validate_config(config, n)

    k = config["num_selected"]
    lam = config["risk_aversion"]
    penalty = config["penalty"]

    def stage(message):
        if on_stage:
            on_stage(message)

    # Classical baseline: exhaustive search over all C(n, k) portfolios.
    stage(f"Classical baseline: exhaustive search over {comb(n, k)} "
          "valid portfolios")
    t0 = time.perf_counter()
    best, best_energy = find_best_portfolio(
        expected_returns, covariance, num_selected=k, risk_aversion=lam
    )
    classical_time = time.perf_counter() - t0

    x_opt = np.zeros(n)
    x_opt[list(best)] = 1
    opt_bits = bitstring(x_opt)

    landscape = energy_landscape(expected_returns, covariance, k, lam, penalty)
    summary = landscape_summary(landscape)

    # QUBO -> QuadraticProgram -> QAOA
    stage(f"Building QUBO with {n} binary variables (one qubit per asset)")
    Q, constant = construct_qubo(
        expected_returns, covariance,
        num_selected=k, risk_aversion=lam, penalty=penalty
    )
    problem = create_qiskit_problem(Q, constant)
    _, ising_offset = problem.to_ising()

    stage(f"Optimizing QAOA angles with {config['optimizer']} "
          f"(p = {config['reps']}, {config['shots']} shots)")
    trace = []

    def callback(eval_count, parameters, mean, metadata):
        energy = float(np.real(mean) + ising_offset)
        trace.append({"evaluation": int(eval_count), "energy": energy})
        if on_evaluation:
            on_evaluation(int(eval_count), energy)

    # Seeded starting angles (same range QAOA uses by default) so that a
    # configuration with a given seed is fully reproducible.
    initial_point = np.random.default_rng(config["seed"]).uniform(
        -2 * np.pi, 2 * np.pi, 2 * config["reps"])

    t0 = time.perf_counter()
    result = run_qaoa(
        problem,
        reps=config["reps"],
        shots=config["shots"],
        maxiter=config["maxiter"],
        optimizer=config["optimizer"],
        seed=config["seed"],
        callback=callback,
        initial_point=initial_point
    )
    qaoa_time = time.perf_counter() - t0

    # ---- QAOA solution quality
    qaoa_bits = bitstring(result.x)
    x_qaoa = np.array([int(b) for b in qaoa_bits], dtype=float)
    feasible = int(x_qaoa.sum()) == k
    qaoa_objective = portfolio_objective(
        x_qaoa, expected_returns, covariance, lam)

    feasible_objectives = landscape.loc[landscape["feasible"], "objective"]
    if feasible:
        rank = int((feasible_objectives < qaoa_objective - 1e-12).sum()) + 1
        # Normalized gap: 0 = optimal, 1 = worst valid portfolio. Robust to
        # objectives near zero, unlike a ratio to the optimum.
        spread = float(feasible_objectives.max() - best_energy)
        gap = float(qaoa_objective - best_energy) / spread \
            if spread > 0 else 0.0
    else:
        rank, gap = None, None

    energy_by_bits = dict(zip(landscape["bitstring"], landscape["qubo_energy"]))
    samples = []
    for s in result.samples:
        bits = bitstring(s.x)
        samples.append({
            "bitstring": bits,
            "probability": float(s.probability),
            "qubo_energy": float(energy_by_bits[bits]),
            "feasible": bits.count("1") == k,
            "optimal": bits == opt_bits,
        })
    prob_optimal = sum(s["probability"] for s in samples if s["optimal"])
    prob_feasible = sum(s["probability"] for s in samples if s["feasible"])
    samples.sort(key=lambda s: s["probability"], reverse=True)
    top_samples = samples[:TOP_SAMPLES]
    # Always show the optimum, even when it is rarely measured.
    top_samples += [s for s in samples[TOP_SAMPLES:] if s["optimal"]]
    for s in top_samples:
        s["tickers"] = tickers_for(s["bitstring"], tickers)

    eigen = result.min_eigen_solver_result
    parameters = {
        str(p): float(v) for p, v in (eigen.optimal_parameters or {}).items()
    }

    c_ret, c_vol = portfolio_profile(x_opt, expected_returns, covariance)
    q_ret, q_vol = portfolio_profile(x_qaoa, expected_returns, covariance)

    return {
        "id": experiment_id(data_meta, config),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data": dict(data_meta),
        "config": dict(config),
        "num_qubits": n,
        "classical": {
            "bitstring": opt_bits,
            "tickers": tickers_for(opt_bits, tickers),
            "objective": float(best_energy),
            "eq_return": c_ret,
            "eq_volatility": c_vol,
            "runtime_s": classical_time,
        },
        "qaoa": {
            "bitstring": qaoa_bits,
            "tickers": tickers_for(qaoa_bits, tickers),
            "feasible": feasible,
            "objective": qaoa_objective,
            "qubo_value": float(result.fval),
            "status": result.status.name,
            "matches_optimum": qaoa_bits == opt_bits,
            "rank": rank,
            "normalized_gap": gap,
            "prob_optimal": prob_optimal,
            "prob_feasible": prob_feasible,
            "evaluations": int(eigen.cost_function_evals or len(trace)),
            "optimal_parameters": parameters,
            "eq_return": q_ret,
            "eq_volatility": q_vol,
            "runtime_s": qaoa_time,
        },
        "landscape": {
            **summary,
            "prob_optimal_uniform": 1 / 2 ** n,
            "prob_feasible_uniform": comb(n, k) / 2 ** n,
        },
        "convergence": trace,
        "top_samples": top_samples,
    }


# ------------------------------------------------- worker process support
#
# The dashboard runs experiments in a separate process so that a native
# crash inside the simulator cannot take the web server down with it.

_progress_queue = None


def init_worker(queue):
    """ProcessPoolExecutor initializer: remember the progress queue."""
    global _progress_queue
    _progress_queue = queue


def warm_up():
    """No-op job: makes the worker import Qiskit before the first run."""
    return True


def run_experiment_in_worker(token, expected_returns, covariance, tickers,
                             data_meta, config):
    """Entry point for the worker; streams progress events to the queue."""
    queue = _progress_queue

    def on_stage(message):
        if queue is not None:
            queue.put((token, "stage", message))

    def on_evaluation(count, energy):
        if queue is not None:
            queue.put((token, "evaluation", count, energy))

    return run_experiment(expected_returns, covariance, tickers, data_meta,
                          config, on_stage=on_stage,
                          on_evaluation=on_evaluation)
