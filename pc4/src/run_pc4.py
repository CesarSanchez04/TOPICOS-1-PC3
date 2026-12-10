"""Experimento de la PC4: A (W0 de la PC3) frente a B (A + verificación adaptativa).

Fases (en este orden; cada una guarda todo en pc4/results/):

  python pc4/src/run_pc4.py dev     # A y B(tau=inf) en desarrollo -> elige tau y fija C_ref (config/frozen.json)
  python pc4/src/run_pc4.py confirm # B(tau*) real en desarrollo: debe coincidir con la predicción de la fase dev
  python pc4/src/run_pc4.py test    # A y B(tau*) en las 12 tareas de prueba (exige config/frozen.json)
  python pc4/src/run_pc4.py demo T06  # una tarea con A y B, imprime la traza (para la defensa)

Las referencias (`*_expected.jsonl`) solo se leen en `evaluate`, después de ejecutar cada tarea.
"""
from __future__ import annotations

import json
import math
import platform
import sys
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

PC4 = Path(__file__).resolve().parent.parent
ROOT = PC4.parent
sys.path.insert(0, str(ROOT / "src"))   # módulos de la PC3, reutilizados sin cambios
sys.path.insert(0, str(PC4 / "src"))

import pandas as pd  # noqa: E402

from baseline import (AGENT_MODEL_ID, AGENT_MODEL_REVISION, DENSE_MODEL_ID, GENERATOR_MODEL_ID,  # noqa: E402
                      RERANKER_MODEL_ID, Generator, Retrievers, build_chunks, load_benchmark, read_jsonl,
                      sha256_file, verify_same_corpus_as_parcial)
from controller import Limits, run_task  # noqa: E402
from evaluation import eval_exp1  # noqa: E402
from tools import EVIDENCE_SCORE_THRESHOLD, ToolRuntime  # noqa: E402
from workflow import DeterministicWorkflow  # noqa: E402

from adaptive import AdaptiveVerificationRuntime  # noqa: E402

CONFIG = json.loads((PC4 / "config" / "experiment.json").read_text())
FROZEN = PC4 / "config" / "frozen.json"
RES = PC4 / "results"
BASELINE_COMMIT = CONFIG["baseline_commit"]


# ------------------------------------------------------------------ carga
def load_system():
    verify_same_corpus_as_parcial()
    documents, _q, _qr, _refs, raw, pbid = load_benchmark()
    retr = Retrievers(build_chunks(documents))
    analyst = Generator()                                        # Qwen 0.5B, el de la PC3
    verifier = Generator(AGENT_MODEL_ID, AGENT_MODEL_REVISION)   # Qwen 1.5B, el de la PC3 (W1)
    return retr, analyst, verifier, pbid, raw


def tools_for(cfg: str, system, tau: float | None):
    retr, analyst, verifier, pbid, raw = system
    if cfg == "A":
        return ToolRuntime(retr, analyst, pbid, raw)
    return AdaptiveVerificationRuntime(retr, analyst, pbid, raw, verifier, tau)


# ------------------------------------------------------------------ métricas por tarea
def llm_calls(result: dict) -> dict:
    """Llamadas reales a un LLM, leídas de la traza (una por intento del analista)."""
    analyst = signal = verifier = 0
    for s in result["trace"]:
        if s["selected_tool"] != "compare_evidence" or s["observation_status"] is None:
            continue
        analyst += max(1, s["attempts"])
        av = (s["observation_detail"] or {}).get("adaptive_verification") or {}
        signal += int(av.get("signal_computed", False))
        verifier += int(av.get("triggered", False))
    return {"llm_calls": analyst + signal + verifier, "analyst_calls": analyst,
            "signal_calls": signal, "verifier_calls": verifier}


def adaptive_info(result: dict) -> dict:
    for s in result["trace"]:
        av = (s.get("observation_detail") or {}).get("adaptive_verification")
        if av and av.get("signal_computed"):
            return {"analyst_relation": av["analyst_relation"], "analyst_margin": av["analyst_margin"],
                    "triggered": av["triggered"], "verifier_relation": av.get("verifier_relation"),
                    "verifier_margin": av.get("verifier_margin"), "revised": av["revised"],
                    "signal_tokens": av["signal_tokens_in"], "verifier_tokens": av["verifier_tokens_in"]}
    return {"analyst_relation": None, "analyst_margin": None, "triggered": False, "verifier_relation": None,
            "verifier_margin": None, "revised": False, "signal_tokens": 0, "verifier_tokens": 0}


def evaluate(result: dict, exp: dict, cfg: str, task: dict) -> dict:
    row = eval_exp1(result, exp)          # criterio de éxito de la PC3, sin cambios
    row.update(config=cfg, split=task["split"], difficulty=task.get("difficulty"), **llm_calls(result),
               **adaptive_info(result))
    return row


def run_split(split: str, configs: dict, system, log=print):
    tasks = read_jsonl(PC4 / "data" / f"{split}_tasks.jsonl")
    expected = {e["task_id"]: e for e in read_jsonl(PC4 / "data" / f"{split}_expected.jsonl")}
    limits = Limits()
    rows, results = [], []
    for cfg, tau in configs.items():
        tools = tools_for(cfg[0], system, tau)
        policy = DeterministicWorkflow()
        for task in tasks:
            r = run_task(task, policy, tools, limits, run_label=f"pc4/{split}/{cfg}")
            r["config"] = cfg
            results.append(r)
            row = evaluate(r, expected[task["task_id"]], cfg, task)   # referencias leídas DESPUÉS
            rows.append(row)
            log(f"{split} {cfg:6s} {task['task_id']} -> {r['stop_reason']:15s} ok={row['task_success']!s:5s} "
                f"rel={row['relation']} m={row['analyst_margin']} trig={row['triggered']} "
                f"tok={r['tokens']} {r['latency_ms'] / 1000:.1f}s")
    return pd.DataFrame(rows), results


# ------------------------------------------------------------------ utilidad
def summarize(per: pd.DataFrame, c_ref: float, lam: float) -> pd.DataFrame:
    out = []
    for cfg, d in per.groupby("config", sort=False):
        n, k = len(d), int(d["task_success"].sum())
        S, C = k / n, d["tokens"].mean()
        out.append({"config": cfg, "n": n, "aciertos": k, "S": round(S, 4), "C_tokens_media": round(C, 1),
                    "C_llm_calls_media": round(d["llm_calls"].mean(), 3),
                    "latencia_ms_media": round(d["latency_ms"].mean(), 1),
                    "abstenciones": int((d["stop_reason"] == "ABSTAIN").sum()),
                    "fallos_terminacion": int((~d["stop_reason"].isin(["SUCCESS", "ABSTAIN"])).sum()),
                    "verificaciones": int(d["triggered"].sum()), "revisiones": int(d["revised"].sum()),
                    "U_lambda0": round(S, 4), f"U_lambda{lam}": round(S - lam * C / c_ref, 4)})
    return pd.DataFrame(out).set_index("config")


def run_config(extra: dict) -> dict:
    return {
        "executed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "platform": platform.platform(), "python": platform.python_version(),
        "packages": {p: metadata.version(p) for p in ["torch", "transformers", "sentence-transformers",
                                                       "faiss-cpu", "rank-bm25", "pydantic"]},
        "baseline_commit": BASELINE_COMMIT, "analyst": GENERATOR_MODEL_ID,
        "verifier": f"{AGENT_MODEL_ID}@{AGENT_MODEL_REVISION}", "dense": DENSE_MODEL_ID,
        "reranker": RERANKER_MODEL_ID, "evidence_threshold": EVIDENCE_SCORE_THRESHOLD,
        "limits": Limits().__dict__,
        "sha256": {str(p.relative_to(ROOT)): sha256_file(p) for p in
                   [*sorted((PC4 / "data").glob("*.jsonl")), PC4 / "config" / "experiment.json",
                    *([FROZEN] if FROZEN.exists() else []), PC4 / "src" / "adaptive.py",
                    ROOT / "src" / "controller.py", ROOT / "src" / "workflow.py", ROOT / "src" / "tools.py",
                    ROOT / "prompts" / "rag_system.txt", ROOT / "prompts" / "rag_user.txt"]},
        **extra,
    }


def save(name: str, per: pd.DataFrame, results: list, summary: pd.DataFrame | None, extra: dict):
    d = RES / name
    d.mkdir(parents=True, exist_ok=True)
    per.to_csv(d / "per_task.csv", index=False)
    if summary is not None:
        summary.to_csv(d / "summary.csv")
    (d / "results.jsonl").write_text("".join(json.dumps({k: v for k, v in r.items() if k != "trace"},
                                                        ensure_ascii=False, default=str) + "\n" for r in results))
    (d / "traces.jsonl").write_text("".join(json.dumps(s, ensure_ascii=False, default=str) + "\n"
                                            for r in results for s in r["trace"]))
    (d / "run_config.json").write_text(json.dumps(run_config(extra), indent=1, ensure_ascii=False))


# ------------------------------------------------------------------ fases
def predict_b(per_a: pd.DataFrame, per_inf: pd.DataFrame, tau: float, exp: dict) -> pd.DataFrame:
    """B(tau) a partir de las corridas reales A y B(inf). Es exacto porque todo es greedy/determinista:
    con m < tau, B(tau) = B(inf) en esa tarea; si no, B(tau) = A + costo de la señal."""
    rows = []
    for (_, a), (_, b) in zip(per_a.iterrows(), per_inf.iterrows()):
        assert a["task_id"] == b["task_id"]
        if b["analyst_margin"] is not None and not pd.isna(b["analyst_margin"]) and b["analyst_margin"] < tau:
            r = b.copy()
        else:
            r = a.copy()
            r["tokens"] = a["tokens"] + (b["signal_tokens"] or 0)
            r["llm_calls"] = a["llm_calls"] + b["signal_calls"]
            r["triggered"], r["revised"] = False, False
        r["config"] = f"B(tau={tau})"
        rows.append(r)
    return pd.DataFrame(rows)


def phase_dev(system):
    per, results = run_split("dev", {"A": None, "B_inf": math.inf}, system)
    per_a, per_inf = per[per.config == "A"].reset_index(drop=True), per[per.config == "B_inf"].reset_index(drop=True)
    c_ref = float(per_a["tokens"].mean())        # costo de referencia: costo medio de A en DESARROLLO
    lam = CONFIG["lambda"]
    exp = {e["task_id"]: e for e in read_jsonl(PC4 / "data" / "dev_expected.jsonl")}
    grid = []
    for tau in CONFIG["tau_grid"]:
        pb = predict_b(per_a, per_inf, tau, exp)
        S, C = pb["task_success"].mean(), pb["tokens"].mean()
        grid.append({"tau": tau, "S": round(S, 4), "C": round(C, 1), "U": round(S - lam * C / c_ref, 4),
                     "verificaciones": int(pb["triggered"].sum())})
    grid = pd.DataFrame(grid)
    best_u = grid["U"].max()
    tau_star = float(grid[grid["U"] >= best_u - 1e-12]["tau"].min())   # empate -> menor tau (menor costo)
    frozen = {"tau": tau_star, "C_ref_tokens": round(c_ref, 1), "lambda": lam,
              "fixed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "rule": "max utilidad en desarrollo con lambda predefinido; empate -> menor tau",
              "dev_grid": grid.to_dict(orient="records")}
    FROZEN.write_text(json.dumps(frozen, indent=1))
    RES.mkdir(exist_ok=True)
    grid.to_csv(RES / "dev_tau_grid.csv", index=False)
    save("dev", per, results, summarize(per, c_ref, lam), {"phase": "dev", "frozen": frozen})
    print(grid.to_string(index=False))
    print(f"tau*={tau_star}  C_ref={c_ref:.1f} tokens  lambda={lam}")


def phase_confirm(system):
    fr = json.loads(FROZEN.read_text())
    per, results = run_split("dev", {f"B": fr["tau"]}, system)
    prev = pd.read_csv(RES / "dev" / "per_task.csv")
    pa, pinf = prev[prev.config == "A"].reset_index(drop=True), prev[prev.config == "B_inf"].reset_index(drop=True)
    pinf = pinf.astype(object).where(pinf.notna(), None)
    pred = predict_b(pa, pinf, fr["tau"], {})
    cmp = pd.DataFrame({"task_id": per["task_id"], "pred_success": pred["task_success"].values,
                        "real_success": per["task_success"].values, "pred_tokens": pred["tokens"].values,
                        "real_tokens": per["tokens"].values})
    cmp["match"] = (cmp.pred_success == cmp.real_success) & (cmp.pred_tokens == cmp.real_tokens)
    save("dev_confirm", per, results, summarize(per, fr["C_ref_tokens"], fr["lambda"]), {"phase": "confirm"})
    cmp.to_csv(RES / "dev_confirm" / "prediction_check.csv", index=False)
    print(cmp.to_string(index=False))


def phase_test(system):
    fr = json.loads(FROZEN.read_text())     # tau, C_ref y lambda fijados antes de la prueba
    per, results = run_split("test", {"A": None, "B": fr["tau"]}, system)
    lam = fr["lambda"]
    summary = summarize(per, fr["C_ref_tokens"], lam)
    a, b = summary.loc["A"], summary.loc["B"]
    dS, dC = b["S"] - a["S"], b["C_tokens_media"] - a["C_tokens_media"]
    diffs = {"delta_S": round(dS, 4), "delta_aciertos": int(b["aciertos"] - a["aciertos"]),
             "delta_C_tokens": round(dC, 1), "delta_C_rel": round(dC / a["C_tokens_media"], 4),
             "delta_llm_calls": round(b["C_llm_calls_media"] - a["C_llm_calls_media"], 3),
             "delta_latency_ms": round(b["latencia_ms_media"] - a["latencia_ms_media"], 1),
             "delta_U_lambda0": round(dS, 4),
             f"delta_U_lambda{lam}": round(b[f"U_lambda{lam}"] - a[f"U_lambda{lam}"], 4),
             # lambda de indiferencia: U_A = U_B  <=>  lambda* = dS / (dC / C_ref)
             "lambda_indiferencia": round(dS / (dC / fr["C_ref_tokens"]), 4) if dC else None}
    save("test", per, results, summary, {"phase": "test", "frozen": fr, "differences_B_minus_A": diffs})
    (RES / "test" / "differences.json").write_text(json.dumps(diffs, indent=1))
    print(summary.to_string())
    print(json.dumps(diffs, indent=1))


def phase_demo(system, task_id: str):
    fr = json.loads(FROZEN.read_text())
    split = "test" if task_id.startswith("T") else "dev"
    task = next(t for t in read_jsonl(PC4 / "data" / f"{split}_tasks.jsonl") if t["task_id"] == task_id)
    for cfg, tau in [("A", None), ("B", fr["tau"])]:
        r = run_task(task, DeterministicWorkflow(), tools_for(cfg, system, tau), Limits(), run_label=f"demo/{cfg}")
        print(f"\n===== {cfg}  {task_id}  stop={r['stop_reason']}  tokens={r['tokens']}  {r['latency_ms']/1000:.1f}s")
        for s in r["trace"]:
            av = (s["observation_detail"] or {}).get("adaptive_verification")
            print(f"  paso {s['step']}: {s['selected_tool']:16s} {s['thought']}")
            if av and av.get("signal_computed"):
                print(f"      analista={av['analyst_relation']} margen={av['analyst_margin']:.2f} tau={av['tau']} "
                      f"-> verifica={av['triggered']} verificador={av.get('verifier_relation')} revisada={av['revised']}")
        print("  respuesta:", json.dumps(r["final_answer"], ensure_ascii=False)[:300])


if __name__ == "__main__":
    phase = sys.argv[1]
    t0 = time.time()
    system = load_system()
    {"dev": phase_dev, "confirm": phase_confirm, "test": phase_test}.get(
        phase, lambda s: phase_demo(s, sys.argv[2]))(system)
    print(f"[{phase}] {time.time() - t0:.0f} s")
