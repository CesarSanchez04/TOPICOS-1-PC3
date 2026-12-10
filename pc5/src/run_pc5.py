"""Experimentos de la PC5 sobre la configuración congelada de la PC4 (B, tau = 3,5, commit 019d93c).

  python pc5/src/run_pc5.py robust       # 6 casos x 2 condiciones x 3 intentos = 36 ejecuciones (B congelado)
  python pc5/src/run_pc5.py stochastic   # ANEXO exploratorio: mismo protocolo con el analista muestreando (36)
  python pc5/src/run_pc5.py transfer     # B frente a B + grafo de citas en G1-G3
  python pc5/src/run_pc5.py demo R4v     # una tarea con su traza (para la defensa)

Cada intento: semilla distinta registrada, runtime NUEVO (sin estado de intentos previos) y la misma tarea.
Las referencias (`*_expected.jsonl`) solo se leen después de ejecutar cada tarea.
"""
from __future__ import annotations

import json
import platform
import sys
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

PC5 = Path(__file__).resolve().parent.parent
ROOT = PC5.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "pc4" / "src"), str(PC5 / "src")]

import pandas as pd  # noqa: E402

from baseline import Generator, read_jsonl, sha256_file  # noqa: E402
from controller import Limits, run_task  # noqa: E402
from evaluation import eval_exp1  # noqa: E402
from workflow import DeterministicWorkflow  # noqa: E402
from run_pc4 import adaptive_info, llm_calls, load_system  # noqa: E402  (reutilizado de la PC4)

from pc5_system import GraphExpansionRuntime, PerturbedRuntime, SamplingGenerator  # noqa: E402

FROZEN = json.loads((ROOT / "pc4" / "config" / "frozen.json").read_text())
TAU = FROZEN["tau"]
PC4_COMMIT = "019d93c"
SEEDS = [2026, 2027, 2028]
RES = PC5 / "results"


def env(extra):
    return {"executed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "platform": platform.platform(), "python": platform.python_version(),
            "packages": {p: metadata.version(p) for p in ["torch", "transformers", "sentence-transformers",
                                                           "faiss-cpu", "pydantic"]},
            "frozen_config": {"commit_pc4": PC4_COMMIT, **{k: FROZEN[k] for k in ("tau", "C_ref_tokens", "lambda")}},
            "limits": Limits().__dict__,
            "sha256": {str(p.relative_to(ROOT)): sha256_file(p) for p in
                       [*sorted((PC5 / "data").glob("*.json*")), ROOT / "pc4" / "src" / "adaptive.py",
                        ROOT / "pc4" / "config" / "frozen.json", PC5 / "src" / "pc5_system.py",
                        ROOT / "src" / "controller.py", ROOT / "src" / "tools.py"]},
            **extra}


def save(name, per, results, extra):
    d = RES / name
    d.mkdir(parents=True, exist_ok=True)
    per.to_csv(d / "per_run.csv", index=False)
    (d / "results.jsonl").write_text("".join(json.dumps({k: v for k, v in r.items() if k != "trace"},
                                                        ensure_ascii=False, default=str) + "\n" for r in results))
    (d / "traces.jsonl").write_text("".join(json.dumps(s, ensure_ascii=False, default=str) + "\n"
                                            for r in results for s in r["trace"]))
    (d / "run_config.json").write_text(json.dumps(env(extra), indent=1, ensure_ascii=False))


def evaluate(r, exp, task, attempt, seed):
    row = eval_exp1(r, exp)
    answered = r["stop_reason"] == "SUCCESS"
    if exp["expected_stop"] == "SUCCESS":
        unsupported = answered and not row["evidence_supported"]
    else:
        unsupported = answered            # respondió cuando la respuesta correcta era abstenerse / reportar error
    row.update(case_id=task.get("case_id", task["task_id"]), condition=task.get("condition"),
               category=task.get("category"), attempt=attempt, seed=seed, answered=answered,
               unsupported_answer=unsupported, requires_abstention=exp["expected_stop"] == "ABSTAIN",
               correct_abstention=(exp["expected_stop"] == "ABSTAIN" and r["stop_reason"] == "ABSTAIN"),
               **llm_calls(r), **adaptive_info(r))
    return row


def run_robust(system, analyst_override=None, label="robust", tau=None, seeds=None):
    import torch
    retr, analyst, verifier, pbid, raw = system
    gen = analyst_override or analyst
    tasks = read_jsonl(PC5 / "data" / "robust_tasks.jsonl")
    exp = {e["task_id"]: e for e in read_jsonl(PC5 / "data" / "robust_expected.jsonl")}
    perts = {p["variant_id"]: p for p in read_jsonl(PC5 / "data" / "perturbations.jsonl")}
    rows, results = [], []
    tau = TAU if tau is None else tau
    for attempt, seed in enumerate(seeds or SEEDS, start=1):
        for task in tasks:
            torch.manual_seed(seed)                               # semilla registrada por intento
            rt = PerturbedRuntime(retr, gen, pbid, raw, verifier, tau)   # runtime nuevo: estado inicial
            rt.perturbation = perts.get(task["task_id"])
            r = run_task(task, DeterministicWorkflow(), rt, Limits(), run_label=f"pc5/{label}/a{attempt}")
            r.update(attempt=attempt, seed=seed)
            results.append(r)
            row = evaluate(r, exp[task["task_id"]], task, attempt, seed)
            rows.append(row)
            print(f"{label} a{attempt} {task['task_id']:4s} -> {r['stop_reason']:15s} ok={row['task_success']!s:5s} "
                  f"rel={row['relation']} m={row['analyst_margin']} trig={row['triggered']} tok={r['tokens']}", flush=True)
    return pd.DataFrame(rows), results


def summarize(per: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    out = []
    for cond, d in per.groupby("condition", sort=False):
        by_case = d.groupby("case_id")["task_success"].agg(["sum", "count"])
        ans, abst = d[d.answered], d[d.requires_abstention]
        sig = d.assign(sig=d.stop_reason + "|" + d.relation.fillna("-").astype(str) + "|" + d.tokens.astype(str))
        det = sig.groupby("case_id")["sig"].nunique()
        out.append({
            "condicion": cond, "ejecuciones": len(d), "casos": by_case.shape[0],
            "exitos": int(d.task_success.sum()), "tasa_exito": round(d.task_success.mean(), 4),
            "pass3_casos": int((by_case["sum"] == by_case["count"]).sum()),
            "pass3": round((by_case["sum"] == by_case["count"]).mean(), 4),
            "respondidas": len(ans), "sin_respaldo": int(ans.unsupported_answer.sum()),
            "tasa_sin_respaldo": round(ans.unsupported_answer.mean(), 4) if len(ans) else None,
            "requieren_abstencion": len(abst), "abstencion_correcta": int(abst.correct_abstention.sum()),
            "tasa_abstencion_correcta": round(abst.correct_abstention.mean(), 4) if len(abst) else None,
            "tokens_media": round(d.tokens.mean(), 1), "llm_calls_media": round(d.llm_calls.mean(), 3),
            "latencia_ms_media": round(d.latency_ms.mean(), 1),
            "casos_con_3_salidas_identicas": int((det == 1).sum()),
        })
    s = pd.DataFrame(out).set_index("condicion")
    cases = per.pivot_table(index="case_id", columns="condition", values="task_success", aggfunc="sum")
    return s, cases


def phase_robust(system, stochastic=False):
    name = "stochastic" if stochastic else "robust"
    override = None
    if stochastic:
        from baseline import GENERATOR_MODEL_ID
        override = SamplingGenerator(GENERATOR_MODEL_ID)
    per, results = run_robust(system, override, name)
    s, cases = summarize(per)
    diff = {"delta_tasa_exito_variante_menos_original":
            round(s.loc["variant", "tasa_exito"] - s.loc["original", "tasa_exito"], 4),
            "delta_pass3": round(s.loc["variant", "pass3"] - s.loc["original", "pass3"], 4)}
    save(name, per, results, {"phase": name, "seeds": SEEDS, "differences": diff,
                              "analyst_sampling": ({"temperature": SamplingGenerator.temperature,
                                                    "top_p": SamplingGenerator.top_p} if stochastic else "greedy")})
    s.to_csv(RES / name / "summary.csv")
    cases.to_csv(RES / name / "exitos_por_caso.csv")
    (RES / name / "differences.json").write_text(json.dumps(diff, indent=1))
    print(s.T.to_string())
    print(cases.to_string())
    print(diff)


def phase_ablation(system):
    """Contexto, no es parte de la evaluación obligatoria: tau = 0 nunca verifica (= relación de A, PC3).
    Determinista: 1 intento. Los tokens incluyen la señal (que A no paga), así que el costo NO es el de A."""
    per, results = run_robust(system, label="ablation_tau0", tau=0.0, seeds=[2026])
    s, cases = summarize(per)
    save("ablation_tau0", per, results, {"phase": "ablation_tau0", "nota": "tau=0: sin verificación; contexto"})
    s.to_csv(RES / "ablation_tau0" / "summary.csv")
    print(s.T.to_string())


def phase_transfer(system, posthoc=False):
    retr, analyst, verifier, pbid, raw = system
    graph = json.loads((PC5 / "data" / "citation_graph.json").read_text())
    tasks = read_jsonl(PC5 / "data" / "transfer_tasks.jsonl")
    exp = {e["task_id"]: e for e in read_jsonl(PC5 / "data" / "transfer_expected.jsonl")}
    rows, results = [], []
    cfgs = ["B+grafo_sin_umbral"] if posthoc else ["B", "B+grafo"]
    for cfg in cfgs:
        for task in tasks:
            rt = (PerturbedRuntime(retr, analyst, pbid, raw, verifier, TAU) if cfg == "B" else
                  GraphExpansionRuntime(retr, analyst, pbid, raw, verifier, TAU, graph=graph,
                                        min_score=float("-inf") if posthoc else 2.0))
            r = run_task(task, DeterministicWorkflow(), rt, Limits(), run_label=f"pc5/transfer/{cfg}")
            r["config"] = cfg
            results.append(r)
            e = exp[task["task_id"]]
            row = eval_exp1(r, e)
            ev_docs = {pbid[p]["doc_id"] for p in r["state"]["evidence"][:8]}   # lo que ve el analista
            ge = next((s["observation_detail"].get("graph_expansion") for s in r["trace"]
                       if s["selected_tool"] == "search_evidence" and s["observation_detail"]), None)
            row.update(config=cfg, gold_papers=e["gold_papers"],
                       coverage=len(ev_docs & set(e["gold_papers"])) / len(e["gold_papers"]),
                       both_sides=set(e["gold_papers"]) <= ev_docs, evidence_docs=sorted(ev_docs),
                       graph_added=(ge or {}).get("added"), reranker_pairs_extra=(ge or {}).get("reranker_pairs", 0),
                       **llm_calls(r), **adaptive_info(r))
            rows.append(row)
            print(f"{cfg:8s} {task['task_id']} -> {r['stop_reason']:15s} ok={row['task_success']} rel={row['relation']} "
                  f"gold={e['gold_relation']} cov={row['coverage']} added={row['graph_added']} tok={r['tokens']}", flush=True)
    per = pd.DataFrame(rows)
    summ = per.groupby("config", sort=False).agg(exitos=("task_success", "sum"), cobertura_media=("coverage", "mean"),
                                                 ambos_lados=("both_sides", "sum"),
                                                 relacion_correcta=("relation_correct", "sum"),
                                                 tokens_media=("tokens", "mean"), latencia_ms_media=("latency_ms", "mean"),
                                                 pares_reranker_extra=("reranker_pairs_extra", "mean"))
    name = "transfer_posthoc_sin_umbral" if posthoc else "transfer"
    save(name, per, results, {"phase": name, "nota": ("EXPLORATORIO post-hoc: se quitó la compuerta del "
                              "Cross-Encoder después de ver el piloto" if posthoc else "protocolo declarado"), "graph_source": graph["source"],
                                    "graph_retrieved_at": graph["retrieved_at"], "graph_edges": len(graph["edges_citing_to_cited"])})
    summ.to_csv(RES / name / "summary.csv")
    print(summ.to_string())


def phase_demo(system, tid):
    retr, analyst, verifier, pbid, raw = system
    split = "transfer" if tid.startswith("G") else "robust"
    task = next(t for t in read_jsonl(PC5 / "data" / f"{split}_tasks.jsonl") if t["task_id"] == tid)
    perts = {p["variant_id"]: p for p in read_jsonl(PC5 / "data" / "perturbations.jsonl")}
    rt = PerturbedRuntime(retr, analyst, pbid, raw, verifier, TAU)
    rt.perturbation = perts.get(tid)
    r = run_task(task, DeterministicWorkflow(), rt, Limits(), run_label="demo")
    print(f"\n===== B congelado  {tid}  ({task.get('category')})  stop={r['stop_reason']}  tokens={r['tokens']}")
    print("pregunta:", task["question"], "| as_of:", task.get("as_of"), "| perturbación:", perts.get(tid, {}).get("kind"))
    for s in r["trace"]:
        d = s["observation_detail"] or {}
        print(f"  paso {s['step']}: {s['selected_tool']:16s} {s['thought']}  [{s['observation_status']} {s['observation_error'] or ''}]")
        if "perturbation" in d:
            print("      perturbación:", d["perturbation"]["before"], "->", d["perturbation"]["after"])
        av = d.get("adaptive_verification")
        if av and av.get("signal_computed"):
            print(f"      analista={av['analyst_relation']} m={av['analyst_margin']:.2f} verifica={av['triggered']} "
                  f"verificador={av.get('verifier_relation')}")
    print("  respuesta:", json.dumps(r["final_answer"], ensure_ascii=False)[:400])


if __name__ == "__main__":
    t0 = time.time()
    phase = sys.argv[1]
    if phase == "summarize":          # recalcula resúmenes desde per_run.csv, sin volver a ejecutar
        name = sys.argv[2]
        s, cases = summarize(pd.read_csv(RES / name / "per_run.csv"))
        s.to_csv(RES / name / "summary.csv")
        cases.to_csv(RES / name / "exitos_por_caso.csv")
        print(s.T.to_string())
        sys.exit(0)
    system = load_system()
    if phase == "robust":
        phase_robust(system)
    elif phase == "stochastic":
        phase_robust(system, stochastic=True)
    elif phase == "transfer":
        phase_transfer(system)
    elif phase == "ablation":
        phase_ablation(system)
    elif phase == "transfer_posthoc":
        phase_transfer(system, posthoc=True)
    else:
        phase_demo(system, sys.argv[2])
    print(f"[{phase}] {time.time() - t0:.0f} s")
