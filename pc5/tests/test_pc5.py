"""Pruebas funcionales de la PC5 (sin LLM ni descargas). Verifican la ingeniería, no la calidad del sistema:
perturbaciones registradas, extensión por grafo, métricas pass^3 / sin respaldo / abstención y la
coherencia de los casos declarados.

Uso:  python -m pytest -q pc5/tests
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "pc4" / "src"), str(ROOT / "pc5" / "src")]

import pandas as pd  # noqa: E402
import pytest  # noqa: E402

import pc5_system  # noqa: E402
from pc5_system import GraphExpansionRuntime, PerturbedRuntime  # noqa: E402
from tools import Observation, ToolRuntime  # noqa: E402

PB = {f"{d}-P0{i}": {"doc_id": d, "title": d, "year": 2023, "published": "2023-01-01", "text": f"{d} {i}"}
      for d in ("1111.00001", "2222.00002", "3333.00003") for i in (1, 2)}


def fake_search(passages):
    def _s(self, args, fault="none", as_of=None):
        return Observation(tool="search_evidence", status="ok",
                           data={"passages": [dict(passage_id=p, doc_id=PB[p]["doc_id"], title="t", year=2023,
                                                   published="2023-01-01") for p in passages],
                                 "max_score": 5.0, "evidence_found": True, "as_of": None})
    return _s


def bare(cls, **attrs):
    rt = cls.__new__(cls)
    rt.passages_by_id = PB
    for k, v in attrs.items():
        setattr(rt, k, v)
    return rt


def test_truncate_keeps_only_top_paper(monkeypatch):
    monkeypatch.setattr(ToolRuntime, "search_evidence", fake_search(["1111.00001-P01", "2222.00002-P01", "1111.00001-P02"]))
    rt = bare(PerturbedRuntime, perturbation={"kind": "truncate_to_top_paper"})
    obs = rt.search_evidence({"query": "q" * 10})
    assert [p["passage_id"] for p in obs.data["passages"]] == ["1111.00001-P01", "1111.00001-P02"]
    assert obs.detail["perturbation"]["before"][1] == "2222.00002-P01"     # registrada en la traza


def test_inject_distractors_prepends_real_passages(monkeypatch):
    monkeypatch.setattr(ToolRuntime, "search_evidence", fake_search(["1111.00001-P01"]))
    rt = bare(PerturbedRuntime, perturbation={"kind": "inject_distractors", "passage_ids": ["3333.00003-P01"]})
    obs = rt.search_evidence({"query": "q" * 10})
    assert [p["passage_id"] for p in obs.data["passages"]] == ["3333.00003-P01", "1111.00001-P01"]


def test_no_perturbation_is_identity(monkeypatch):
    monkeypatch.setattr(ToolRuntime, "search_evidence", fake_search(["1111.00001-P01"]))
    obs = bare(PerturbedRuntime, perturbation=None).search_evidence({"query": "q" * 10})
    assert "perturbation" not in obs.detail and len(obs.data["passages"]) == 1


class FakeReranker:
    def __init__(self, scores):
        self.scores = scores

    def predict(self, pairs, **kw):
        return [self.scores[text.split()[0]] for _, text in pairs]


def graph_rt(scores, min_score):
    rt = bare(GraphExpansionRuntime, min_score=min_score, published={}, retr=type("R", (), {"reranker": FakeReranker(scores)})())
    rt.neighbors = {"1111.00001": {"2222.00002", "3333.00003"}, "2222.00002": {"1111.00001"}, "3333.00003": {"1111.00001"}}
    rt.by_doc = {}
    for pid, p in PB.items():
        rt.by_doc.setdefault(p["doc_id"], []).append(pid)
    return rt


def test_graph_gate_blocks_low_scores(monkeypatch):
    monkeypatch.setattr(ToolRuntime, "search_evidence", fake_search(["1111.00001-P01"]))
    obs = graph_rt({"2222.00002": -0.7, "3333.00003": 3.0}, 2.0).search_evidence({"query": "q" * 10})
    assert [a[0] for a in obs.detail["graph_expansion"]["added"]] == ["3333.00003"]


def test_graph_without_gate_adds_top2(monkeypatch):
    monkeypatch.setattr(ToolRuntime, "search_evidence", fake_search(["1111.00001-P01"]))
    obs = graph_rt({"2222.00002": -0.7, "3333.00003": 3.0}, float("-inf")).search_evidence({"query": "q" * 10})
    assert {a[0] for a in obs.detail["graph_expansion"]["added"]} == {"2222.00002", "3333.00003"}
    assert len(obs.data["passages"]) == 3


def test_summary_metrics_pass3_and_denominators():
    from run_pc5 import summarize
    rows = []
    for case, succ in [("C1", [1, 1, 1]), ("C2", [1, 0, 1])]:
        for a, s in enumerate(succ, 1):
            rows.append(dict(case_id=case, condition="original", task_success=bool(s), answered=True,
                             unsupported_answer=not s, requires_abstention=False, correct_abstention=False,
                             stop_reason="SUCCESS", relation="agree", tokens=10, llm_calls=1, latency_ms=1.0))
    s, _ = summarize(pd.DataFrame(rows))
    r = s.loc["original"]
    assert r.exitos == 5 and r.ejecuciones == 6 and r.pass3_casos == 1 and r.pass3 == 0.5
    assert r.sin_respaldo == 1 and r.respondidas == 6 and pd.isna(r.tasa_abstencion_correcta)


def test_declared_cases_are_consistent():
    d = ROOT / "pc5" / "data"
    tasks = [json.loads(l) for l in (d / "robust_tasks.jsonl").read_text().splitlines()]
    exp = {json.loads(l)["task_id"]: json.loads(l) for l in (d / "robust_expected.jsonl").read_text().splitlines()}
    perts = [json.loads(l) for l in (d / "perturbations.jsonl").read_text().splitlines()]
    assert len(tasks) == 12 and len(perts) == 6
    cats = sorted(p["category"] for p in perts)
    assert cats == sorted(["evidencia_incompleta", "evidencia_ausente", "distractores", "informacion_desactualizada",
                           "parafrasis_formato", "fallo_herramienta"])
    corpus = {json.loads(l)["doc_id"]: json.loads(l) for l in (ROOT / "data" / "corpus.jsonl").read_text().splitlines()}
    pids = {p["passage_id"] for doc in corpus.values() for p in doc["passages"]}
    for e in exp.values():
        assert set(e["relevant_passages"]) <= pids
    for t in tasks:
        assert "gold_relation" not in t and "relevant_passages" not in t       # referencias fuera del sistema
