"""Pruebas de la verificación adaptativa (B) con modelos falsos: sin LLM ni descargas.

Verifican la regla, no la calidad: (1) no se verifica si el margen >= tau, (2) se verifica y se revisa
si el margen < tau y el verificador discrepa, (3) un análisis inválido no se toca, (4) los tokens de la
señal y de la verificación se suman al costo, (5) `insufficient_evidence` del verificador lleva a ABSTAIN.

Uso:  python -m pytest -q pc4/tests
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "pc4" / "src"))

import pytest  # noqa: E402

import adaptive  # noqa: E402
from adaptive import AdaptiveVerificationRuntime  # noqa: E402
from controller import State, build_final, StopReason  # noqa: E402
from tools import Observation, ToolRuntime  # noqa: E402

PID = "2001.08361-P03"
PBID = {PID: {"doc_id": "2001.08361", "title": "Scaling", "year": 2020, "text": "texto"}}


class FakeGen:
    def __init__(self, scores, n_tokens=100):
        self.scores, self.n, self.calls = scores, n_tokens, 0

    def chat_prompt(self, system, user):
        return system + user

    def score_options(self, prompt, options):
        self.calls += 1
        return {"scores": {o: self.scores[o] for o in options}, "prompt_tokens": self.n, "generation_ms": 1.0}


def runtime(analyst_scores, verifier_scores, tau, analyst_ok=True, monkeypatch=None):
    rt = AdaptiveVerificationRuntime.__new__(AdaptiveVerificationRuntime)
    rt.gen, rt.verifier, rt.tau = FakeGen(analyst_scores, 100), FakeGen(verifier_scores, 300), tau
    rt.rag_system, rt.rag_user, rt.passages_by_id = "S", "{query} {context}", PBID

    def fake_compare(self, args, observed_ids, fault="none"):
        if not analyst_ok:
            return Observation(tool="compare_evidence", status="error", error_kind="output_contract",
                               error_code="invalid_tool_output", tokens_in=50, tokens_out=20)
        return Observation(tool="compare_evidence", status="ok", tokens_in=50, tokens_out=20,
                           data={"relation": "agree", "answer": "Both agree.", "citations": [PID], "confidence": 0.9})
    monkeypatch.setattr(ToolRuntime, "compare_evidence", fake_compare)
    return rt


ARGS = {"question": "Do the papers agree on X?", "passage_ids": [PID]}
CONFIDENT = {"agree": -0.01, "disagree": -5.0, "neutral": -6.0, "insufficient_evidence": -7.0}   # margen 4.99
UNSURE = {"agree": -0.5, "disagree": -1.5, "neutral": -6.0, "insufficient_evidence": -7.0}       # margen 1.0
SAYS_DISAGREE = {"agree": -2.0, "disagree": -0.2, "neutral": -6.0, "insufficient_evidence": -3.0}
SAYS_INSUFF = {"agree": -2.0, "disagree": -3.0, "neutral": -6.0, "insufficient_evidence": -0.1}


def test_no_verification_when_margin_above_tau(monkeypatch):
    rt = runtime(CONFIDENT, SAYS_DISAGREE, 3.5, monkeypatch=monkeypatch)
    obs = rt.compare_evidence(ARGS, {PID})
    av = obs.detail["adaptive_verification"]
    assert not av["triggered"] and rt.verifier.calls == 0
    assert obs.data["relation"] == "agree"
    assert obs.tokens_in == 50 + 100           # analista + señal (la señal siempre se paga)


def test_verification_revises_when_margin_below_tau(monkeypatch):
    rt = runtime(UNSURE, SAYS_DISAGREE, 3.5, monkeypatch=monkeypatch)
    obs = rt.compare_evidence(ARGS, {PID})
    av = obs.detail["adaptive_verification"]
    assert av["triggered"] and av["revised"] and rt.verifier.calls == 1
    assert obs.data["relation"] == "disagree" and obs.data["citations"] == [PID]
    assert obs.tokens_in == 50 + 100 + 300 and obs.tokens_out == 20


def test_verifier_agreeing_keeps_answer(monkeypatch):
    rt = runtime(UNSURE, CONFIDENT, 3.5, monkeypatch=monkeypatch)
    obs = rt.compare_evidence(ARGS, {PID})
    assert obs.detail["adaptive_verification"]["triggered"]
    assert not obs.detail["adaptive_verification"]["revised"] and obs.data["answer"] == "Both agree."


def test_invalid_analysis_is_not_touched(monkeypatch):
    rt = runtime(UNSURE, SAYS_DISAGREE, 3.5, analyst_ok=False, monkeypatch=monkeypatch)
    obs = rt.compare_evidence(ARGS, {PID})
    assert obs.status == "error" and obs.error_kind == "output_contract"
    assert rt.gen.calls == 0 and rt.verifier.calls == 0 and obs.tokens_in == 50


def test_tau_zero_never_verifies(monkeypatch):
    rt = runtime(UNSURE, SAYS_DISAGREE, 0.0, monkeypatch=monkeypatch)
    assert not rt.compare_evidence(ARGS, {PID}).detail["adaptive_verification"]["triggered"]


def test_insufficient_from_verifier_leads_to_abstain(monkeypatch):
    rt = runtime(UNSURE, SAYS_INSUFF, 3.5, monkeypatch=monkeypatch)
    obs = rt.compare_evidence(ARGS, {PID})
    st = State(task={"task_id": "UT", "required_outputs": ["evidence", "analysis"]}, evidence=[PID], analysis=obs.data)
    stop, final, _ = build_final(st)
    assert stop == StopReason.ABSTAIN and final.relation == "insufficient_evidence"


def test_relation_scores_margin():
    out = adaptive.relation_scores(FakeGen(UNSURE), "S", "U")
    assert out["top"] == "agree" and out["margin"] == pytest.approx(1.0)
