"""Configuración B de la PC4: verificación adaptativa de la relación (una sola intervención).

A (baseline) = workflow W0 de la PC3 (commit e86c667), SIN cambios: `DeterministicWorkflow` + `run_task`
               + `ToolRuntime` del directorio `src/`.
B (variante) = A + `AdaptiveVerificationRuntime`, que reemplaza SOLO la herramienta `compare_evidence`:

    1. Ejecuta el analista de A exactamente igual (Qwen2.5-0.5B, mismo prompt, greedy, 220 tokens).
       Si falla (JSON inválido, timeout...), devuelve el mismo error que A y no hace nada más.
    2. Señal de incertidumbre (siempre, si el análisis es válido): con el MISMO prompt del analista
       y el prefijo `{"relation": "`, calcula la log-probabilidad de cada relación permitida y el
       margen m = logp(1.ª) - logp(2.ª). Es una pasada hacia adelante del 0.5B, sin generar texto.
    3. Condición definida antes de la prueba: si m < tau (tau elegido SOLO con desarrollo), un verificador
       (Qwen2.5-1.5B-Instruct, el mismo checkpoint que usó la política W1 de la PC3) puntúa las mismas
       cuatro relaciones con el mismo prompt y la misma evidencia (decodificación restringida).
    4. Si el verificador elige otra relación, la relación final es la del verificador. Si elige
       `insufficient_evidence`, el controlador terminará en ABSTAIN (regla ya existente en A).

Qué cambia: la política de verificación de la relación (cuándo se revisa y quién decide si hay revisión).
Qué NO cambia: corpus, recuperador, umbral de evidencia, workflow, controlador, límites, prompts,
analista, herramienta de citas, tareas, criterios de éxito y fallos inyectados.

Costos que agrega B (se registran por separado, no se atribuye el efecto a uno solo):
  - señal: 1 pasada del 0.5B por análisis válido (tokens de entrada, 0 generados);
  - verificación: 1 pasada del 1.5B solo cuando se activa (tokens de entrada, 0 generados).
Un token del 1.5B cuesta ~3x más cómputo que uno del 0.5B; por eso también se reporta la latencia.
"""
from __future__ import annotations

import time

from baseline import build_context
from tools import Observation, ToolRuntime

RELATIONS = ["agree", "disagree", "neutral", "insufficient_evidence"]
RELATION_PREFIX = '{"relation": "'


def relation_scores(gen, system: str, user: str) -> dict:
    """Log-probabilidad de cada relación como continuación del prompt del analista."""
    out = gen.score_options(gen.chat_prompt(system, user) + RELATION_PREFIX, RELATIONS)
    scores = out["scores"]
    ranked = sorted(scores, key=scores.get, reverse=True)
    return {"scores": {k: round(v, 4) for k, v in scores.items()}, "top": ranked[0],
            "margin": round(scores[ranked[0]] - scores[ranked[1]], 4),
            "prompt_tokens": out["prompt_tokens"], "ms": round(out["generation_ms"], 1)}


class AdaptiveVerificationRuntime(ToolRuntime):
    """ToolRuntime de A con `compare_evidence` + verificación adaptativa."""

    def __init__(self, retr, gen, passages_by_id, raw, verifier, tau: float):
        super().__init__(retr, gen, passages_by_id, raw)
        self.verifier, self.tau = verifier, float(tau)

    def compare_evidence(self, args: dict, observed_ids: set[str], fault: str = "none") -> Observation:
        obs = super().compare_evidence(args, observed_ids, fault)  # analista idéntico a A
        if obs.status != "ok":
            obs.detail["adaptive_verification"] = {"signal_computed": False, "reason": "análisis inválido o fallido"}
            return obs
        t0 = time.perf_counter()
        user = self.rag_user.format(query=args["question"],
                                    context=build_context(args["passage_ids"], self.passages_by_id))
        signal = relation_scores(self.gen, self.rag_system, user)
        av = {"signal_computed": True, "tau": self.tau, "analyst_relation": obs.data["relation"],
              "analyst_margin": signal["margin"], "analyst_scores": signal["scores"],
              "analyst_scored_top": signal["top"], "signal_tokens_in": signal["prompt_tokens"],
              "triggered": signal["margin"] < self.tau, "verifier_tokens_in": 0, "revised": False}
        tokens_in = signal["prompt_tokens"]
        if av["triggered"]:
            ver = relation_scores(self.verifier, self.rag_system, user)
            av.update(verifier_relation=ver["top"], verifier_margin=ver["margin"], verifier_scores=ver["scores"],
                      verifier_tokens_in=ver["prompt_tokens"])
            tokens_in += ver["prompt_tokens"]
            if ver["top"] != obs.data["relation"]:
                av["revised"] = True
                data = dict(obs.data)
                data["relation"] = ver["top"]
                data["answer"] = (f"[relation revised by adaptive verifier: {obs.data['relation']} -> {ver['top']}] "
                                  + obs.data["answer"])
                if ver["top"] == "insufficient_evidence":
                    data["citations"] = []
                obs.data = data
        av["extra_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        obs.detail["adaptive_verification"] = av
        obs.tokens_in += tokens_in
        obs.latency_ms = round(obs.latency_ms + av["extra_ms"], 2)
        return obs
