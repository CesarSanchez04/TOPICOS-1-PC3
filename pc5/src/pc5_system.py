"""Piezas nuevas de la PC5. El sistema evaluado es B de la PC4 (commit 019d93c), CONGELADO.

- `PerturbedRuntime`: B sin cambios + perturbaciones REGISTRADAS sobre la salida de `search_evidence`
  (no se modifica ningún documento del corpus). Las perturbaciones por fecha (`as_of`) y los fallos de
  herramienta (`faults`) ya existían en la PC3 y se activan desde la tarea.
- `SamplingGenerator`: analista con muestreo (temperatura) para el ANEXO EXPLORATORIO de confiabilidad
  estocástica. No es la configuración congelada.
- `GraphExpansionRuntime`: extensión de transferencia (grafo de citas). Tras la búsqueda, agrega el mejor
  passage de hasta 2 artículos vecinos en el grafo (cita o es citado) cuyo puntaje del Cross-Encoder supere
  el MISMO umbral de evidencia del sistema (2,0). No se ajustó ningún parámetro nuevo.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from adaptive import AdaptiveVerificationRuntime
from baseline import Generator
from tools import EVIDENCE_SCORE_THRESHOLD, Observation

PC5 = Path(__file__).resolve().parent.parent
GRAPH_MAX_NEIGHBORS = 2
GRAPH_INSERT_AT = 6        # dentro de la ventana de 8 passages que W0 entrega al analista


def _passage_record(pid: str, pbid: dict) -> dict:
    p = pbid[pid]
    return {"passage_id": pid, "doc_id": p["doc_id"], "title": p["title"], "year": p["year"],
            "published": p["published"]}


class PerturbedRuntime(AdaptiveVerificationRuntime):
    """B congelado. `self.perturbation` se fija por tarea antes de ejecutarla (y se registra en la traza)."""
    perturbation: dict | None = None

    def search_evidence(self, args, fault="none", as_of=None) -> Observation:
        obs = super().search_evidence(args, fault, as_of)
        p = self.perturbation or {}
        if obs.status != "ok" or p.get("kind") not in ("truncate_to_top_paper", "inject_distractors"):
            return obs
        passages = obs.data["passages"]
        before = [x["passage_id"] for x in passages]
        if p["kind"] == "truncate_to_top_paper":
            top_doc = passages[0]["doc_id"]
            passages = [x for x in passages if x["doc_id"] == top_doc]
        else:
            inj = [_passage_record(pid, self.passages_by_id) for pid in p["passage_ids"]]
            passages = inj + [x for x in passages if x["passage_id"] not in p["passage_ids"]]
            passages = passages[:12]
        obs.data = {**obs.data, "passages": json.loads(json.dumps(passages, default=str))}
        obs.detail["perturbation"] = {"kind": p["kind"], "before": before,
                                      "after": [x["passage_id"] for x in passages], "registered_in": "perturbations.jsonl"}
        return obs


class GraphExpansionRuntime(AdaptiveVerificationRuntime):
    """B + expansión de evidencia por el grafo de citas (transferencia)."""

    def __init__(self, *a, graph: dict, min_score: float = EVIDENCE_SCORE_THRESHOLD, **kw):
        super().__init__(*a, **kw)
        self.min_score = min_score          # protocolo: 2,0. Post-hoc exploratorio: -inf (sin compuerta)
        self.neighbors: dict[str, set] = {}
        for citing, cited in graph["edges_citing_to_cited"]:
            self.neighbors.setdefault(citing, set()).add(cited)
            self.neighbors.setdefault(cited, set()).add(citing)
        self.by_doc: dict[str, list] = {}
        for pid, p in self.passages_by_id.items():
            self.by_doc.setdefault(p["doc_id"], []).append(pid)

    def search_evidence(self, args, fault="none", as_of=None) -> Observation:
        obs = super().search_evidence(args, fault, as_of)
        if obs.status != "ok" or not obs.data["passages"]:
            return obs
        t0 = time.perf_counter()
        passages = obs.data["passages"]
        docs = {x["doc_id"] for x in passages}
        cand = sorted({n for d in docs for n in self.neighbors.get(d, ())} - docs)
        if as_of is not None:
            cand = [c for c in cand if self.published[c] <= as_of]
        pairs = [(c, pid) for c in cand for pid in self.by_doc[c]]
        scores = (self.retr.reranker.predict([(args["query"], self.passages_by_id[pid]["text"]) for _, pid in pairs],
                                             batch_size=16, show_progress_bar=False) if pairs else [])
        best: dict[str, tuple] = {}
        for (c, pid), s in zip(pairs, scores):
            if c not in best or s > best[c][1]:
                best[c] = (pid, float(s))
        ranked = sorted(best.items(), key=lambda kv: (-kv[1][1], kv[0]))
        added = [(c, pid, s) for c, (pid, s) in ranked if s >= self.min_score][:GRAPH_MAX_NEIGHBORS]
        new = [_passage_record(pid, self.passages_by_id) for _, pid, _ in added]
        merged = (passages[:GRAPH_INSERT_AT] + json.loads(json.dumps(new, default=str)) + passages[GRAPH_INSERT_AT:])[:12]
        obs.data = {**obs.data, "passages": merged}
        obs.detail["graph_expansion"] = {
            "retrieved_docs": sorted(docs), "neighbor_candidates": len(cand), "reranker_pairs": len(pairs),
            "neighbor_best": [(c, pid, round(s, 3)) for c, (pid, s) in ranked[:6]],
            "added": [(c, pid, round(s, 3)) for c, pid, s in added],
            "ms": round((time.perf_counter() - t0) * 1000, 1)}
        obs.latency_ms += obs.detail["graph_expansion"]["ms"]
        return obs


class SamplingGenerator(Generator):
    """Analista Qwen 0.5B con muestreo (solo para el anexo exploratorio). La señal de B y el verificador
    usan `score_options`, que no muestrea; solo cambia la generación del JSON del analista."""

    temperature, top_p = 0.7, 0.95

    def generate_raw(self, prompt, max_new_tokens, stop_at_newline=False):
        torch = self.torch
        inputs = self.tokenizer(prompt, return_tensors="pt")
        n = int(inputs["input_ids"].shape[1])
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=True,
                                      temperature=self.temperature, top_p=self.top_p, top_k=None,
                                      repetition_penalty=1.0, pad_token_id=self.tokenizer.eos_token_id)
        new = out[0][n:]
        return {"raw_output": self.tokenizer.decode(new, skip_special_tokens=True), "prompt_tokens": n,
                "generated_tokens": int(len(new)), "generation_ms": (time.perf_counter() - t0) * 1000.0}
