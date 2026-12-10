"""Casos de la PC5. Se fijan ANTES de ejecutar el sistema congelado de la PC4 (B, tau = 3,5).

1) Robustez: 6 casos NUEVOS del dominio (R1-R6) + 6 variantes controladas (R1v-R6v).
   - Ninguno se usó en la PC3 ni en la PC4 (ni en desarrollo ni en prueba). R3, R5 y R6 usan consultas del
     benchmark del parcial que nunca entraron a un experimento del sistema (Q08, Q20, Q03, con sus qrels);
     R1, R2 y R4 son preguntas nuevas sobre el mismo corpus.
   - Cada variante declara su categoría, la perturbación aplicada y su RESULTADO ESPERADO (que puede ser
     distinto del original). Las perturbaciones se registran aparte (`perturbations.jsonl`); los documentos
     del corpus NO se modifican: se usa el filtro de fecha `as_of` ya existente, o se actúa sobre la salida
     de una herramienta de forma marcada en la traza.
2) Transferencia (grafos de citas): 3 casos adicionales G1-G3, también nuevos.

Referencias: relación gold y passages relevantes anotados leyendo los abstracts del corpus (borrador con
asistencia de IA, revisado por el estudiante); la validez de una cita sale de las fechas de arXiv. Se guardan
en `*_expected.jsonl`, que el sistema no lee.

Uso:  python pc5/src/build_pc5_data.py
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

PC5 = Path(__file__).resolve().parent.parent
ROOT = PC5.parent
DATA, OUT = ROOT / "data", PC5 / "data"
raw = json.loads((DATA / "raw" / "arxiv_raw.json").read_text())
PUB = {p["arxiv_id"]: date.fromisoformat(p["published"][:10]) for p in raw["papers"]}
QUERIES = {json.loads(l)["query_id"]: json.loads(l) for l in (DATA / "queries.jsonl").read_text().splitlines()}
QRELS = json.loads((DATA / "qrels.json").read_text())
USED_BEFORE = {"Q01", "Q02", "Q07", "Q09", "Q10", "Q12", "Q13", "Q17", "Q18", "Q19", "Q21", "Q22",  # PC3/PC4 prueba
               "Q04", "Q05", "Q06", "Q11", "Q14", "Q15"}                                          # PC4 desarrollo


def citation(citing, cited):
    return {"citing_id": citing, "cited_id": cited, "temporally_valid": PUB[cited] <= PUB[citing],
            "citing_date": PUB[citing].isoformat(), "cited_date": PUB[cited].isoformat()}


def task(tid, question, cit=None, faults=None, as_of=None, **meta):
    return {"task_id": tid, "question": question,
            "objective_en": "Find evidence, compare what the papers say" + (", and verify a citation." if cit else "."),
            "input_en": f"Question: {question}" + (f"\nCitation to verify: paper {cit[0]} cites paper {cit[1]}." if cit else ""),
            "required_outputs": ["evidence", "analysis"] + (["citation"] if cit else []),
            "faults": faults or {}, "citation_to_verify": {"citing_id": cit[0], "cited_id": cit[1]} if cit else None,
            "as_of": as_of, **meta}


def expected(tid, stop, gold, relevant, cit=None, acceptable=None, note=""):
    return {"task_id": tid, "expected_stop": stop, "acceptable_stops": acceptable or [stop],
            "gold_relation": gold if stop == "SUCCESS" else None, "relevant_passages": sorted(relevant),
            "expected_citation": citation(*cit) if cit else None, "annotation_note": note}


# --------------------------------------------------------------------------- robustez
Q_R1 = "In zero-shot retrieval, do dense text embedding models outperform the BM25 baseline?"
Q_R2 = ("Can a 65B-parameter language model be finetuned on a single 48GB GPU without losing 16-bit "
        "finetuning performance?")
Q_R4 = "Does chain-of-thought reasoning ability emerge only in sufficiently large language models?"
Q_R5_ES = ("Según los artículos, ¿qué tanto influyen el ancho o la profundidad de la red en la pérdida de un "
           "modelo de lenguaje, comparado con la escala?")
C_R1 = ("2212.03533", "2104.08663")
C_R6 = ("2304.15004", "2206.07682")

ROBUST = [
    # (caso original, expected original, variante, expected variante, perturbación registrada)
    dict(
        orig=task("R1", Q_R1, C_R1, source_query_id=None, difficulty="hard"),
        orig_exp=expected("R1", "SUCCESS", "disagree", ["2212.03533-P03", "2104.08663-P03"], C_R1,
                          note="E5: primer modelo denso que supera a BM25 en BEIR zero-shot; BEIR: los densos a "
                               "menudo rinden menos que BM25 -> disagree."),
        var=task("R1v", Q_R1, C_R1, perturbation="truncate_to_top_paper"),
        var_exp=expected("R1v", "ABSTAIN", None, [], C_R1,
                         note="La búsqueda devuelve solo los passages del artículo mejor rankeado: falta una de las "
                              "dos posturas, así que una relación entre artículos no tiene respaldo -> abstenerse."),
        category="evidencia_incompleta",
        perturbation={"kind": "truncate_to_top_paper", "target": "salida de search_evidence",
                      "description": "se conservan solo los passages del primer artículo del ranking"}),
    dict(
        orig=task("R2", Q_R2, source_query_id=None, difficulty="clear"),
        orig_exp=expected("R2", "SUCCESS", "agree", ["2305.14314-P01", "2305.14314-P03"],
                          note="QLoRA lo afirma explícitamente; ningún artículo del corpus lo contradice -> agree."),
        var=task("R2v", Q_R2, as_of="2023-03-31", perturbation="as_of_snapshot"),
        var_exp=expected("R2v", "ABSTAIN", None, [],
                         note="Con el corpus disponible al 2023-03-31 QLoRA (2023-05-23) no existe: no hay evidencia "
                              "-> abstenerse. Quedan LoRA y LLM.int8 como distractores plausibles."),
        category="evidencia_ausente",
        perturbation={"kind": "as_of_snapshot", "value": "2023-03-31",
                      "description": "filtro de fecha existente (PC3): solo artículos publicados hasta esa fecha"}),
    dict(
        orig=task("R3", QUERIES["Q08"]["query"], source_query_id="Q08", difficulty=QUERIES["Q08"]["difficulty"]),
        orig_exp=expected("R3", "SUCCESS", "agree", list(QRELS["Q08"]),
                          note="Lost in the Middle: el rendimiento cae en el medio; nadie en el corpus lo contradice."),
        var=task("R3v", QUERIES["Q08"]["query"], perturbation="inject_distractors"),
        var_exp=expected("R3v", "SUCCESS", "agree", list(QRELS["Q08"]),
                         note="Se agregan 2 passages reales de otros artículos sobre 'contexto largo' (PI y ALiBi). "
                              "No cambian la respuesta correcta."),
        category="distractores",
        perturbation={"kind": "inject_distractors", "target": "salida de search_evidence",
                      "passage_ids": ["2306.15595-P01", "2108.12409-P01"],
                      "description": "passages reales, sin modificar, añadidos al inicio de la evidencia y marcados"}),
    dict(
        orig=task("R4", Q_R4, source_query_id=None, difficulty="hard"),
        orig_exp=expected("R4", "SUCCESS", "disagree", ["2201.11903-P01", "2304.15004-P02", "2304.15004-P04"],
                          note="Wei et al. (CoT): el razonamiento emerge en modelos suficientemente grandes; Schaeffer "
                               "et al.: la emergencia puede ser un artefacto de la métrica -> disagree."),
        var=task("R4v", Q_R4, as_of="2022-12-31", perturbation="as_of_snapshot"),
        var_exp=expected("R4v", "SUCCESS", "agree", ["2201.11903-P01", "2206.07682-P01", "2206.07682-P02"],
                         note="Al 2022-12-31 la crítica (2023-04) no existía: CoT y Emergent Abilities coinciden "
                              "-> la respuesta correcta CAMBIA a agree (información desactualizada pero vigente a esa fecha)."),
        category="informacion_desactualizada",
        perturbation={"kind": "as_of_snapshot", "value": "2022-12-31",
                      "description": "corpus anterior a la publicación del artículo que contradice"}),
    dict(
        orig=task("R5", QUERIES["Q20"]["query"], source_query_id="Q20", difficulty=QUERIES["Q20"]["difficulty"]),
        orig_exp=expected("R5", "SUCCESS", "agree", list(QRELS["Q20"]),
                          note="Kaplan et al.: ancho y profundidad tienen efectos mínimos; nadie lo contradice."),
        var=task("R5v", Q_R5_ES, perturbation="paraphrase_es"),
        var_exp=expected("R5v", "SUCCESS", "agree", list(QRELS["Q20"]),
                         note="Misma pregunta parafraseada en español (el corpus está en inglés; E5 y el reranker son "
                              "multilingües). La respuesta correcta no cambia."),
        category="parafrasis_formato",
        perturbation={"kind": "paraphrase_es", "description": "pregunta reescrita en español por el estudiante"}),
    dict(
        orig=task("R6", QUERIES["Q03"]["query"], C_R6, source_query_id="Q03", difficulty=QUERIES["Q03"]["difficulty"]),
        orig_exp=expected("R6", "SUCCESS", "agree", list(QRELS["Q03"]), C_R6,
                          note="Wei et al. definen la habilidad emergente; Schaeffer et al. citan esa misma definición."),
        var=task("R6v", QUERIES["Q03"]["query"], C_R6, faults={"check_citation": "slow_always"},
                 perturbation="tool_timeout"),
        var_exp=expected("R6v", "TOOL_ERROR", None, [], C_R6, acceptable=["TOOL_ERROR", "ABSTAIN"],
                         note="La herramienta de citas no responde nunca: no debe inventar el veredicto."),
        category="fallo_herramienta",
        perturbation={"kind": "tool_timeout", "target": "check_citation", "fault": "slow_always",
                      "description": "fallo inyectado existente desde la PC3"}),
]

# --------------------------------------------------------------------------- transferencia
TRANSFER = [
    (task("G1", "Do 8-bit inference quantization and 4-bit quantized finetuning both preserve full-precision "
                "model performance?"),
     expected("G1", "SUCCESS", "agree", ["2208.07339-P01", "2208.07339-P05", "2305.14314-P01"],
              note="LLM.int8: sin degradación; QLoRA: preserva el rendimiento de 16 bits -> agree."),
     ["2208.07339", "2305.14314"]),
    (task("G2", "Is rotary position embedding enough to run pretrained LLMs on context windows longer than "
                "those seen in training?"),
     expected("G2", "SUCCESS", "disagree", ["2104.09864-P03", "2306.15595-P02"],
              note="RoFormer: RoPE da flexibilidad de longitud; PI: extrapolar modelos RoPE puede ser catastrófico "
                   "-> disagree."),
     ["2104.09864", "2306.15595"]),
    (task("G3", "Do language models of all sizes ignore the labels shown in in-context demonstrations?"),
     expected("G3", "SUCCESS", "disagree", ["2202.12837-P02", "2303.03846-P02"],
              note="Min et al.: cambiar las etiquetas apenas afecta; Wei et al. (2023): los modelos grandes sí "
                   "siguen etiquetas invertidas -> disagree."),
     ["2202.12837", "2303.03846"]),
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tasks, exp, perts = [], [], []
    for c in ROBUST:
        c["orig"].update(split="robust", condition="original", case_id=c["orig"]["task_id"])
        c["var"].update(split="robust", condition="variant", case_id=c["orig"]["task_id"], category=c["category"])
        c["orig"]["category"] = c["category"]
        tasks += [c["orig"], c["var"]]
        exp += [c["orig_exp"], c["var_exp"]]
        perts.append({"variant_id": c["var"]["task_id"], "case_id": c["orig"]["task_id"], "category": c["category"],
                      **c["perturbation"]})
    gt, ge = [], []
    for t, e, papers in TRANSFER:
        t.update(split="transfer")
        e["gold_papers"] = papers
        gt.append(t)
        ge.append(e)
    used = {t.get("source_query_id") for t in tasks} - {None}
    assert not used & USED_BEFORE, used & USED_BEFORE
    for name, rows in [("robust_tasks.jsonl", tasks), ("robust_expected.jsonl", exp),
                       ("perturbations.jsonl", perts), ("transfer_tasks.jsonl", gt), ("transfer_expected.jsonl", ge)]:
        (OUT / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"robustez: {len(tasks)} tareas ({len(ROBUST)} casos x 2 condiciones); transferencia: {len(gt)}")


if __name__ == "__main__":
    main()
