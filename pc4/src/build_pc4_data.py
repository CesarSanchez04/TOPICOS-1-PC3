"""Genera los casos de la PC4 a partir del corpus y del benchmark de la PC3 (sin modificarlos).

Particiones (fijadas ANTES de ejecutar A o B en prueba):
  - Desarrollo (7 tareas, D01-D07): casos NUEVOS sobre el corpus existente. Usan consultas del parcial
    que NO estaban en la evaluación de la PC3 (Q04, Q05, Q06, Q11, Q14, Q15) y la pregunta fuera del corpus
    de desarrollo de la PC3 (RWKV). Son las únicas tareas con las que se ajusta la intervención (umbral tau).
  - Prueba (12 tareas, T01-T12): los casos reservados de la PC3 (`data/tasks.jsonl`), copiados tal cual.
    Ninguno se usa para ajustar nada. Difíciles: T01 (Q01), T03 (Q09) y T08 (Q13), etiquetadas `hard`
    en el benchmark del parcial.

Las referencias (relación gold, passages relevantes, cita esperada) se guardan en archivos aparte
(`*_expected.jsonl`) que el sistema NUNCA lee: solo los usa `evaluation` después de ejecutar.

Origen de las referencias de desarrollo: la relación gold de D01-D06 se anotó leyendo los abstracts del
corpus (borrador con asistencia de IA, revisado por el estudiante; ver README §11) (las consultas del parcial no tenían relación de referencia, solo qrels). Los passages
relevantes son los qrels del parcial. La validez de una cita sale de las fechas de arXiv.

Uso:  python pc4/src/build_pc4_data.py
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

PC4 = Path(__file__).resolve().parent.parent
ROOT = PC4.parent
DATA, OUT = ROOT / "data", PC4 / "data"

raw = json.loads((DATA / "raw" / "arxiv_raw.json").read_text())
PUB = {p["arxiv_id"]: date.fromisoformat(p["published"][:10]) for p in raw["papers"]}
QUERIES = {json.loads(l)["query_id"]: json.loads(l) for l in (DATA / "queries.jsonl").read_text().splitlines()}
QRELS = json.loads((DATA / "qrels.json").read_text())


def citation(citing: str, cited: str) -> dict:
    return {"citing_id": citing, "cited_id": cited, "temporally_valid": PUB[cited] <= PUB[citing],
            "citing_date": PUB[citing].isoformat(), "cited_date": PUB[cited].isoformat()}


# (task_id, query_id o texto libre, cita o None, relación gold, justificación de la anotación)
DEV = [
    ("D01", "Q04", ("2305.04388", "2201.11903"), "disagree",
     "Wei et al. presentan la cadena de pensamiento como razonamiento que explica el acierto; Turpin et al. muestran "
     "que esas explicaciones pueden tergiversar sistemáticamente la razón real de la predicción."),
    ("D02", "Q05", None, "disagree",
     "Wei et al. obtienen el beneficio con ejemplares few-shot; Kojima et al. lo obtienen sin ejemplares "
     "('Let's think step by step')."),
    ("D03", "Q14", ("2306.15595", "2108.12409"), "disagree",
     "ALiBi extrapola a secuencias más largas; Position Interpolation sostiene que extrapolar puede arruinar la "
     "atención y propone interpolar."),
    ("D04", "Q15", ("2205.14135", "2006.04768"), "disagree",
     "Linformer/Performer declaran eficiencia en tiempo; FlashAttention afirma que los métodos aproximados a menudo "
     "no logran aceleración real de reloj."),
    ("D05", "Q06", None, "agree",
     "Self-consistency reporta mejoras sobre la decodificación greedy de CoT; ningún artículo del corpus lo contradice."),
    ("D06", "Q11", None, "agree",
     "InstructGPT 1.3B es preferido a GPT-3 175B; ningún artículo del corpus lo contradice."),
    ("D07", "Does the RWKV recurrent architecture match transformer perplexity at scale?", None,
     "insufficient_evidence", "El corpus no contiene ningún artículo sobre RWKV (caso de desarrollo de la PC3)."),
]


def dev_rows():
    tasks, expected = [], []
    for tid, q, cit, gold, why in DEV:
        question = QUERIES[q]["query"] if q in QUERIES else q
        qid = q if q in QUERIES else None
        input_en = f"Question: {question}" + (f"\nCitation to verify: paper {cit[0]} cites paper {cit[1]}." if cit else "")
        stop = "ABSTAIN" if gold == "insufficient_evidence" else "SUCCESS"
        tasks.append({
            "task_id": tid, "split": "dev", "experiment": "pc4", "source_query_id": qid,
            "difficulty": QUERIES[qid]["difficulty"] if qid else "no_answer",
            "question": question, "objective_en": "Find evidence, compare what the papers say"
                                                  + (", and verify a citation." if cit else "."),
            "input_en": input_en, "required_outputs": ["evidence", "analysis"] + (["citation"] if cit else []),
            "faults": {}, "citation_to_verify": {"citing_id": cit[0], "cited_id": cit[1]} if cit else None,
            "as_of": None,
        })
        expected.append({
            "task_id": tid, "expected_stop": stop, "acceptable_stops": [stop],
            "gold_relation": gold if stop == "SUCCESS" else None,
            "relevant_passages": sorted(QRELS.get(qid, {})) if qid else [],
            "expected_citation": citation(*cit) if cit else None, "annotation_note": why,
        })
    return tasks, expected


def test_rows():
    """Copia exacta de los casos reservados de la PC3; solo se agrega split y dificultad."""
    tasks = [json.loads(l) for l in (DATA / "tasks.jsonl").read_text().splitlines()]
    expected = [json.loads(l) for l in (DATA / "expected_results.jsonl").read_text().splitlines()]
    for t in tasks:
        t["split"] = "test"
        t["difficulty"] = QUERIES[t["source_query_id"]]["difficulty"]
    return tasks, expected


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dt, de = dev_rows()
    tt, te = test_rows()
    assert not {t["source_query_id"] for t in dt} & {t["source_query_id"] for t in tt}, "fuga dev/test"
    for name, rows in [("dev_tasks.jsonl", dt), ("dev_expected.jsonl", de),
                       ("test_tasks.jsonl", tt), ("test_expected.jsonl", te)]:
        (OUT / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    hard = [t["task_id"] for t in tt if t["difficulty"] == "hard"]
    print(f"dev={len(dt)} test={len(tt)} test_hard={hard}")


if __name__ == "__main__":
    main()
