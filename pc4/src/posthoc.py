"""Análisis EXPLORATORIO post-hoc (después de la prueba; NO se usa para elegir A o B ni para cambiar tau).

Pregunta: en las tareas de prueba donde B falla, ¿falla el disparador (la señal no activó la revisión)
o falla el verificador (revisó y se equivocó)? Para eso se ejecuta B con tau = inf (siempre verifica)
sobre las mismas 12 tareas. Uso:  python pc4/src/posthoc.py
"""
import json
import math

from run_pc4 import RES, load_system, run_split, save

if __name__ == "__main__":
    per, results = run_split("test", {"B_inf": math.inf}, load_system())
    save("test_posthoc_tau_inf", per, results, None,
         {"phase": "posthoc", "nota": "exploratorio; no se usó para ninguna decisión"})
    cols = ["task_id", "stop_reason", "task_success", "analyst_relation", "analyst_margin",
            "verifier_relation", "verifier_margin", "gold_relation", "tokens"]
    print(per[cols].to_string(index=False))
    print("aciertos:", int(per.task_success.sum()), "/", len(per), " tokens media:", round(per.tokens.mean(), 1))
