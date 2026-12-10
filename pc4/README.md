# CC0F4 - Cuarta Práctica Calificada
### ¿Vale la pena revisar dos veces solo cuando el analista duda? Verificación adaptativa en el asistente de revisión científica

**Curso:** CC0F4 - Tópicos de Ciencia de la Computación I · **Periodo:** 2026-2 · **Modalidad:** individual
**Estudiante:** César Augusto Sánchez Malaspina
**Proyecto (el mismo desde la PC1):** asistente de revisión científica que identifica acuerdos y desacuerdos entre artículos de arXiv.
**Baseline A:** workflow W0 de la PC3, commit [`e86c667`](https://github.com/CesarSanchez04/TOPICOS-1-PC3/commit/e86c667b9b457c1ab60a8f7a96ebd76e84b40868).
**Cuaderno:** [`PC4_CC0F4.ipynb`](PC4_CC0F4.ipynb) · **Diapositivas:** [`slides/PC4_CC0F4.pdf`](slides/PC4_CC0F4.pdf) · **Resultados:** [`results/`](results/)

---

## Resumen

La PC3 dejó un sistema (W0) que resolvía 6 de 12 tareas. Una de sus fallas más frecuentes era que el analista
(Qwen2.5-0.5B) respondía `agree` cuando los artículos en realidad discrepan. En esta práctica se agrega **una sola
intervención**: una **segunda evaluación de la relación, que solo se hace cuando el analista está inseguro**.
La inseguridad se mide con el margen entre las log-probabilidades de sus dos relaciones más probables.
En las 12 tareas de prueba, B resolvió **7/12 frente a 6/12** de A (gana T06 y no pierde ninguna),
pero gastó **79 % más tokens** (1 203 frente a 671 por tarea). Con la penalización predefinida λ = 0,1, B queda apenas
por encima (ΔU = +0,018). **Conservaría B con reservas:** la ventaja es una sola tarea, depende de un margen que quedó
a 0,01 del umbral y desaparece si el costo pesa más (λ > 0,127).

---

## 1. Cuello de botella elegido (evidencia de la PC3)

| Fallo de W0 en la PC3 | Tareas | ¿Lo ataca la PC4? |
|---|---|---|
| El analista dice `agree` y la referencia es `disagree` | T06, T07, T08 | **Sí** (intervención) |
| El analista devuelve JSON inválido | T02, T04 | No (afecta igual a A y B) |
| Abstención falsa: el puntaje de la búsqueda no supera el umbral | T01 | No |

El sesgo hacia `agree` venía desde el parcial (12/12 `agree`). La tabla de la PC4 propone para "Revisión científica"
la **verificación selectiva**, así que se eligió la opción **verificación adaptativa** del enunciado.

## 2. Diseño: qué cambia y qué permanece constante

```text
A (= W0 de la PC3)                                  B (= A + verificación adaptativa)
search_evidence -> [abstain si score<2,0]           search_evidence -> [abstain si score<2,0]           (igual)
-> compare_evidence (Qwen 0.5B)                     -> compare_evidence (Qwen 0.5B, idéntico)
                                                       -> señal: m = logp(1.ª relación) - logp(2.ª)       (nuevo, siempre)
                                                       -> si m < τ: verificador Qwen 1.5B puntúa las 4   (nuevo, condicional)
                                                          relaciones; si discrepa, su relación reemplaza
-> check_citation -> finish (controlador valida)    -> check_citation -> finish (controlador valida)    (igual)
```

* **Variable que cambia:** la política de verificación de la relación después de `compare_evidence`
  (`pc4/src/adaptive.py`, `AdaptiveVerificationRuntime`). Es una subclase de `ToolRuntime` que solo sobrescribe
  `compare_evidence`; no se modificó ningún archivo de `src/`.
* **Constantes:** corpus (36 artículos, SHA-256 del parcial), recuperador condición C, umbral de evidencia 2,0,
  workflow W0, controlador y `Limits` de la PC3, analista y su prompt, herramienta de citas, tareas, fallos inyectados
  y criterio de éxito (`eval_exp1` de la PC3). Todo está en [`config/experiment.json`](config/experiment.json).
* **Señal observable de incertidumbre:** con el mismo prompt del analista más el prefijo `{"relation": "`, se calcula
  la log-probabilidad de `agree / disagree / neutral / insufficient_evidence` y su margen *m*. No es una probabilidad
  calibrada; es la misma idea del margen de la Semana 12, aplicada a la salida del LLM en lugar del ranking.
* **Verificador:** `Qwen2.5-1.5B-Instruct` (rev. `989aa79`), el mismo checkpoint que usó la política W1 en la PC3.
  Decide por **decodificación restringida** (puntúa las cuatro relaciones), con el mismo prompt y la misma evidencia.
  No ve referencias ni puede citar passages nuevos.
* **Hipótesis H1 (refutable):** *en las tareas de prueba, B tiene mayor utilidad que A para λ = 0,1*.
  Quedaba refutada si B no ganaba ninguna tarea (ΔS ≤ 0) o si el costo adicional superaba el beneficio (ΔU ≤ 0).
  **H2:** *verificar solo cuando m < τ es más barato que verificar siempre y no peor en éxito.*
* **La intervención cambia dos costos a la vez** (señal y verificación) y los dos se informan por separado (§6).
  No se atribuye el efecto a uno solo.

## 3. Protocolo

| Elemento | Valor fijado antes de ejecutar la prueba |
|---|---|
| Desarrollo | 7 tareas **nuevas** sobre el mismo corpus: D01-D06 usan consultas del parcial que no estaban en la evaluación de la PC3 (CoT fiel, CoT sin ejemplares, ALiBi vs. PI, atención aproximada vs. FlashAttention, self-consistency, InstructGPT) y D07 es la pregunta fuera del corpus (RWKV) del desarrollo de la PC3 |
| Prueba | las **12 tareas reservadas de la PC3** (T01-T12), copiadas sin cambios; **3 difíciles** (T01, T03 y T08, `hard` en el benchmark del parcial), 2 de rechazo de cita, 3 con fallos inyectados y 2 de abstención |
| Referencias | en archivos aparte (`data/*_expected.jsonl`) que el sistema nunca lee; solo se leen en `evaluate` después de cada ejecución |
| Fuentes permitidas | corpus parcial-v1 (36 abstracts de arXiv) y catálogo local de fechas de arXiv |
| Modelos | analista Qwen2.5-0.5B (greedy, 220 tokens) · verificador Qwen2.5-1.5B · E5-small + Cross-Encoder del parcial; fp32, CPU (Apple M4) |
| Límites | los de la PC3: 8 pasos, 6 llamadas a herramientas, 180 s por tarea, timeouts 5 s / 60 s / 0,4 s |
| Éxito | `eval_exp1` de la PC3: `SUCCESS` + relación correcta + ≥ 1 cita con qrel ≥ 1 + cita bien verificada; si se espera otra terminación, que esté entre las aceptables (una abstención o un `TOOL_ERROR` previstos cuentan como éxito) |
| Costo principal *C* | tokens por tarea (entrada + salida de **todas** las llamadas a LLM, incluidas señal y verificación) |
| Costos secundarios | llamadas a LLM por tarea y latencia |
| *C*<sub>ref</sub> | costo medio de A en desarrollo = **811 tokens** |
| λ | **0,1**: duplicar *C*<sub>ref</sub> equivale a perder 0,1 de tasa de éxito (1 de cada 10 tareas) |
| τ | elegido solo en desarrollo: máxima *U* con λ = 0,1 en la malla {0; 0,5; ...; 5; 6}; en empate, el menor τ |

**Ajuste en desarrollo** ([`results/dev_tau_grid.csv`](results/dev_tau_grid.csv)). Se ejecutaron A y B con τ = ∞
(verifica siempre); como todo es greedy, B(τ) se obtiene exactamente de esas dos corridas. Luego se confirmó con una
corrida real de B(τ*): coincidió en las 7 tareas, tanto en éxito como en tokens ([`results/dev_confirm/prediction_check.csv`](results/dev_confirm/prediction_check.csv)).

| τ | S (dev) | C (tokens) | U<sub>0,1</sub> | verificaciones |
|---|---|---|---|---|
| 0 - 1,5 | 2/7 | 1 179 | 0,140 | 0 |
| 2,0 - 3,0 | 3/7 | 1 293 | 0,269 | 1 |
| **3,5** | **4/7** | **1 434** | **0,395** | 2 |
| 4,0 - 6,0 | 4/7 | 1 547 | 0,381 | 3 |

Se congeló **τ = 3,5** ([`config/frozen.json`](config/frozen.json)) y se hizo commit **antes** de ejecutar la prueba
(commit `9a96537`, anterior a los resultados de `results/test/`).

## 4. Resultados en prueba (12 tareas, una corrida greedy)

Archivos: [`results/test/per_task.csv`](results/test/per_task.csv), [`summary.csv`](results/test/summary.csv),
[`differences.json`](results/test/differences.json), trazas en [`traces.jsonl`](results/test/traces.jsonl).

| Métrica | A | B | B − A |
|---|---|---|---|
| Éxito *S* | **6/12** = 0,500 | **7/12** = 0,583 | **+1 tarea** (+0,083) |
| Costo medio *C* (tokens/tarea) | 671,2 | 1 203,2 | +532,0 (+79 %) |
| Llamadas a LLM por tarea | 0,75 | 1,42 | +0,67 |
| Latencia media por tarea | 3,9 s | 5,1 s | +1,2 s |
| Abstenciones (todas previstas) | 3 | 3 | 0 |
| Terminaciones de error (`INVALID_OUTPUT`, `TOOL_ERROR`) | 4 | 4 | 0 |
| Verificaciones activadas / relaciones revisadas | 0 / 0 | 2 / 2 | |
| **U (λ = 0)** = *S* | 0,500 | 0,583 | **+0,083** |
| **U (λ = 0,1)** = *S* − 0,1·*C*/811 | 0,417 | 0,435 | **+0,018** |

**A reproduce la PC3:** las 12 terminaciones, los 6 aciertos y los 671 tokens por tarea son idénticos a
`results/exp1/` de la PC3.

**λ de indiferencia:** U<sub>A</sub> = U<sub>B</sub> cuando λ\* = ΔS / (ΔC / C<sub>ref</sub>) = 0,083 / 0,656 ≈ **0,127**.
Por encima de ese valor conviene A.

**Por tarea (B):**

| Tarea | Dif. | A | B | margen *m* | ¿verifica? (τ = 3,5) | verificador | referencia |
|---|---|---|---|---|---|---|---|
| T01 | hard | ✗ ABSTAIN (falsa) | ✗ igual | — | no hay análisis | | disagree |
| T02 | clear | ✗ JSON inválido | ✗ igual | — | no | | disagree |
| T03 | hard | ✓ | ✓ | 3,82 | no | | agree |
| T04 | clear | ✗ JSON inválido | ✗ igual | — | no | | disagree |
| T05 | ambig. | ✓ | ✓ | 3,99 | no | | agree |
| **T06** | clear | ✗ agree | **✓ disagree** | **3,49** | **sí** | disagree | disagree |
| T07 | clear | ✗ agree | ✗ agree | 3,74 | no | | disagree |
| T08 | hard | ✗ agree | ✗ agree | 3,85 | no | | disagree |
| **T09** | clear | ✓ TOOL_ERROR | ✓ TOOL_ERROR | **1,04** | **sí** (costo sin beneficio) | disagree | (fallo inyectado) |
| T10 | clear | ✓ INVALID_OUTPUT | ✓ igual | — | no (análisis inválido) | | (fallo inyectado) |
| T11, T12 | no_answer | ✓ ABSTAIN | ✓ ABSTAIN | — | no | | |

En las difíciles: A 1/3, B 1/3. B no empeoró ninguna tarea.

## 5. Dos tareas analizadas con su traza

**Favorable a B: T06** (¿los retrievers densos superan a BM25 en zero-shot?; DPR frente a BEIR). El analista generó
`agree` con margen *m* = 3,49 (log-prob `agree` −0,03; `disagree` −3,52). Como 3,49 < 3,5, el verificador revisó y
eligió `disagree` (−0,41 frente a −2,48 de `agree`). La relación pasó a `disagree`, las citas del analista
(con qrel ≥ 1) se mantuvieron y la tarea cumplió el criterio. Costo: 2 415 tokens frente a 869 de A (×2,8) y 7,1 s más.
Es la única tarea que cambió de resultado, y su margen quedó **a 0,01 del umbral**: con τ = 3,0 no se habría verificado.

**Desfavorable a B: T09** (¿ICL necesita etiquetas correctas?; la herramienta de citas está caída por diseño). El analista
dudó mucho (*m* = 1,04), el verificador corrigió `agree` → `disagree`, que es la relación de referencia de Q18,
pero la tarea **igual** debía terminar en `TOOL_ERROR` porque la cita no se pudo verificar. B pagó 1 790 tokens y 5,4 s
más para el mismo resultado. La condición se evalúa antes de saber si las salidas siguientes fallarán.

**Fallos que B no corrigió.** T07 y T08 tenían la relación mal, pero su margen (3,74 y 3,85) quedó por encima de τ.
Un análisis **post-hoc exploratorio**, hecho después de la prueba y no usado para decidir, ejecutó B con τ = ∞
([`results/test_posthoc_tau_inf/`](results/test_posthoc_tau_inf/)). Verificando siempre también se obtiene 7/12,
pero con 1 457 tokens por tarea: corrige T07 y **rompe T03** (`agree` → `disagree`, incorrecto). T08 tampoco se
resuelve, porque cita un passage sin qrel. Esto muestra dos cosas: (1) el verificador 1.5B tiene su propio sesgo hacia
`disagree` (lo eligió en 5 de los 6 análisis válidos de prueba), y (2) el margen del analista separa mal los casos en prueba
(T03 `agree` = 3,82 frente a T07 `disagree` = 3,74). La puerta adaptativa funcionó más como **ahorro** (H2 se cumple:
mismo éxito con 254 tokens menos por tarea que verificar siempre) que como un detector fino de errores.

## 6. Costo de la intervención

| Componente agregado por B | Tokens/tarea (media en prueba) | Llamadas | Cuándo |
|---|---|---|---|
| Señal (0.5B, una pasada sin generar) | 393 | 6 | en todo análisis válido |
| Verificación (1.5B, una pasada sin generar) | 139 | 2 | solo si *m* < τ |
| **Total** | **532** | **8** | |

El **74 %** del costo extra viene de la señal, no del verificador. Esa señal vuelve a procesar el mismo prompt.
Se podría obtener casi gratis leyendo las log-probabilidades durante la generación del analista, pero eso sería
**otra B**, así que no se cambió después de ver la prueba. Además, los tokens no pesan igual:
un token del 1.5B cuesta unas 3 veces más cómputo que uno del 0.5B. Por eso también se informa la latencia (+1,2 s/tarea).
La latencia de A en T02 (8,7 s) incluye el calentamiento de la primera llamada; es ruido de medición.

## 7. Decisión

Con la preferencia declarada antes de probar (λ = 0,1), **conservaría B**: resuelve una tarea más, no empeora ninguna,
no altera las abstenciones ni las terminaciones de error y su costo extra queda dentro de lo que λ acepta (ΔU = +0,018).
Lo conservaría **con tres reservas**, que diría en la defensa:

1. **La ventaja es una tarea de 12.** Es la de margen 3,49 frente a τ = 3,5. Con 12 tareas y una corrida, no se puede
   generalizar ni afirmar que B sea mejor en general.
2. **Si el costo importa más (λ > 0,127), conviene A.** Con λ = 0 (solo calidad), B gana por 1/12.
3. **Los cuellos de botella más grandes siguen ahí:** JSON inválido (T02, T04) y abstención falsa (T01) afectan igual a A y B.
   Corregirlos (por ejemplo, con la reformulación de la búsqueda recomendada en la PC3) sería otra intervención,
   con su propio experimento.

Si tuviera que elegir **sin** la preferencia de λ, me quedaría con A por simplicidad: B agrega un segundo modelo
de 1,5B y una señal que, en prueba, no separó bien los errores de los aciertos.

## 8. Relación con las semanas 11 y 12

| Semana | Concepto | Dónde aparece en la PC4 |
|---|---|---|
| **11 - Coordinación, supervisor y contratos** | Un supervisor determinista decide cuándo interviene un segundo trabajador. Delegar no siempre mejora. C<sub>total</sub> = C<sub>modelo</sub> + C<sub>coordinación</sub> | El controlador (código, no LLM) decide si el verificador participa (`m < τ`). El verificador no puede citar passages no observados y su relación pasa por la misma validación final. Se informan las llamadas extra (+0,67/tarea). T09 muestra coordinación que cuesta sin aportar |
| **12 - Optimización y presupuesto** | Política adaptativa por margen (*k*<sub>B</sub> según *m* < τ); τ calibrado solo en desarrollo, empate → menor τ; utilidad *U*<sub>λ</sub> = calidad − λ·costo; λ\* de cruce; λ es una preferencia, no una constante; *test-time compute* | La misma estructura, con un margen de log-probabilidades en lugar de similitudes TF-IDF; malla de τ en desarrollo; *U* con λ = 0 y λ = 0,1; λ\* = 0,127; la verificación es cómputo adicional en inferencia asignado por dificultad |

## 9. Fuente primaria

**Snell, C., Lee, J., Xu, K. y Kumar, A. (2024).** *Scaling LLM Test-Time Compute Optimally can be More Effective than
Scaling Model Parameters.* arXiv:2408.03314 (referencia de la Lectura 12). El artículo propone asignar el cómputo de
inferencia según la dificultad estimada de cada pregunta, en vez de gastarlo igual en todas. Esa es la hipótesis de B:
gastar una verificación extra solo donde la señal indica dificultad. Nuestro resultado es coherente solo en parte.
La asignación adaptativa fue más barata que verificar siempre con el mismo éxito, pero la señal de dificultad que usamos
(el margen de un modelo de 0,5B) estima mal la dificultad en prueba. El artículo también advierte que el beneficio
depende de tener un buen estimador de dificultad y un buen verificador.
Apoyo complementario sobre usar la confianza del propio modelo como señal: Kadavath, S. et al. (2022),
*Language Models (Mostly) Know What They Know*, arXiv:2207.05221. Esa calibración se observó en modelos mucho más grandes que el nuestro.

## 10. Limitaciones

* 12 tareas de prueba y 7 de desarrollo, una corrida greedy por configuración: sin intervalos de confianza útiles.
  Una tarea mueve *S* en 0,083.
* El umbral τ = 3,5 se eligió con 2 tareas de desarrollo que activaban la verificación. Es una calibración frágil.
* Las relaciones gold de desarrollo (D01-D06) son anotaciones nuevas hechas leyendo los abstracts (ver §11).
  Las de prueba vienen del parcial.
* Cuando el verificador revisa, el texto `answer` del analista se conserva con una marca `[relation revised ...]`.
  El texto puede contradecir la relación nueva; el criterio de éxito no evalúa ese texto.
* Tokens como costo principal ignoran que los tokens del 1.5B son más caros. La latencia en CPU se midió en una sola máquina.
* El margen se calcula con una pasada aparte sobre el mismo prompt, no durante la generación. Por eso no garantiza
  que la relación de mayor log-probabilidad sea la que el analista generó (coincidió en los 9 análisis válidos de desarrollo y prueba).

## 11. Declaración de uso de IA y contribuciones

Trabajo **individual**. Se usó un asistente de IA (Claude, de Anthropic, mediante Claude Code) como apoyo para:
proponer la intervención, escribir el código de `pc4/src/` y `pc4/tests/`, redactar un borrador de las relaciones
de referencia de desarrollo D01-D06 leyendo los abstracts, ejecutar los experimentos y redactar este README y las diapositivas.
El estudiante revisó el diseño, las anotaciones, los resultados y las conclusiones, y responde por ellos en la defensa.
Todas las cifras salen de ejecuciones reales guardadas en `results/`; ningún número se escribió a mano sin una ejecución detrás.

## 12. Estructura y reproducción

```text
pc4/
├── README.md                 este documento
├── PC4_CC0F4.ipynb           cuaderno ejecutable (carga resultados; demo en vivo opcional)
├── requirements.txt          mismas versiones de la PC3
├── config/experiment.json    configuración fijada antes de probar (modelos, éxito, costo, λ, malla de τ)
├── config/frozen.json        τ* y C_ref calculados SOLO con desarrollo
├── data/                     dev_tasks / dev_expected (nuevos) · test_tasks / test_expected (= PC3)
├── src/adaptive.py           la intervención (B)
├── src/run_pc4.py            fases dev → confirm → test y demo
├── src/posthoc.py            análisis exploratorio τ = ∞ (después de la prueba)
├── src/build_pc4_data.py     genera data/
├── tests/test_adaptive.py    7 pruebas de la regla (sin LLM)
├── results/                  dev/, dev_confirm/, test/, test_posthoc_tau_inf/ (per_task, summary, trazas, run_config)
└── slides/                   PC4_CC0F4.pdf (4 diapositivas de contenido) y su generador
```

Desde la raíz del repositorio (reutiliza `src/`, `data/` y `prompts/` de la PC3 sin modificarlos):

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r pc4/requirements.txt
python -m pytest -q pc4/tests              # 7 pruebas, sin LLM
python pc4/src/build_pc4_data.py           # regenera pc4/data (idéntico)
python pc4/src/run_pc4.py dev              # ~2 min: A y B(τ=∞) en desarrollo -> config/frozen.json
python pc4/src/run_pc4.py confirm          # ~1 min: B(τ*) real en desarrollo
python pc4/src/run_pc4.py test             # ~2 min: A y B en las 12 tareas de prueba
python pc4/src/run_pc4.py demo T06         # demostración de una tarea con su traza
python pc4/src/posthoc.py                  # opcional, exploratorio
```

Los modelos se descargan de Hugging Face la primera vez (Qwen 0.5B y 1.5B, E5-small y Cross-Encoder).
Las versiones exactas, los hashes de datos, código y configuración y los límites están en cada `results/*/run_config.json`.
