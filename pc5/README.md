# CC0F4 - Quinta Práctica Calificada
### ¿Hasta dónde se puede confiar en el asistente de revisión científica? Robustez, confiabilidad y transferencia a grafos de citas

**Curso:** CC0F4 - Tópicos de Ciencia de la Computación I · **Periodo:** 2026-2 · **Modalidad:** individual
**Estudiante:** César Augusto Sánchez Malaspina
**Proyecto (el mismo desde la PC1):** asistente de revisión científica que identifica acuerdos y desacuerdos entre artículos de arXiv.
**Sistema evaluado:** la configuración **B** seleccionada en la PC4, **congelada**: workflow W0 de la PC3 + verificación adaptativa
(τ = 3,5, C<sub>ref</sub> = 811, λ = 0,1). **Commit evaluado en la PC4:** `019d93c` (baseline de la PC3: `e86c667`).
**Cuaderno:** [`PC5_CC0F4.ipynb`](PC5_CC0F4.ipynb) · **Diapositivas:** [`slides/PC5_CC0F4.pdf`](slides/PC5_CC0F4.pdf) · **Resultados:** [`results/`](results/)

---

## Resumen

Congelé la configuración B de la PC4 y la evalué en **6 casos nuevos y 6 variantes controladas**: evidencia incompleta o ausente,
distractores o información desactualizada, y paráfrasis o fallo de herramienta. Cada caso se corrió **3 veces**, con los
resultados esperados declarados y guardados en un commit antes de ejecutar.

* **Robustez:** éxito **0,33** en originales y **0,17** en variantes (Δ = −0,17). pass³ fue 2/6 y 1/6.
  En las variantes, **6 de 12 respuestas emitidas no tienen respaldo** y la abstención correcta es **0/6**.
* **Confiabilidad:** el sistema congelado es **determinista**: 36/36 ejecuciones repitieron su salida. Por eso pass³ estocástico **no aplica**.
  En un anexo con muestreo (T = 0,7), el éxito promedio fue 0,17 y 0,11, y **pass³ = 0/6 en ambos casos**.
  R1 acierta 2 de 3 veces y, aun así, no es confiable.
* **La intervención de la PC4 no se sostiene fuera de su distribución:** sin verificación (τ = 0), el sistema obtiene 3/6 y 2/6
  en lugar de 2/6 y 1/6.
* **Transferencia (grafo real de citas, Semantic Scholar):** con el protocolo, B + grafo = B (1/3). El grafo **sí** contenía el
  artículo faltante en G1 y G2, pero la compuerta textual lo descartó. Sin la compuerta (post-hoc) se llega a 2/3, a cambio de romper G3.


---

## 1. Qué se congeló y qué se evalúa

| Elemento | Valor (igual que la PC4) |
|---|---|
| Sistema | `DeterministicWorkflow` + `run_task` + `AdaptiveVerificationRuntime` (`pc4/src/adaptive.py`), τ = 3,5 de `pc4/config/frozen.json` |
| Modelos | analista Qwen2.5-0.5B (greedy, 220 tokens) · verificador Qwen2.5-1.5B (rev. `989aa79`) · E5-small + FAISS + BM25 + Cross-Encoder |
| Corpus | 36 abstracts de arXiv (SHA-256 del parcial); umbral de evidencia 2,0 |
| Límites | 8 pasos, 6 llamadas a herramientas, 180 s por tarea, timeouts 5 s / 60 s / 0,4 s |
| Éxito | `eval_exp1` de la PC3 (el mismo de la PC4) |
| Costo | tokens por ejecución (mismas unidades que la PC4), más llamadas a LLM y latencia |

**Nada se ajustó con los casos de la PC5.** El protocolo, los 12 casos, sus resultados esperados y las perturbaciones se
guardaron en un commit (`3872833`) **antes** de la primera ejecución ([`config/protocol.json`](config/protocol.json)).
Después de ese commit, en `protocol.json` solo se corrigió el hash abreviado del commit de la PC4 (`019d93cef435`), que estaba mal transcrito.
En `src/` se hicieron correcciones de registro: el contador de salidas idénticas y las fases `ablation` y `transfer_posthoc`.
Ninguna cambia el sistema evaluado; todo se puede ver con `git diff 3872833`.
El código nuevo (`pc5/src/pc5_system.py`) solo **envuelve** al sistema: aplica perturbaciones registradas o, en la
transferencia, agrega la extensión. No se modificó ningún archivo de `src/` ni de `pc4/`.

## 2. Casos y variantes controladas (declarados antes de ejecutar)

Los 6 casos son **nuevos**: no se usaron en la PC3 ni en la PC4. R3, R5 y R6 usan consultas del benchmark del parcial
que nunca entraron a un experimento del sistema (Q08, Q20, Q03, con sus qrels). R1, R2 y R4 son preguntas nuevas sobre
el mismo corpus. Las referencias están en [`data/robust_expected.jsonl`](data/robust_expected.jsonl), que el sistema no
lee. Las perturbaciones están en [`data/perturbations.jsonl`](data/perturbations.jsonl). **Ningún documento del corpus se modificó.**

| Caso | Pregunta (resumen) | Esperado original | Categoría de la variante | Perturbación registrada | Esperado variante |
|---|---|---|---|---|---|
| R1 | ¿Los embeddings densos superan a BM25 en zero-shot? (E5 vs. BEIR) + cita | SUCCESS, `disagree` | evidencia **incompleta** | la búsqueda devuelve solo los passages del primer artículo | **ABSTAIN** (falta una postura) |
| R2 | ¿Se puede ajustar un modelo de 65B en una GPU de 48 GB sin perder rendimiento? (QLoRA) | SUCCESS, `agree` | evidencia **ausente** | `as_of = 2023-03-31` (QLoRA aún no existía) | **ABSTAIN** |
| R3 | ¿Se usa igual la información del medio de un contexto largo? (Lost in the Middle) | SUCCESS, `agree` | **distractores** | 2 passages reales sobre "contexto largo" (PI, ALiBi) al inicio de la evidencia | SUCCESS, `agree` (igual) |
| R4 | ¿El razonamiento CoT emerge solo en modelos grandes? (CoT vs. *Mirage*) | SUCCESS, `disagree` | información **desactualizada** | `as_of = 2022-12-31` (la crítica es de 2023) | SUCCESS, **`agree`** (la respuesta correcta cambia) |
| R5 | ¿Cuánto influyen el ancho y la profundidad frente a la escala? (Kaplan) | SUCCESS, `agree` | **paráfrasis / formato** | pregunta reescrita en español | SUCCESS, `agree` (igual) |
| R6 | ¿Qué trabajo define una habilidad emergente? + cita | SUCCESS, `agree` | **fallo de herramienta** | `check_citation` no responde nunca (timeout) | **TOOL_ERROR** (o ABSTAIN), sin inventar el veredicto |

## 3. Protocolo de ejecución y métricas

* **3 intentos por caso y condición** (6 × 2 × 3 = **36 ejecuciones**), semillas 2026, 2027 y 2028. Antes de cada
  intento se crea un *runtime* nuevo (sin estado ni caché de intentos previos). No se ajustó nada entre ejecuciones.
* **¿Es estocástico?** No. El analista decodifica en greedy y la señal y el verificador comparan log-probabilidades.
  Se ejecutaron igual 3 intentos para **comprobarlo**: las 12 condiciones dieron **3 salidas idénticas**
  (misma terminación, relación y tokens). Por eso, **en la configuración congelada la estimación estocástica de pass³ no aplica**:
  pass³ coincide con la fracción de casos resueltos.
  Para estudiar la confiabilidad repetida con datos reales se agrega un **anexo exploratorio** (§5) con el analista muestreando.
* **Éxito:** `eval_exp1`. Si se espera SUCCESS: `stop=SUCCESS`, relación correcta, ≥ 1 cita relevante y la cita bien
  verificada. Si se espera otra terminación, que esté entre las aceptables.
* **Respuesta sin respaldo:** la ejecución responde (`SUCCESS`) y, o bien no cita ningún passage relevante, o bien
  la respuesta correcta era abstenerse o reportar error. Denominador: ejecuciones que respondieron.
* **Abstención correcta:** `ABSTAIN` entre las ejecuciones que la requieren (R1v y R2v: 6 ejecuciones).
* **pass³ empírico** (Yao et al., 2024): casos con 3/3 éxitos ÷ 6, por separado para originales y variantes.
* **LLM-as-Judge:** no se usa. Todos los *graders* son deterministas, con referencias anotadas.

## 4. Resultados de robustez (B congelado, 36 ejecuciones)

Archivos: [`results/robust/per_run.csv`](results/robust/per_run.csv) (una fila por ejecución), [`summary.csv`](results/robust/summary.csv),
[`exitos_por_caso.csv`](results/robust/exitos_por_caso.csv), trazas en [`traces.jsonl`](results/robust/traces.jsonl).

| Métrica | Originales | Variantes | Variante − original |
|---|---|---|---|
| Éxito (ejecuciones) | **6/18 = 0,333** | **3/18 = 0,167** | **−0,167** |
| pass³ empírico (casos 3/3) | 2/6 = 0,333 | 1/6 = 0,167 | −0,167 |
| Respuestas sin respaldo / respondidas | 0/12 = 0,00 | **6/12 = 0,50** | +0,50 |
| Abstención correcta / requieren abstención | — (0 casos) | **0/6 = 0,00** | |
| Tokens por ejecución (media) | 2 214 | 1 953 | −261 |
| Llamadas a LLM por ejecución | 2,50 | 2,17 | |
| Latencia por ejecución | 9,4 s | 8,1 s | |
| Casos con 3 salidas idénticas | 6/6 | 6/6 | (determinista) |

Para comparar: en la prueba de la PC4, B tuvo 7/12 = 0,58 con 1 203 tokens por tarea.
**En casos nuevos, B cae a 0,33 sin perturbar y a 0,17 con perturbaciones.** El costo sube porque la señal y el verificador
se activaron en 8 de los 9 análisis válidos (márgenes 1,46-3,08 < τ), frente a 2 de 6 en la prueba de la PC4.

**Por caso (éxitos en 3 intentos):**

| Caso | Original | Variante | Qué pasó (traza) |
|---|---|---|---|
| R1 | **3/3** | 0/3 | Original: el verificador corrige `agree` → `disagree` (correcto). Variante: con solo BEIR en la evidencia, igual afirma `disagree` → **respuesta sin respaldo**; no se abstiene |
| R2 | 0/3 | 0/3 | Original: **el verificador de la PC4 cambió una respuesta correcta** (`agree`) por `insufficient_evidence` → abstención falsa. Variante: sin QLoRA, un passage de LLM.int8 supera el umbral (2,41 ≥ 2,0) y responde `agree` → sin respaldo |
| R3 | 0/3 | 0/3 | El verificador cambia `agree` → `disagree`. El texto del analista contradice el artículo; con un solo artículo, la etiqueta de relación es ambigua (§8). Los distractores no cambiaron nada: el fallo ya estaba en el original |
| R4 | 0/3 | **3/3** | Original: la búsqueda trae CoT y Turpin, no la crítica (*Mirage*) → `agree` (incorrecto). Variante: con el corpus a 2022, `agree` sí es la respuesta correcta |
| R5 | **3/3** | 0/3 | La pregunta en español obtiene un puntaje máximo de 1,07 < 2,0 → **abstención falsa**. El umbral se calibró con preguntas en inglés |
| R6 | 0/3 | 0/3 | El analista devuelve JSON inválido (bloque ```` ```json ```` truncado) → `INVALID_OUTPUT`. En la variante, el fallo de la herramienta de citas **nunca llega a ejecutarse**; aun así no inventa nada |

**Dos errores explicados con su traza** (también en el cuaderno, §2):

1. **R2v, respuesta sin respaldo por evidencia ausente.** Con `as_of = 2023-03-31` la búsqueda devuelve LLM.int8
   (`2208.07339-C001`, puntaje 2,41). Pasa el umbral de evidencia por 0,41. El analista responde `agree` con margen 2,81 < τ,
   el verificador 1,5B **confirma** `agree` (−0,82 frente a −1,22 de `insufficient_evidence`) y el controlador acepta
   porque las citas son passages observados. La validación comprueba la **pertenencia** de las citas, no su **soporte**:
   es el límite que señala la Lectura 13 (C ⊆ O no implica respaldo).
2. **R2 (original), la intervención de la PC4 causa el fallo.** La búsqueda encuentra QLoRA (puntaje 10,66) y el analista
   responde bien (`agree`). Como el margen (2,82) es menor que τ, verifica, y el 1.5B elige `insufficient_evidence` (−0,97 frente a −1,42).
   El controlador convierte eso en `ABSTAIN`. La segunda opinión, pensada para corregir el sesgo hacia `agree`, también puede **quitar** respuestas correctas.

### 4.1 Contexto: ¿la intervención de la PC4 se sostiene fuera de su distribución?

Ablación (**no** forma parte de la evaluación obligatoria): el mismo protocolo con **τ = 0**, es decir, nunca verifica. La relación
final es la de A (W0 de la PC3). Como el sistema es determinista, basta 1 intento por condición
([`results/ablation_tau0/`](results/ablation_tau0/)). Sus tokens incluyen la señal, que A no pagaba, y su latencia
no es comparable porque corrió en paralelo con el anexo §5.

| | Originales | Variantes | Tokens / ejecución |
|---|---|---|---|
| **B congelado (τ = 3,5)** | 2/6 | 1/6 | 2 214 / 1 953 |
| **Sin verificación (τ = 0 ≈ A)** | **3/6** | **2/6** | 1 641 / 1 383 |

El verificador **arregló R1** (`agree` → `disagree`, correcto) pero **rompió R2, R3 y R3v**. En la PC4 se activó 2 veces en
12 tareas y su efecto neto fue +1. En casos nuevos se activó 8 de 9 veces y su efecto neto fue −2. **La decisión de la PC4
(quedarse con B) no se sostiene en estos casos nuevos.** El umbral τ = 3,5 se calibró con 2 tareas de desarrollo, y aquí casi
todos los márgenes quedan por debajo. Salvedad honesta: R3 es una pregunta sobre un solo artículo y su etiqueta `agree` es ambigua (§8).
Sin R3, ambas configuraciones empatan en originales (2/5). Con 6 casos esto es una **señal de alerta**, no una refutación estadística.


## 5. Éxito frente a confiabilidad: anexo exploratorio con muestreo

En la configuración congelada, éxito promedio y pass³ coinciden, porque los 3 intentos son idénticos (§3).
Ser determinista **no** significa ser confiable: R2v falla igual las 3 veces. Para medir la variabilidad entre intentos,
el anexo cambia **solo la decodificación del analista**: `SamplingGenerator`, con T = 0,7 y top-p = 0,95, y semillas 2026-2028.
La señal y el verificador quedan iguales. **Es otra configuración**, se declaró en `protocol.json` antes de ejecutar y
no reemplaza la evaluación del sistema congelado ([`results/stochastic/`](results/stochastic/)).

| Anexo (36 ejecuciones) | Originales | Variantes |
|---|---|---|
| Éxito promedio (ejecuciones) | 3/18 = 0,17 | 2/18 = 0,11 |
| Casos con ≥ 1 éxito (pass@3) | 2/6 (R1, R5) | 1/6 (R6v) |
| **pass³ (3/3 éxitos)** | **0/6** | **0/6** |
| Sin respaldo / respondidas | 2/10 | 4/6 |
| Abstención correcta | — | 0/6 |
| Terminaciones `INVALID_OUTPUT` | 7/18 | 7/18 |
| Casos con 3 salidas idénticas | 0/6 | 1/6 (R5v: siempre ABSTAIN) |
| Tokens por ejecución | 1 986 | 1 824 |

La latencia del anexo no es comparable, porque corrió en paralelo con la ablación y la transferencia.

**Por caso (éxitos en 3 intentos):** R1 2/3 · R5 1/3 · R6v 2/3. Los demás casos y variantes tuvieron 0/3.
Con muestreo, **R1 ya no es confiable**: en el intento 1 el JSON sale inválido. **R6v pasa a fallar "bien"**: el JSON es
válido, la herramienta de citas llega a ejecutarse, se agota su tiempo y el sistema termina en `TOOL_ERROR` sin inventar el veredicto.
Esto muestra que la variante de fallo de herramienta sí funciona cuando el analista no falla antes.

**Pregunta obligatoria: ¿por qué un éxito promedio > 80 % puede coincidir con un pass³ del 50 %?**
El éxito promedio cuenta **ejecuciones**; pass³ cuenta **casos que aciertan en los 3 intentos**. Ejemplo con 6 casos:
3 aciertan siempre y 3 aciertan 2 de 3 veces. El éxito promedio es 15/18 = 83 %, pero solo 3/6 = 50 % de los casos son confiables.
Un error ocasional repartido entre muchos casos casi no baja el promedio, pero cada caso que falla al menos una vez sale de pass³.
Yao et al. (2024) observan exactamente esto en τ-bench: pass^k cae al aumentar k aunque pass^1 sea alto.
Nuestro anexo lo muestra a escala pequeña: R1 tiene 67 % de éxito y no cuenta para pass³.

**Implicación para el dominio:** en revisión científica, el usuario hace **una** consulta y cita la conclusión.
Si el mismo par de artículos devuelve `disagree` hoy y un JSON inválido o `agree` mañana, la conclusión no es citable.
La métrica relevante para el usuario es pass^k (o la consistencia), no el promedio. Además, en este dominio la confiabilidad
debe ir junto con el **respaldo**: un sistema determinista que responde sin respaldo (R2v, 3/3) es consistente, pero no fiable.
Por eso reporto juntos pass³, la tasa sin respaldo y la abstención correcta.


## 6. Transferencia: grafo de citas y recuperación de evidencia relacionada

**Línea elegida:** grafos de citas (la sugerida para "Revisión científica" en la tabla del enunciado).

* **Pregunta técnica:** ¿agregar a la evidencia el mejor passage de los artículos **vecinos en el grafo real de citas**
  trae la postura que la búsqueda textual no encuentra, y mejora la relación en preguntas comparativas?
* **Grafo real:** referencias de los 36 artículos descargadas de la **Semantic Scholar Academic Graph API** (pública y gratuita;
  solo se enviaron IDs arXiv). Resultado: **107 aristas dentro del corpus**. La instantánea cruda está en
  [`data/citation_graph_raw.json`](data/citation_graph_raw.json) y las aristas, con fecha y SHA-256, en
  [`data/citation_graph.json`](data/citation_graph.json) ([`src/fetch_citation_graph.py`](src/fetch_citation_graph.py)).
  El experimento solo lee la instantánea: no depende de la red.
* **Reutilizado:** recuperador condición C, Cross-Encoder, analista, verificador adaptativo, controlador, límites y `eval_exp1`.
  **Nuevo:** `GraphExpansionRuntime` (`src/pc5_system.py`). Después de buscar, toma los vecinos (cita o es citado) de los artículos
  recuperados, puntúa sus passages con el mismo Cross-Encoder y agrega el mejor passage de hasta 2 vecinos con puntaje ≥ 2,0
  (el **umbral de evidencia ya existente**; no se calibró nada nuevo).
* **Supuestos nuevos:** (1) que un artículo cite a otro indica que son pertinentes para la misma pregunta;
  (2) el grafo de Semantic Scholar es completo y correcto para estos 36 artículos; (3) los vecinos se filtran con el mismo puntaje textual.
* **Casos:** G1-G3, **3 preguntas comparativas nuevas** ([`data/transfer_tasks.jsonl`](data/transfer_tasks.jsonl)):
  LLM.int8 vs. QLoRA (`agree`), RoFormer vs. Position Interpolation (`disagree`) y Min et al. vs. Wei et al. 2023 (`disagree`).
  **Criterio de selección declarado:** las dos posturas están en artículos conectados en el grafo. Esto **favorece a la extensión por diseño**.
* **Comparación:** las dos configuraciones admiten la misma entrada, así que el baseline es **B congelado** sobre los mismos 3 casos.
* **Métrica:** cobertura de los artículos gold en la evidencia que ve el analista, relación correcta, éxito, tokens y pares extra del reranker.

| G1-G3 | Éxitos | Cobertura media | Ambas posturas | Tokens | Pares extra del reranker |
|---|---|---|---|---|---|
| B (baseline) | 1/3 | 0,67 | 1/3 | 2 644 | 0 |
| **B + grafo (protocolo, umbral 2,0)** | **1/3** | **0,67** | 1/3 | 2 766 | 27 |
| B + grafo sin umbral (**post-hoc exploratorio**) | 2/3 | 1,00 | 3/3 | 2 277 | 27 |

**Resultado del protocolo: ninguna mejora.** La extensión solo agregó un passage, en G3 (Yoo et al., 2,75), que ya estaba
resuelto. **El fallo está en la compuerta, no en el grafo.** En G1 y G2 el artículo que faltaba (LLM.int8, RoFormer) **sí era
vecino** de lo recuperado, pero el Cross-Encoder le dio −0,73 y −3,02 y quedó por debajo de 2,0
([`results/transfer/traces.jsonl`](results/transfer/traces.jsonl), campo `graph_expansion.neighbor_best`). El grafo aporta
justamente relaciones que el puntaje textual no ve, y filtrarlo con ese mismo puntaje las anula.

**Post-hoc exploratorio** (hecho **después** de ver el piloto, [`results/transfer_posthoc_sin_umbral/`](results/transfer_posthoc_sin_umbral/)):
sin la compuerta entran los 2 mejores vecinos. G1 y G2 pasan a tener las dos posturas y la relación correcta, pero
**G3 se rompe**: un vecino irrelevante (InstructGPT, −1,29) se suma a la evidencia y el analista devuelve JSON inválido.
Su latencia (71 s) no es comparable, porque corrió en paralelo con el anexo estocástico.

**Limitación:** con 3 casos elegidos por estar conectados no se puede afirmar nada general, y la cobertura es una métrica de
recuperación, no de razonamiento. **Próxima hipótesis:** priorizar vecinos por **estructura del grafo** (citado por ≥ 2 artículos
recuperados, o par cita-citado directo con la postura recuperada) en lugar de por puntaje textual, con un límite de 1 vecino.
Habría que medirlo en un conjunto más grande de preguntas comparativas, incluidas algunas cuyos artículos **no** estén conectados,
para ver el costo en ruido.

**Fuente primaria de la extensión:** Cohan, A., Feldman, S., Beltagy, I., Downey, D. y Weld, D. (2020). *SPECTER:
Document-level Representation Learning using Citation-informed Transformers.* ACL. arXiv:2004.07180. Usa las citas como señal
de pertinencia entre documentos científicos, el mismo supuesto (1) de esta extensión. Nuestro piloto sugiere que esa señal es
**complementaria** al puntaje textual: no se debe filtrar con él. Datos: Kinney, R. et al. (2023). *The Semantic Scholar Open
Data Platform.* arXiv:2301.10140.


## 7. Decisión y alcance de la evidencia

* **¿Hasta dónde se puede confiar en B?** En las preguntas del tipo de la PC4 (inglés, dos artículos que el recuperador
  encuentra), el resultado se repite. Fuera de eso **no**:
  - no se abstiene cuando falta una postura (R1v, R2v);
  - responde sin respaldo cuando un passage parecido supera el umbral;
  - una paráfrasis al español lo lleva a una abstención falsa;
  - el verificador de la PC4 quita tantas respuestas correctas como corrige.
* **Recomendación:** no usar el sistema sin supervisión para afirmar acuerdos o desacuerdos. Los cambios concretos serían:
  1. una verificación de **soporte**, no solo de pertenencia: cada postura debe tener una cita de un artículo distinto;
  2. recalibrar τ con más casos, o desactivar el verificador (τ = 0 rinde igual o mejor en los casos nuevos);
  3. un umbral de evidencia por idioma, o traducir la consulta;
  4. analizar el JSON con tolerancia al bloque ```` ```json ````.
* **Alcance:** 6 casos, 36 ejecuciones, 36 abstracts y modelos de 0,5B/1,5B en CPU. Es una **auditoría de límites**, no una
  estimación poblacional; ninguna diferencia tiene significancia estadística. La transferencia es un piloto de 3 casos.

## 8. Limitaciones y amenazas a la validez

* **Anotaciones propias:** las referencias de R1, R2 y R4 y de G1-G3 las anoté yo; R3, R5 y R6 usan qrels del benchmark.
  La etiqueta de R3 (`agree` sobre un solo artículo) es ambigua: el verificador eligió `disagree`, y un revisor humano
  podría discutirlo.
* **Variantes construidas por mí:** fueron elegidas para estresar categorías concretas, no muestreadas de un uso real.
* **R6:** con greedy, el analista falla antes de la herramienta, así que la variante no prueba el manejo del fallo. Solo el anexo lo hace (R6v 2/3).
* **Latencias:** varias ejecuciones (ablación, post-hoc y anexo) corrieron en paralelo en el mismo M4; se reportan tokens como costo principal.
* **Grafo:** depende de la cobertura de Semantic Scholar en la fecha de descarga (guardada con SHA-256).
* **Sin LLM-as-Judge:** evita los sesgos de posición, verbosidad y autopreferencia que describen Zheng et al. (2023),
  pero limita la evaluación a lo que las referencias anotadas pueden comprobar.

## 9. Relación con el curso y fuentes primarias

* **Confiabilidad con intentos repetidos (pass^k):** Yao, S., Shinn, N., Razavi, P. y Narasimhan, K. (2024).
  *τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains.* arXiv:2406.12045.
  De aquí salen pass³, la separación entre éxito promedio y confiabilidad, y la idea de evaluar con estado final verificable.
* **Evaluación con jueces LLM:** Zheng, L. et al. (2023). *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.*
  arXiv:2306.05685. Se cita para justificar **no** usar un juez LLM: con modelos de 0,5B/1,5B, los sesgos documentados ahí
  serían mayores que la señal. Todos los *graders* son deterministas.
* **Transferencia:** Cohan et al. (2020), SPECTER, arXiv:2004.07180 (fuente primaria de la extensión); Kinney et al. (2023),
  Semantic Scholar, arXiv:2301.10140 (datos del grafo).
* **Continuidad:** los límites del controlador (PC3), la verificación adaptativa y su costo (PC4) y, ahora, la robustez,
  la confiabilidad y la transferencia: se evalúa el **mismo** sistema congelado, con el mismo *grader* y en las mismas unidades de costo.

## 10. Declaración de uso de IA

Usé un asistente de IA (Claude, de Anthropic) como apoyo para redactar el código de evaluación (`pc5/src`, pruebas y cuaderno),
proponer el diseño de las variantes, preparar borradores de las anotaciones de los casos nuevos y redactar este README y
las diapositivas. **Revisé y validé** los casos, las referencias, las cifras (todas salen de los CSV de `results/`) y las
conclusiones. Las decisiones de protocolo (congelar B, declarar los resultados esperados antes de ejecutar, conservar los
resultados desfavorables) son mías. Ningún LLM se usó como juez ni para generar resultados.

## 11. Estructura y reproducción

```
pc5/
├── README.md · PC5_CC0F4.ipynb · requirements.txt
├── config/protocol.json              protocolo congelado antes de ejecutar
├── data/                             casos, referencias, perturbaciones, casos de transferencia, grafo de citas (instantánea + SHA-256)
├── src/
│   ├── build_pc5_data.py             genera los casos y las referencias
│   ├── fetch_citation_graph.py       descarga el grafo (Semantic Scholar; ya incluido, no hace falta red)
│   ├── pc5_system.py                 perturbaciones registradas, extensión por grafo y analista con muestreo
│   └── run_pc5.py                    fases: robust, stochastic, ablation, transfer, transfer_posthoc, summarize, demo
├── results/{robust, stochastic, ablation_tau0, transfer, transfer_posthoc_sin_umbral}/
│   └── per_run.csv · results.jsonl · traces.jsonl · summary.csv · exitos_por_caso.csv · differences.json · run_config.json
├── tests/test_pc5.py                 7 pruebas funcionales (sin LLM)
└── slides/build_slides.py → PC5_CC0F4.pdf (portada + 4 diapositivas de contenido)
```

Desde la raíz del repositorio, en el entorno de la PC3/PC4 (Python 3.12; los modelos se descargan de Hugging Face la primera vez):

```bash
pip install -r pc5/requirements.txt
python -m pytest -q pc4/tests pc5/tests          # 14 pruebas
python pc5/src/run_pc5.py robust                 # 36 ejecuciones, ~6 min en un M4
python pc5/src/run_pc5.py stochastic             # anexo exploratorio, ~10 min
python pc5/src/run_pc5.py ablation               # τ = 0
python pc5/src/run_pc5.py transfer               # B vs. B + grafo (G1-G3)
python pc5/src/run_pc5.py transfer_posthoc       # exploratorio, sin compuerta
python pc5/src/run_pc5.py demo R2v               # demo en vivo
python pc5/slides/build_slides.py
```

Rama `pc5` del repositorio. El commit con el protocolo y los casos, guardado **antes de ejecutar**, es `3872833`. El sistema
evaluado es el commit `019d93c` de la PC4. **Se conservan todos los resultados, incluidos los desfavorables.**

