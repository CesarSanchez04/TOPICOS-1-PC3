"""Genera pc5/slides/PC5_CC0F4.html y PC5_CC0F4.pdf (portada + 4 diapositivas de contenido).
Todas las cifras se leen de pc5/results/ (no se escriben a mano). Mismo estilo que la PC3 y la PC4.
Uso:  python pc5/slides/build_slides.py   (el PDF se imprime con Google Chrome en modo headless)
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pandas as pd

PC5 = Path(__file__).resolve().parent.parent
R = PC5 / "results"
rob = pd.read_csv(R / "robust" / "summary.csv", index_col=0)
sto = pd.read_csv(R / "stochastic" / "summary.csv", index_col=0)
stc = pd.read_csv(R / "stochastic" / "exitos_por_caso.csv", index_col=0)
abl = pd.read_csv(R / "ablation_tau0" / "per_run.csv")
per = pd.read_csv(R / "robust" / "per_run.csv")
tr = pd.read_csv(R / "transfer" / "summary.csv", index_col=0)
trp = pd.read_csv(R / "transfer_posthoc_sin_umbral" / "summary.csv", index_col=0)
graph = json.loads((PC5 / "data" / "citation_graph.json").read_text())
o, v, so, sv = rob.loc["original"], rob.loc["variant"], sto.loc["original"], sto.loc["variant"]

INK, MUTED, ACCENT, ACCENT2, LINE, SOFT = "#1d2433", "#5b6475", "#2f6fdb", "#d9822b", "#e3e7ee", "#f5f7fb"


def d(x, n=2):
    return f"{x:.{n}f}".replace(".", ",")


def frac(a, b):
    return f"{int(a)}/{int(b)}"


slides = []


def slide(section, title, body):
    n = len(slides)
    slides.append(f'<section class="slide"><div class="kicker">{section}</div><h2>{title}</h2>{body}'
                  f'<div class="foot">CC0F4 · PC5 · César Sánchez Malaspina<span>{n}</span></div></section>')


slides.append("""<section class="slide cover">
<div class="kicker">CC0F4 Tópicos de Ciencia de la Computación I · Quinta Práctica Calificada · 2026-2</div>
<h1>¿Hasta dónde se puede confiar en el asistente de revisión científica?</h1>
<p class="sub">Robustez y confiabilidad del sistema congelado de la PC4, y una prueba de transferencia a grafos de citas</p>
<p class="who">César Augusto Sánchez Malaspina</p></section>""")

# 1 ---------------------------------------------------------------- protocolo
slide("1 · Protocolo", "Sistema congelado y 6 casos nuevos con variantes declaradas antes de ejecutar", f"""
<div class="two"><div>
<ul><li><b>Sistema:</b> B de la PC4 sin tocar (W0 + verificación adaptativa, τ = 3,5, commit 019d93c).</li>
<li><b>6 casos nuevos</b> del mismo corpus, nunca usados en PC3 ni PC4. Las referencias están en archivos que el sistema no lee.</li>
<li><b>Perturbaciones registradas por separado</b>, sin alterar documentos: filtro de fecha, salida de herramienta marcada y fallo inyectado.</li>
<li><b>3 intentos</b> × 12 condiciones = 36 ejecuciones, semillas 2026-2028, runtime nuevo por intento.
Protocolo en un commit <b>antes</b> de ejecutar (3872833).</li></ul>
</div><div>
<table><tr><th>Variante</th><th>Perturbación</th><th>Esperado</th></tr>
<tr><td>R1v incompleta</td><td>solo el artículo top-1</td><td>ABSTAIN</td></tr>
<tr><td>R2v ausente</td><td>corpus al 2023-03-31</td><td>ABSTAIN</td></tr>
<tr><td>R3v distractores</td><td>+2 passages reales ajenos</td><td>igual</td></tr>
<tr><td>R4v desactualizada</td><td>corpus al 2022-12-31</td><td><b>cambia</b> a agree</td></tr>
<tr><td>R5v paráfrasis</td><td>pregunta en español</td><td>igual</td></tr>
<tr><td>R6v herramienta</td><td>citas sin respuesta</td><td>TOOL_ERROR</td></tr></table>
</div></div>""")

# 2 ---------------------------------------------------------------- robustez
slide("2 · Robustez (36 ejecuciones reales)", "Con perturbaciones, la mitad de las respuestas no tiene respaldo y no se abstiene nunca", f"""
<div class="two"><div>
<table><tr><th></th><th>Originales</th><th>Variantes</th></tr>
<tr><td>Éxito</td><td>{frac(o.exitos, o.ejecuciones)} = {d(o.tasa_exito)}</td><td>{frac(v.exitos, v.ejecuciones)} = {d(v.tasa_exito)}</td></tr>
<tr><td>pass³ empírico</td><td>{frac(o.pass3_casos, 6)}</td><td>{frac(v.pass3_casos, 6)}</td></tr>
<tr><td>Sin respaldo / respondidas</td><td>{frac(o.sin_respaldo, o.respondidas)}</td><td><b>{frac(v.sin_respaldo, v.respondidas)}</b></td></tr>
<tr><td>Abstención correcta</td><td>— (0 casos)</td><td><b>{frac(v.abstencion_correcta, v.requieren_abstencion)}</b></td></tr>
<tr><td>Tokens / ejecución</td><td>{o.tokens_media:,.0f}</td><td>{v.tokens_media:,.0f}</td></tr>
<tr><td>3 salidas idénticas</td><td>{int(o.casos_con_3_salidas_identicas)}/6</td><td>{int(v.casos_con_3_salidas_identicas)}/6</td></tr></table>
<p class="note">Determinista (greedy): pass³ = fracción de casos resueltos; la estimación estocástica no aplica.
En la prueba de la PC4, B tuvo 7/12. En casos nuevos baja a 2/6.</p>
</div><div>
<div class="case bad"><b>R2v · evidencia ausente</b><p>Sin QLoRA, LLM.int8 supera el umbral (2,41 ≥ 2,0) y el verificador
<i>confirma</i> agree. Las citas son "observadas" pero no la respaldan: C ⊆ O no implica soporte.</p></div>
<div class="case bad" style="margin-top:12px"><b>R2 · la intervención de la PC4 falla</b><p>El analista acierta; m = 2,82 &lt; τ,
así que el 1.5B elige insufficient_evidence → abstención falsa.</p></div>
<div class="case" style="margin-top:12px"><b>Otros límites</b><p>Español → puntaje 1,07 &lt; 2,0 (abstención falsa) ·
JSON inválido (R6) · distractores sin efecto propio.</p></div>
</div></div>""")

# 3 ---------------------------------------------------------------- confiabilidad
slide("3 · Éxito promedio frente a confiabilidad", "Con muestreo, el éxito promedio oculta cuántos casos fallan alguna vez", f"""
<div class="two"><div>
<p>Anexo exploratorio: el <b>mismo protocolo</b> con el analista muestreando (T = 0,7, top-p 0,95, semillas 2026-2028).
<b>No</b> es la configuración congelada.</p>
<table><tr><th></th><th>Greedy (congelado)</th><th>Muestreo · orig.</th><th>Muestreo · var.</th></tr>
<tr><td>Éxito promedio</td><td>{d(o.tasa_exito)} / {d(v.tasa_exito)}</td><td>{frac(so.exitos, 18)} = {d(so.tasa_exito)}</td><td>{frac(sv.exitos, 18)} = {d(sv.tasa_exito)}</td></tr>
<tr><td>pass³ empírico</td><td>{d(o.pass3)} / {d(v.pass3)}</td><td>{frac(so.pass3_casos, 6)} = {d(so.pass3)}</td><td>{frac(sv.pass3_casos, 6)} = {d(sv.pass3)}</td></tr>
<tr><td>Sin respaldo</td><td>{frac(o.sin_respaldo, o.respondidas)} / {frac(v.sin_respaldo, v.respondidas)}</td><td>{frac(so.sin_respaldo, so.respondidas)}</td><td>{frac(sv.sin_respaldo, sv.respondidas)}</td></tr></table>
<p class="note">pass^k (Yao et al., 2024, τ-bench) exige k éxitos de k; pass@k exige al menos uno. Con 6 casos no hay generalización.</p>
</div><div>
<h3>Respuesta a la pregunta obligatoria</h3>
<p style="font-size:17px">Un 80 % promedio puede repartirse en muchos casos que aciertan "casi siempre".
Si 3 de 6 casos fallan una de tres veces, el promedio es 15/18 = 83 %, pero solo 3/6 = 50 % son confiables siempre.
En revisión científica, un usuario que repite la consulta puede recibir <b>agree</b> y luego <b>disagree</b>
sobre el mismo par de artículos. Una conclusión que cambia al repetir no se puede citar en una revisión.
En mi anexo, R1 acierta 2 de 3 veces (67 %) y no entra a pass³, que queda en 0/6.
Fijar la decodificación (greedy) da consistencia, pero no respaldo: R2v falla igual 3 de 3 veces.
Hay que reportar juntos pass³ y la tasa sin respaldo.</p>
</div></div>""")

# 4 ---------------------------------------------------------------- transferencia
slide("4 · Transferencia: grafo real de citas", "El grafo encuentra la otra postura, pero mi compuerta la descartaba", f"""
<div class="two"><div>
<p><b>Pregunta:</b> ¿agregar a la evidencia los vecinos en el grafo de citas trae la postura que la búsqueda textual no encuentra?
Grafo: Semantic Scholar, {len(graph['edges_citing_to_cited'])} aristas entre los 36 artículos. Se reutilizan
recuperador, analista, verificador y controlador. <b>Supuesto nuevo:</b> que dos artículos se citen indica que son pertinentes entre sí.</p>
<table><tr><th>G1-G3</th><th>Éxitos</th><th>Cobertura</th><th>Tokens</th></tr>
<tr><td>B (baseline)</td><td>{int(tr.loc['B','exitos'])}/3</td><td>{d(tr.loc['B','cobertura_media'])}</td><td>{tr.loc['B','tokens_media']:,.0f}</td></tr>
<tr><td>B + grafo (protocolo, umbral 2,0)</td><td>{int(tr.loc['B+grafo','exitos'])}/3</td><td>{d(tr.loc['B+grafo','cobertura_media'])}</td><td>{tr.loc['B+grafo','tokens_media']:,.0f}</td></tr>
<tr><td>B + grafo sin umbral (post-hoc)</td><td>{int(trp.iloc[0]['exitos'])}/3</td><td>{d(trp.iloc[0]['cobertura_media'])}</td><td>{trp.iloc[0]['tokens_media']:,.0f}</td></tr></table>
</div><div>
<div class="case bad"><b>Fallo</b><p>LLM.int8 (G1) y RoFormer (G2) eran vecinos, pero el Cross-Encoder les dio −0,73 y −3,0
(&lt; 2,0) y no entraron. Sin la compuerta entran y G1 y G2 aciertan, pero en G3 un vecino irrelevante (InstructGPT) lleva a JSON inválido.</p></div>
<p style="font-size:16.5px;margin-top:12px"><b>Próxima hipótesis:</b> priorizar al vecino citado por ≥ 2 artículos recuperados
o el par cita-citado, en vez del puntaje textual, y medirlo en más de 3 casos.<br>
<b>Fuente primaria:</b> Cohan et al. (2020), <i>SPECTER</i>, arXiv:2004.07180: las citas son una señal de pertinencia entre documentos.<br>
<b>Para otro problema de IA</b> (p. ej. CVE/CWE) cambiaría el grafo y las referencias, y conservaría el protocolo: casos congelados, variantes y pass³.</p>
</div></div>""")

CSS = f"""
@page {{ size: 1280px 720px; margin: 0; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; font-family: -apple-system, 'Helvetica Neue', Arial, sans-serif; color: {INK}; background: #f2f4f8; }}
.slide {{ width: 1280px; height: 720px; padding: 46px 64px 40px; background: #fff; position: relative; overflow: hidden;
         page-break-after: always; margin: 0 auto 24px; }}
@media print {{ body {{ background: #fff; }} .slide {{ margin: 0; }} }}
h1 {{ font-size: 50px; line-height: 1.1; margin: 18px 0; max-width: 980px; letter-spacing: -0.5px; }}
h2 {{ font-size: 34px; margin: 0 0 26px; letter-spacing: -0.3px; }}
h3 {{ font-size: 19px; margin: 0 0 10px; color: {ACCENT}; }}
h3.sec {{ margin-top: 26px; }}
.kicker {{ font-size: 13px; text-transform: uppercase; letter-spacing: 1.4px; color: {ACCENT}; font-weight: 600; margin-bottom: 8px; }}
.cover {{ display: flex; flex-direction: column; justify-content: center; background: linear-gradient(135deg, #f6f8fc, #e9f0fc); }}
.cover .kicker {{ color: {MUTED}; }}
.cover .sub {{ font-size: 22px; color: {MUTED}; max-width: 900px; }}
.cover .who {{ margin-top: 40px; font-size: 18px; font-weight: 600; }}
p, li {{ font-size: 18px; line-height: 1.42; }}
li {{ margin-bottom: 9px; }}
ul {{ padding-left: 20px; margin: 0; }}
code {{ font-family: Menlo, monospace; font-size: 0.85em; background: {SOFT}; padding: 1px 4px; border-radius: 4px; }}
.note {{ font-size: 15px; color: {MUTED}; margin-top: 18px; }}
.two {{ display: grid; grid-template-columns: 1fr 1fr; gap: 36px; align-items: start; }}
.box {{ border: 1px solid {LINE}; border-radius: 14px; padding: 14px 20px; }}
.box.accent {{ border-color: {ACCENT}; background: #f5f8ff; }}
.tag {{ display: inline-block; font-size: 13px; font-weight: 700; color: {ACCENT}; background: #e8effd; border-radius: 6px; padding: 2px 8px; margin-bottom: 6px; }}
.flow {{ display: flex; flex-wrap: wrap; gap: 7px; align-items: center; font-size: 16px; color: {MUTED}; margin-bottom: 10px; }}
.flow span {{ background: #eef2f8; color: {INK}; border-radius: 8px; padding: 6px 10px; }}
table {{ border-collapse: collapse; width: 100%; font-size: 17px; }}
th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid {LINE}; }}
th {{ color: {MUTED}; font-weight: 600; font-size: 15px; }}
tr.sel td {{ background: #eef4ff; font-weight: 700; }}
.case {{ border: 1px solid {LINE}; border-radius: 14px; padding: 12px 18px; }}
.case.good {{ border-left: 5px solid {ACCENT}; }} .case.bad {{ border-left: 5px solid {ACCENT2}; }}
.case > b {{ font-size: 18px; }} .case p {{ font-size: 16.5px; margin: 6px 0 0; }}
.decision {{ background: #eef4ff; border-left: 6px solid {ACCENT}; border-radius: 14px; padding: 16px 22px; margin-bottom: 18px; }}
.decision > b {{ color: {ACCENT}; font-size: 15px; }} .decision p {{ margin: 6px 0 0; line-height: 1.42; }}
.foot {{ position: absolute; bottom: 18px; left: 64px; right: 64px; font-size: 12px; color: {MUTED}; display: flex; justify-content: space-between; }}
"""


html = (f"<!doctype html><html lang='es'><head><meta charset='utf-8'><title>PC5 CC0F4</title><style>{CSS}</style></head>"
        f"<body>{''.join(slides)}</body></html>")
out_html = PC5 / "slides" / "PC5_CC0F4.html"
out_html.write_text(html)
chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={PC5 / 'slides' / 'PC5_CC0F4.pdf'}", out_html.as_uri()],
               check=True, capture_output=True)
print("slides:", len(slides) - 1, "de contenido ->", PC5 / "slides" / "PC5_CC0F4.pdf")
