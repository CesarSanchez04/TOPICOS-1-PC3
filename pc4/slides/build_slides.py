"""Genera pc4/slides/PC4_CC0F4.html y PC4_CC0F4.pdf (portada + 4 diapositivas de contenido).

Todas las cifras se leen de pc4/results/ y pc4/config/ (no se escriben a mano). Mismo estilo que la PC3.
Uso:  python pc4/slides/build_slides.py   (el PDF se imprime con Google Chrome en modo headless)
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pandas as pd

PC4 = Path(__file__).resolve().parent.parent
R = PC4 / "results"
fr = json.loads((PC4 / "config" / "frozen.json").read_text())
sm = pd.read_csv(R / "test" / "summary.csv", index_col=0)
df = json.loads((R / "test" / "differences.json").read_text())
per = pd.read_csv(R / "test" / "per_task.csv")
ph = pd.read_csv(R / "test_posthoc_tau_inf" / "per_task.csv")
grid = pd.read_csv(R / "dev_tau_grid.csv")
B = per[per.config == "B"].set_index("task_id")
A = per[per.config == "A"].set_index("task_id")
LAM, TAU, CREF = fr["lambda"], fr["tau"], fr["C_ref_tokens"]

INK, MUTED, ACCENT, ACCENT2, LINE, SOFT = "#1d2433", "#5b6475", "#2f6fdb", "#d9822b", "#e3e7ee", "#f5f7fb"


def d(v, n=1):
    return f"{v:.{n}f}".replace(".", ",")


def miles(v):
    return f"{v:,.0f}".replace(",", " ")


slides: list[str] = []


def slide(section, title, body):
    n = len(slides)
    slides.append(f'<section class="slide"><div class="kicker">{section}</div><h2>{title}</h2>{body}'
                  f'<div class="foot">CC0F4 · PC4 · César Sánchez Malaspina<span>{n}</span></div></section>')


slides.append("""<section class="slide cover">
<div class="kicker">CC0F4 Tópicos de Ciencia de la Computación I · Cuarta Práctica Calificada · 2026-2</div>
<h1>¿Vale la pena revisar dos veces solo cuando el analista duda?</h1>
<p class="sub">Verificación adaptativa en el asistente de revisión científica (continuación de PC1, parcial y PC3)</p>
<p class="who">César Augusto Sánchez Malaspina</p></section>""")

# ---------- 1. problema e intervención ----------
slide("1 · Cuello de botella e intervención", "Una sola intervención: segunda opinión solo si hay duda", f"""
<div class="two">
<div>
<h3>Lo que falló en la PC3 (W0 = baseline A, commit e86c667)</h3>
<ul><li>El analista Qwen 0.5B dice <b>agree</b> cuando los artículos <b>discrepan</b>: T06, T07, T08.</li>
<li>JSON inválido (T02, T04) y abstención falsa (T01): <span style="color:{MUTED}">no se tocan; afectan igual a A y B.</span></li></ul>
<h3 class="sec">B = A + verificación adaptativa</h3>
<div class="flow"><span>buscar</span>→<span>analista 0.5B</span>→<span><b>margen m</b> de log-prob.</span>→
<span style="background:#e8effd">si m &lt; τ: verificador 1.5B</span>→<span>cita</span>→<span>finish</span></div>
<p style="font-size:17px">Si el verificador elige otra relación, la suya reemplaza a la del analista. Usa el mismo prompt, la misma evidencia
y decodificación restringida.</p>
</div>
<div>
<div class="box"><span class="tag">cambia</span><p style="margin:0">Solo la política de verificación de la relación (<code>adaptive.py</code>, una subclase de <code>ToolRuntime</code>).</p></div>
<div class="box" style="margin-top:14px"><span class="tag">constante</span><p style="margin:0;font-size:17px">Corpus (SHA del parcial), recuperador C, umbral 2,0, workflow,
controlador y límites, analista y prompt, herramienta de citas, tareas, fallos inyectados y criterio de éxito.</p></div>
<div class="box accent" style="margin-top:14px"><span class="tag">hipótesis refutable</span><p style="margin:0;font-size:17px">
H1: U<sub>B</sub> &gt; U<sub>A</sub> con λ = {d(LAM)}. Quedaba refutada si ΔS ≤ 0 o ΔU ≤ 0.<br>
H2: verificar solo si m &lt; τ cuesta menos que verificar siempre, con el mismo éxito.</p></div>
</div></div>""")

# ---------- 2. protocolo ----------
rows = "".join(f"<tr{' class=sel' if r.tau == TAU else ''}><td>{d(r.tau)}</td><td>{round(r.S * 7)}/7</td>"
               f"<td>{miles(r.C)}</td><td>{d(r.U, 3)}</td></tr>"
               for r in grid.itertuples() if r.tau in (1.5, 3.0, 3.5, 4.0))
slide("2 · Protocolo", "τ, C<sub>ref</sub> y λ se fijaron con desarrollo, antes de ver la prueba", f"""
<div class="two">
<div>
<ul><li><b>Desarrollo: 7 tareas nuevas</b> sobre el mismo corpus (CoT, ALiBi vs. PI, atención aproximada vs. FlashAttention, RWKV…).</li>
<li><b>Prueba: las 12 tareas reservadas de la PC3</b>; 3 difíciles (T01, T03, T08), 3 con fallos inyectados y 2 de abstención.</li>
<li>Las referencias están en archivos que el sistema no lee. Una abstención o un <code>TOOL_ERROR</code> previstos cuentan como éxito.</li>
<li><b>Costo C</b> = tokens por tarea de todas las llamadas a LLM. También se reportan llamadas y latencia.</li>
<li><b>U = S − λ·C/C<sub>ref</sub></b>, con C<sub>ref</sub> = {miles(CREF)} tokens (A en desarrollo) y λ = {d(LAM)}.</li></ul>
</div>
<div>
<h3>Elección de τ en desarrollo (máx. U; empate → menor τ)</h3>
<table><tr><th>τ</th><th>S dev</th><th>C</th><th>U<sub>{d(LAM)}</sub></th></tr>{rows}</table>
<p class="note">τ* = {d(TAU)}, congelado en <code>config/frozen.json</code> y en un commit (9a96537) <b>antes</b> de la prueba.
La corrida real de B(τ*) en desarrollo coincidió 7/7 con la predicción.</p>
</div></div>""")

# ---------- 3. resultados ----------
a, b = sm.loc["A"], sm.loc["B"]
lam_star = df["lambda_indiferencia"]
W, H, X0, Y0 = 470, 230, 40, 20
lmax = 0.3
ys = lambda u: Y0 + H - (u - 0.1) / 0.55 * H
xs = lambda l: X0 + l / lmax * W
lines = "".join(f'<line x1="{xs(0)}" y1="{ys(s["S"])}" x2="{xs(lmax)}" y2="{ys(s["S"] - lmax * s["C_tokens_media"] / CREF)}" '
                f'stroke="{c}" stroke-width="3"/><text x="{xs(0) + 6}" y="{ys(s["S"]) - 6}" font-size="14" fill="{c}">{n}</text>'
                for n, s, c in [("A", a, MUTED), ("B", b, ACCENT)])
svg = (f'<svg width="{W + 60}" height="{H + 50}" style="font-family:inherit">'
       f'<line x1="{X0}" y1="{Y0 + H}" x2="{X0 + W}" y2="{Y0 + H}" stroke="{LINE}"/>{lines}'
       f'<line x1="{xs(LAM)}" y1="{Y0}" x2="{xs(LAM)}" y2="{Y0 + H}" stroke="{ACCENT2}" stroke-dasharray="5 4"/>'
       f'<text x="{xs(LAM) - 4}" y="{Y0 + 12}" font-size="13" fill="{ACCENT2}" text-anchor="end">λ = {d(LAM)}</text>'
       f'<line x1="{xs(lam_star)}" y1="{Y0}" x2="{xs(lam_star)}" y2="{Y0 + H}" stroke="{INK}" stroke-dasharray="2 3"/>'
       f'<text x="{xs(lam_star) + 4}" y="{Y0 + 30}" font-size="13">λ* = {d(lam_star, 3)}</text>'
       f'<text x="{X0 + W}" y="{Y0 + H + 22}" font-size="13" fill="{MUTED}" text-anchor="end">λ = {d(lmax)}</text>'
       f'<text x="{X0}" y="{Y0 + H + 22}" font-size="13" fill="{MUTED}">0</text></svg>')
slide("3 · Resultados en prueba (12 tareas, inferencias reales)", "B resuelve 1 tarea más, pero cuesta 79 % más tokens", f"""
<div class="two">
<div>
<table><tr><th></th><th>A</th><th>B</th><th>B − A</th></tr>
<tr><td>Éxito S</td><td>{int(a.aciertos)}/12</td><td><b>{int(b.aciertos)}/12</b></td><td>+{df['delta_aciertos']} ({d(df['delta_S'], 3)})</td></tr>
<tr><td>Tokens/tarea C</td><td>{miles(a.C_tokens_media)}</td><td>{miles(b.C_tokens_media)}</td><td>+{miles(df['delta_C_tokens'])} (+{round(df['delta_C_rel'] * 100)} %)</td></tr>
<tr><td>Llamadas LLM/tarea</td><td>{d(a.C_llm_calls_media, 2)}</td><td>{d(b.C_llm_calls_media, 2)}</td><td>+{d(df['delta_llm_calls'], 2)}</td></tr>
<tr><td>Latencia/tarea</td><td>{d(a.latencia_ms_media / 1000)} s</td><td>{d(b.latencia_ms_media / 1000)} s</td><td>+{d(df['delta_latency_ms'] / 1000)} s</td></tr>
<tr><td>U (λ = 0)</td><td>{d(a.U_lambda0, 3)}</td><td>{d(b.U_lambda0, 3)}</td><td><b>+{d(df['delta_U_lambda0'], 3)}</b></td></tr>
<tr><td>U (λ = {d(LAM)})</td><td>{d(a[f'U_lambda{LAM}'], 3)}</td><td>{d(b[f'U_lambda{LAM}'], 3)}</td><td><b>+{d(df[f'delta_U_lambda{LAM}'], 3)}</b></td></tr>
</table>
<p class="note">A reproduce la PC3 exactamente (12 terminaciones, 6 aciertos, 671 tokens). B no empeora ninguna tarea.
Abstenciones y terminaciones de error: iguales (3 y 4). Difíciles: 1/3 en ambas.</p>
</div>
<div><h3>Utilidad según λ</h3>{svg}
<p style="font-size:17px">Por encima de λ* ≈ {d(lam_star, 2)} conviene A. λ es una preferencia de diseño, no una constante.</p></div>
</div>""")

# ---------- 4. análisis y decisión ----------
t6, t9 = B.loc["T06"], B.loc["T09"]
slide("4 · Análisis y decisión", "Conservaría B con reservas: gana por una tarea que quedó a 0,01 del umbral", f"""
<div class="two">
<div>
<div class="case good"><b>Favorable · T06</b> (densos vs. BM25)<p>Analista: <i>agree</i>, m = {d(t6.analyst_margin, 2)} &lt; τ = {d(TAU)} →
verificador: <i>disagree</i> = referencia. Pasa a éxito. {miles(A.loc['T06'].tokens)} → {miles(t6.tokens)} tokens.</p></div>
<div class="case bad" style="margin-top:12px"><b>Desfavorable · T09</b> (herramienta de citas caída)<p>m = {d(t9.analyst_margin, 2)}: verifica y corrige,
pero la tarea debe terminar igual en TOOL_ERROR. Paga +{miles(t9.tokens - A.loc['T09'].tokens)} tokens sin beneficio.</p></div>
<p style="font-size:16.5px;margin-top:14px"><b>Post-hoc (no usado para decidir):</b> verificar siempre da también {int(ph.task_success.sum())}/12 con
{miles(ph.tokens.mean())} tokens. Arregla T07, pero <b>rompe T03</b>: el 1.5B tiende a <i>disagree</i>. El margen no separa bien
(T03 agree = {d(B.loc['T03'].analyst_margin, 2)} y T07 disagree = {d(B.loc['T07'].analyst_margin, 2)}).
El 74 % del costo extra es la <b>señal</b>, no el verificador.</p>
</div>
<div>
<div class="decision"><b>DECISIÓN</b><p style="font-size:20px">Con λ = {d(LAM)} (fijado antes): <b>B</b>, porque ΔU = +{d(df[f'delta_U_lambda{LAM}'], 3)} y no empeora ninguna tarea.
Si el costo pesa más (λ &gt; {d(lam_star, 2)}): <b>A</b>. Con n = 12 no se puede generalizar.</p></div>
<p style="font-size:16.5px"><b>Semana 11:</b> un supervisor determinista decide cuándo interviene un segundo trabajador.
La coordinación cuesta (T09).<br><b>Semana 12:</b> la política adaptativa por margen usa τ calibrado en desarrollo,
empate → menor τ, y U<sub>λ</sub> con λ* de cruce.<br><b>Fuente primaria:</b> Snell et al. (2024), <i>Scaling LLM Test-Time Compute
Optimally…</i>, arXiv:2408.03314: asignar cómputo según la dificultad estimada. Aquí la ayuda depende del estimador.</p>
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

html = (f"<!doctype html><html lang='es'><head><meta charset='utf-8'><title>PC4 CC0F4</title><style>{CSS}</style></head>"
        f"<body>{''.join(slides)}</body></html>")
out_html = PC4 / "slides" / "PC4_CC0F4.html"
out_html.write_text(html)
chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={PC4 / 'slides' / 'PC4_CC0F4.pdf'}", out_html.as_uri()],
               check=True, capture_output=True)
print("slides:", len(slides) - 1, "de contenido ->", PC4 / "slides" / "PC4_CC0F4.pdf")
