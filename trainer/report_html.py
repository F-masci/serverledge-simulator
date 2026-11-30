"""Generatore di report HTML autonomo per i risultati dell'addestramento PPO."""

from __future__ import annotations

from base64 import b64encode
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

_LOGO_PATH = Path(__file__).resolve().parents[1] / 'examples' / 'validation' / 'assets' / 'serverledge-logo.png'
_FAVICON_URI = (
    "data:image/svg+xml,"
    "%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E"
    "%3Crect width='64' height='64' rx='14' fill='%233170c2'/%3E"
    "%3Ctext x='32' y='47' text-anchor='middle' font-family='Georgia,serif' "
    "font-size='44' font-weight='700' fill='%23f5934c'%3E%CE%BB%3C/text%3E"
    "%3C/svg%3E"
)


def _logo_img_html() -> str:
    if _LOGO_PATH.is_file():
        encoded = b64encode(_LOGO_PATH.read_bytes()).decode('ascii')
        return f'<img src="data:image/png;base64,{encoded}" alt="ServerlEdge" class="brand-logo" />'
    return ''


def _fmt_num(value: Any, decimals: int = 2) -> str:
    if not isinstance(value, (int, float)):
        return 'n.d.'
    return f'{value:.{decimals}f}'


def _svg_line_chart(
    points: list[tuple[int, float]],
    *,
    band: list[tuple[int, float, float]] | None = None,
    color: str = '#2563eb',
    aria_label: str = 'Andamento metrica',
) -> str:
    """Costruisce un grafico SVG a linea (con eventuale banda min-max) per iterazione."""
    if not points:
        return '<p class="empty-msg">Nessun dato disponibile.</p>'
    width, height = 560, 225
    ml, mr, mt, mb = 58, 20, 22, 36
    pw = width - ml - mr
    ph = height - mt - mb

    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    if band:
        ys.extend(v for _, lo, hi in band for v in (lo, hi))
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    if y_max <= y_min:
        pad = max(abs(y_min) * 0.1, 1.0)
        y_min -= pad
        y_max += pad
    else:
        pad = (y_max - y_min) * 0.12
        y_min -= pad
        y_max += pad

    def _px(x: int) -> float:
        if x_max == x_min:
            return ml + pw / 2.0
        return ml + ((x - x_min) / (x_max - x_min)) * pw

    def _py(y: float) -> float:
        return mt + ph * (1.0 - (y - y_min) / (y_max - y_min))

    parts = [f'<svg class="chart-svg" viewBox="0 0 {width} {height}" role="img" aria-label="{escape(aria_label)}">']

    # Griglia orizzontale
    for i in range(5):
        frac = i / 4
        y_val = y_min + (y_max - y_min) * frac
        yy = _py(y_val)
        parts.extend((
            f'<line x1="{ml}" y1="{yy:.1f}" x2="{width - mr}" y2="{yy:.1f}" class="svg-grid" />',
            f'<text x="{ml - 8}" y="{yy + 4:.1f}" text-anchor="end" class="svg-axis">{y_val:.1f}</text>',
        ))

    # Etichette asse X
    tick_count = min(6, len(points))
    if tick_count == 1:
        x_ticks = [xs[0]]
    else:
        x_ticks = sorted({xs[round(i * (len(xs) - 1) / (tick_count - 1))] for i in range(tick_count)})
    for xt in x_ticks:
        parts.append(f'<text x="{_px(xt):.1f}" y="{height - 12}" text-anchor="middle" class="svg-axis">{xt}</text>')

    # Banda min-max opzionale
    if band and len(band) >= 2:
        upper = ' '.join(f'{_px(x):.1f},{_py(hi):.1f}' for x, _, hi in band)
        lower = ' '.join(f'{_px(x):.1f},{_py(lo):.1f}' for x, lo, _ in reversed(band))
        parts.append(f'<polygon points="{upper} {lower}" fill="{color}" fill-opacity="0.12" />')

    # Linea principale e punti
    if len(points) >= 2:
        coords = ' '.join(f'{_px(x):.1f},{_py(y):.1f}' for x, y in points)
        parts.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2.4" />')
    for x, y in points:
        parts.append(
            f'<circle cx="{_px(x):.1f}" cy="{_py(y):.1f}" r="3.5" fill="{color}">'
            f'<title>Iter {x}: {y:.2f}</title></circle>'
        )

    parts.append('</svg>')
    return ''.join(parts)


def render_training_html_report(
    *,
    scenario_path: Path,
    checkpoint_path: str | None,
    region: str | None,
    iterations: int,
    workers: int,
    gpus: float,
    max_steps: int | None,
    max_arrivals: int | None,
    duration_s: float,
    history: list[dict[str, Any]],
    compare_command: str,
) -> str:
    """Genera una pagina HTML autonoma con curve di apprendimento e tabella per iterazione."""
    generated_at = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    returns = [
        (int(row['training_iteration']), float(row['episode_return_mean']))
        for row in history
        if isinstance(row.get('training_iteration'), (int, float))
        and isinstance(row.get('episode_return_mean'), (int, float))
    ]
    return_band = [
        (int(row['training_iteration']), float(row['episode_return_min']), float(row['episode_return_max']))
        for row in history
        if isinstance(row.get('training_iteration'), (int, float))
        and isinstance(row.get('episode_return_min'), (int, float))
        and isinstance(row.get('episode_return_max'), (int, float))
    ]
    lengths = [
        (int(row['training_iteration']), float(row['episode_len_mean']))
        for row in history
        if isinstance(row.get('training_iteration'), (int, float))
        and isinstance(row.get('episode_len_mean'), (int, float))
    ]

    first_ret = returns[0][1] if returns else None
    last_ret = returns[-1][1] if returns else None
    best_ret = max((r for _, r in returns), default=None)
    delta_ret = (last_ret - first_ret) if (first_ret is not None and last_ret is not None) else None
    last_len = lengths[-1][1] if lengths else None
    total_steps = history[-1].get('num_env_steps_sampled_lifetime') if history else None

    delta_cls = 'neutral'
    if delta_ret is not None:
        delta_cls = 'good' if delta_ret > 0 else 'warn' if delta_ret < 0 else 'neutral'
    delta_text = f'{delta_ret:+.2f}' if delta_ret is not None else 'n.d.'

    chart_return = _svg_line_chart(returns, band=return_band or None, color='#2563eb', aria_label='Return medio')
    chart_len = _svg_line_chart(lengths, color='#059669', aria_label='Lunghezza media episodio')

    rows_html: list[str] = []
    prev_ret: float | None = None
    for row in history:
        it = row.get('training_iteration', '-')
        r_mean = row.get('episode_return_mean')
        r_min = row.get('episode_return_min')
        r_max = row.get('episode_return_max')
        l_mean = row.get('episode_len_mean')
        steps = row.get('num_env_steps_sampled_lifetime')
        if isinstance(r_mean, (int, float)) and prev_ret is not None:
            diff = r_mean - prev_ret
            d_cls = 'good' if diff > 0 else 'warn' if diff < 0 else 'neutral'
            d_html = f'<span class="delta {d_cls}">{diff:+.2f}</span>'
        else:
            d_html = '<span class="delta muted">-</span>'
        if isinstance(r_mean, (int, float)):
            prev_ret = float(r_mean)
        rows_html.append(
            f'<tr>'
            f'<td class="num">{escape(str(it))}</td>'
            f'<td class="num"><strong>{_fmt_num(r_mean)}</strong></td>'
            f'<td class="num">{_fmt_num(r_min)}</td>'
            f'<td class="num">{_fmt_num(r_max)}</td>'
            f'<td class="num">{_fmt_num(l_mean)}</td>'
            f'<td class="num">{_fmt_num(steps, 0)}</td>'
            f'<td class="num">{d_html}</td>'
            f'</tr>'
        )

    return f"""<!DOCTYPE html>
<html lang="it">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Addestramento PPO Serverledge — {escape(scenario_path.name)}</title>
  <link rel="icon" type="image/svg+xml" href="{_FAVICON_URI}" />
  <style>
    :root {{
      --bg: #f8fafc;
      --surface: #ffffff;
      --surface-alt: #f1f5f9;
      --border: #e2e8f0;
      --text: #0f172a;
      --muted: #64748b;
      --accent: #2563eb;
      --good: #059669;
      --warn: #d97706;
      --radius: 12px;
      --shadow: 0 1px 3px rgba(15, 23, 42, 0.06), 0 1px 2px rgba(15, 23, 42, 0.04);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }}
    main {{
      max-width: 1180px;
      margin: 0 auto;
      padding: 24px;
      display: flex;
      flex-direction: column;
      gap: 24px;
    }}
    .card, .hero, .kpi-card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      box-shadow: var(--shadow);
    }}
    .hero {{
      padding: 20px 24px;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 14px;
    }}
    .hero h1 {{ margin: 0 0 8px; font-size: 1.4rem; letter-spacing: -0.02em; }}
    .brand-logo {{ height: 28px; width: auto; display: block; margin-bottom: 10px; }}
    .meta-chips {{ display: flex; flex-wrap: wrap; gap: 8px; font-size: 0.82rem; color: var(--muted); }}
    .chip {{ background: var(--surface-alt); border: 1px solid var(--border); padding: 4px 10px; border-radius: 999px; }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 14px; }}
    .kpi-card {{ padding: 16px 18px; }}
    .kpi-title {{ font-size: 0.76rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); margin-bottom: 8px; }}
    .kpi-val {{ font-size: 1.35rem; font-weight: 700; color: var(--accent); font-variant-numeric: tabular-nums; }}
    .kpi-sub {{ margin-top: 6px; font-size: 0.8rem; color: var(--muted); display: flex; justify-content: space-between; align-items: center; }}
    .charts-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 16px; }}
    .card {{ padding: 18px 20px; }}
    h2 {{ margin: 0 0 12px; font-size: 1.12rem; }}
    h3 {{ margin: 0 0 4px; font-size: 0.96rem; }}
    .card-desc {{ margin: 0 0 12px; font-size: 0.82rem; color: var(--muted); }}
    .chart-svg {{ width: 100%; height: auto; display: block; }}
    .svg-grid {{ stroke: #e2e8f0; stroke-width: 1; }}
    .svg-axis {{ fill: #64748b; font-size: 11px; }}
    .table-wrap {{ overflow-x: auto; border-radius: 10px; border: 1px solid var(--border); }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.86rem; }}
    th, td {{ padding: 9px 12px; text-align: left; border-bottom: 1px solid var(--border); white-space: nowrap; }}
    th {{ background: var(--surface-alt); font-weight: 600; font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.03em; color: var(--muted); }}
    td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
    tr:last-child td {{ border-bottom: none; }}
    .delta {{ font-size: 0.8rem; font-weight: 600; padding: 2px 7px; border-radius: 6px; }}
    .delta.good {{ background: #d1fae5; color: #065f46; }}
    .delta.warn {{ background: #fef3c7; color: #92400e; }}
    .delta.neutral {{ background: var(--surface-alt); color: #334155; }}
    .delta.muted {{ color: var(--muted); }}
    pre.cmd {{
      margin: 0;
      padding: 12px 14px;
      border-radius: 8px;
      background: #0f172a;
      color: #f8fafc;
      font-size: 0.86rem;
      overflow-x: auto;
    }}
    footer {{ text-align: center; font-size: 0.8rem; color: var(--muted); padding: 8px 0 20px; }}
  </style>
</head>
<body>
  <main>
    <section class="hero">
      <div>
        {_logo_img_html()}
        <h1>Report Addestramento PPO</h1>
        <div class="meta-chips">
          <span class="chip">Scenario: <strong>{escape(scenario_path.name)}</strong></span>
          <span class="chip">Regione: <strong>{escape(region or 'primary')}</strong></span>
          <span class="chip">Iterazioni: <strong>{iterations}</strong></span>
          <span class="chip">Workers: <strong>{workers}</strong></span>
          <span class="chip">GPU: <strong>{gpus:g}</strong></span>
          <span class="chip">Durata: <strong>{duration_s:.1f} s</strong></span>
        </div>
      </div>
      <div class="meta-chips">
        <span class="chip">Generato: {generated_at}</span>
      </div>
    </section>

    <section class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-title">Return medio finale</div>
        <div class="kpi-val">{_fmt_num(last_ret)}</div>
        <div class="kpi-sub"><span>Iniziale: {_fmt_num(first_ret)}</span><span class="delta {delta_cls}">{delta_text}</span></div>
      </div>
      <div class="kpi-card">
        <div class="kpi-title">Miglior return medio</div>
        <div class="kpi-val">{_fmt_num(best_ret)}</div>
        <div class="kpi-sub"><span>Su {len(history)} iterazioni</span></div>
      </div>
      <div class="kpi-card">
        <div class="kpi-title">Lunghezza episodio</div>
        <div class="kpi-val">{_fmt_num(last_len)}</div>
        <div class="kpi-sub"><span>Max steps: {max_steps if max_steps is not None else '-'} · Arrivi: {max_arrivals if max_arrivals is not None else '-'}</span></div>
      </div>
      <div class="kpi-card">
        <div class="kpi-title">Passi campionati</div>
        <div class="kpi-val">{_fmt_num(total_steps, 0)}</div>
        <div class="kpi-sub"><span>Totale lifetime</span></div>
      </div>
    </section>

    <section class="charts-grid">
      <div class="card">
        <h3>Curva di apprendimento</h3>
        <p class="card-desc">Return medio per iterazione con banda min-max degli episodi campionati.</p>
        {chart_return}
      </div>
      <div class="card">
        <h3>Lunghezza media episodio</h3>
        <p class="card-desc">Numero medio di passi di controllo per episodio durante il training.</p>
        {chart_len}
      </div>
    </section>

    <section class="card">
      <h2>Dettaglio per iterazione</h2>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th class="num">Iter</th>
              <th class="num">Return medio</th>
              <th class="num">Return min</th>
              <th class="num">Return max</th>
              <th class="num">Lunghezza media</th>
              <th class="num">Passi cumulativi</th>
              <th class="num">Δ Return</th>
            </tr>
          </thead>
          <tbody>
            {''.join(rows_html)}
          </tbody>
        </table>
      </div>
    </section>

    <section class="card">
      <h2>Confronto con Serverledge reale</h2>
      <p class="card-desc">Esegui il comando seguente dalla root del repository per valutare il checkpoint addestrato nel framework di confronto:</p>
      <pre class="cmd">{escape(compare_command)}</pre>
    </section>

    <footer>
      Checkpoint: <code>{escape(checkpoint_path or 'non salvato')}</code>
    </footer>
  </main>
</body>
</html>
"""
