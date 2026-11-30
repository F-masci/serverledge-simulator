"""Generatore di report HTML interattivo per il confronto simulatore vs Serverledge reale."""

from __future__ import annotations

from base64 import b64encode
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from html import escape
from pathlib import Path
from statistics import mean
from typing import Any

from numpy import percentile


@dataclass(frozen=True)
class MetricSummary:
    """Metriche aggregate numeriche per un sistema o una singola funzione."""

    arrivals: int
    completed: int
    rejected: int
    pending: int
    errors: int
    cold_pct: float | None
    mean_response_s: float | None
    p95_response_s: float | None
    mean_service_s: float | None


def compute_metrics(outcomes: list[Any]) -> MetricSummary:
    """Calcola le metriche aggregate a partire da una lista di Outcome."""
    counts = Counter(item.status for item in outcomes)
    completed = [item for item in outcomes if item.status == "completed"]
    durations = [item.response_s for item in completed if item.response_s is not None]
    services = [item.service_s for item in completed if item.service_s is not None]
    starts = [item.warm for item in completed if item.warm is not None]
    return MetricSummary(
        arrivals=len(outcomes),
        completed=counts["completed"],
        rejected=counts["rejected"],
        pending=counts["pending"],
        errors=counts["error"],
        cold_pct=(100.0 * starts.count(False) / len(starts)) if starts else None,
        mean_response_s=mean(durations) if durations else None,
        p95_response_s=float(percentile(durations, 95)) if durations else None,
        mean_service_s=mean(services) if services else None,
    )


def _fmt_sec(value: float | None) -> str:
    if value is None:
        return "n.d."
    return f"{value:.3f} s"


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "n.d."
    return f"{value:.1f}%"


_SVG_CLOSE = "</svg>"
_LOGO_PATH = Path(__file__).resolve().parent / "assets" / "serverledge-logo.png"
_FAVICON_URI = (
    "data:image/svg+xml,"
    "%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E"
    "%3Crect width='64' height='64' rx='14' fill='%233170c2'/%3E"
    "%3Ctext x='32' y='47' text-anchor='middle' font-family='Georgia,serif' "
    "font-size='44' font-weight='700' fill='%23f5934c'%3E%CE%BB%3C/text%3E"
    "%3C/svg%3E"
)


def _logo_img_html() -> str:
    """Restituisce il tag <img> con il logo ServerlEdge incorporato in base64 (o fallback testuale)."""
    if _LOGO_PATH.is_file():
        encoded = b64encode(_LOGO_PATH.read_bytes()).decode("ascii")
        return f'<img src="data:image/png;base64,{encoded}" alt="ServerlEdge" class="brand-logo" />'
    return '<span class="brand-dot"></span>'


def _delta_class(diff: float, neutral_threshold: float) -> str:
    if abs(diff) < neutral_threshold:
        return "neutral"
    return "warn" if diff > 0 else "good"


def _fmt_delta(sim: float | None, real: float | None, unit: str = "s") -> str:
    if sim is None or real is None:
        return '<span class="delta muted">n.d.</span>'
    diff = real - sim
    sign = "+" if diff > 0 else ""
    if unit == "s":
        text = f"{sign}{diff * 1000:.1f} ms"
        pct = f" ({sign}{(diff / sim) * 100:.1f}%)" if sim > 1e-9 else ""
        cls = _delta_class(diff, 0.05)
        return f'<span class="delta {cls}">{escape(text + pct)}</span>'
    if unit == "%":
        text = f"{sign}{diff:.1f} pp"
        cls = _delta_class(diff, 5.0)
        return f'<span class="delta {cls}">{escape(text)}</span>'
    text = f"{sign}{int(round(diff))}"
    cls = "neutral" if diff == 0 else "info"
    return f'<span class="delta {cls}">{escape(text)}</span>'


def _fmt_delta_cell(
    val_a: float | None,
    val_b: float | None,
    *,
    kind: str,
    lower_is_better: bool | None = None,
    show_pct: bool = False,
) -> str:
    """Formatta una cella differenza (B - A) per le righe Δ delle tabelle di confronto."""
    if val_a is None or val_b is None:
        return '<span class="delta muted">n.d.</span>'
    diff = float(val_b) - float(val_a)
    sign = "+" if diff > 0 else ""

    if kind == "int":
        int_diff = int(round(diff))
        sign_i = "+" if int_diff > 0 else ""
        pct = f" ({sign_i}{(int_diff / abs(val_a)) * 100:.1f}%)" if (show_pct and abs(val_a) > 1e-9 and int_diff != 0) else ""
        text = f"{sign_i}{int_diff}{pct}"
        tol = 0.0
    elif kind == "s":
        pct = f" ({sign}{(diff / abs(val_a)) * 100:.1f}%)" if abs(val_a) > 1e-9 else ""
        text = f"{sign}{diff * 1000:.1f} ms{pct}"
        tol = 0.01
    elif kind == "pct":
        text = f"{sign}{diff:.1f} pp"
        tol = 1.0
    elif kind == "kwh":
        pct = f" ({sign}{(diff / abs(val_a)) * 100:.1f}%)" if abs(val_a) > 1e-12 else ""
        text = f"{sign}{diff:.5f} kWh{pct}"
        tol = 1e-6
    elif kind == "req_s":
        pct = f" ({sign}{(diff / abs(val_a)) * 100:.1f}%)" if abs(val_a) > 1e-9 else ""
        text = f"{sign}{diff:.2f} req·s{pct}"
        tol = 1.0
    elif kind == "reward":
        pct = f" ({sign}{(diff / abs(val_a)) * 100:.1f}%)" if abs(val_a) > 1e-9 else ""
        text = f"{sign}{diff:.3f}{pct}"
        tol = 0.5
    elif kind == "float2":
        text = f"{sign}{diff:.2f}"
        tol = 0.01
    else:
        text = f"{sign}{diff:.3f}"
        tol = 1e-6

    if abs(diff) <= tol:
        cls = "neutral"
    elif lower_is_better is True:
        cls = "good" if diff < 0 else "warn"
    elif lower_is_better is False:
        cls = "good" if diff > 0 else "warn"
    else:
        cls = "info"
    return f'<span class="delta {cls}">{escape(text)}</span>'


def _fmt_metrics_delta_cells(a: MetricSummary, b: MetricSummary) -> str:
    """Restituisce le 9 celle <td> di differenza (B - A) per una coppia di MetricSummary."""
    return (
        f'<td class="num">{_fmt_delta_cell(a.arrivals, b.arrivals, kind="int")}</td>'
        f'<td class="num">{_fmt_delta_cell(a.completed, b.completed, kind="int", lower_is_better=False, show_pct=True)}</td>'
        f'<td class="num">{_fmt_delta_cell(a.rejected, b.rejected, kind="int", lower_is_better=True, show_pct=True)}</td>'
        f'<td class="num">{_fmt_delta_cell(a.pending, b.pending, kind="int")}</td>'
        f'<td class="num">{_fmt_delta_cell(a.errors, b.errors, kind="int", lower_is_better=True)}</td>'
        f'<td class="num">{_fmt_delta_cell(a.cold_pct, b.cold_pct, kind="pct", lower_is_better=True)}</td>'
        f'<td class="num">{_fmt_delta_cell(a.mean_response_s, b.mean_response_s, kind="s", lower_is_better=True)}</td>'
        f'<td class="num">{_fmt_delta_cell(a.p95_response_s, b.p95_response_s, kind="s", lower_is_better=True)}</td>'
        f'<td class="num">{_fmt_delta_cell(a.mean_service_s, b.mean_service_s, kind="s", lower_is_better=True)}</td>'
    )


def _svg_stacked_outcomes(
    sim: MetricSummary,
    real: MetricSummary,
    *,
    label_a: str = "Simulatore",
    label_b: str = "Reale",
) -> str:
    """Grafico SVG a barre orizzontali impilate per gli esiti delle richieste."""
    width = 560
    height = 148
    bar_x = 128
    bar_w = 354
    bar_h = 30
    segments = [
        ("completed", "Completate", "#10b981"),
        ("rejected", "Rifiutate", "#ef4444"),
        ("pending", "Pendenti", "#f59e0b"),
        ("errors", "Errori", "#6366f1"),
    ]
    rows = [(label_a, sim, 24), (label_b, real, 72)]
    parts = [f'<svg class="chart-svg" viewBox="0 0 {width} {height}" role="img" aria-label="Distribuzione esiti">']
    for label, summary, y in rows:
        total = max(summary.arrivals, 1)
        parts.append(
            f'<text x="{bar_x - 12}" y="{y + 20}" text-anchor="end" class="svg-label-bold">{escape(label)}</text>'
        )
        parts.append(f'<rect x="{bar_x}" y="{y}" width="{bar_w}" height="{bar_h}" rx="6" fill="#e2e8f0" />')
        x = float(bar_x)
        for attr, _name, color in segments:
            val = getattr(summary, attr)
            if val <= 0:
                continue
            seg_w = bar_w * (val / total)
            parts.append(
                f'<rect x="{x:.1f}" y="{y}" width="{seg_w:.1f}" height="{bar_h}" fill="{color}">'
                f'<title>{escape(label)} - {escape(_name)}: {val}/{summary.arrivals}</title></rect>'
            )
            if seg_w >= 26:
                parts.append(
                    f'<text x="{x + seg_w / 2:.1f}" y="{y + 19}" text-anchor="middle" '
                    f'class="svg-inbar">{val}</text>'
                )
            x += seg_w
        parts.append(
            f'<text x="{bar_x + bar_w + 10}" y="{y + 20}" class="svg-muted">{summary.completed}/{summary.arrivals} ok</text>'
        )

    # Legenda
    lx = bar_x
    ly = 128
    for _attr, name, color in segments:
        parts.append(f'<rect x="{lx}" y="{ly - 10}" width="11" height="11" rx="2" fill="{color}" />')
        parts.append(f'<text x="{lx + 16}" y="{ly}" class="svg-legend">{escape(name)}</text>')
        lx += 94
    parts.append(_SVG_CLOSE)
    return "".join(parts)


def _svg_bar_elements(
    name: str,
    bx: float,
    bar_w: float,
    val: float | None,
    max_val: float,
    margin_t: int,
    plot_h: int,
    color: str,
    sys_name: str,
    unit: str,
) -> list[str]:
    """Costruisce gli elementi SVG di una singola barra (o segnaposto `n.d.`)."""
    if val is None:
        return [
            f'<text x="{bx + bar_w / 2:.1f}" y="{margin_t + plot_h - 4:.1f}" '
            f'text-anchor="middle" class="svg-na">n.d.</text>'
        ]
    bh = max(2.0, (val / max_val) * plot_h)
    by = margin_t + plot_h - bh
    fmt = f"{val:.0f}%" if unit == "%" else f"{val:.2f}s"
    return [
        f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="3" fill="{color}">'
        f'<title>{escape(name)} ({sys_name}): {fmt}</title></rect>',
        f'<text x="{bx + bar_w / 2:.1f}" y="{by - 4:.1f}" text-anchor="middle" class="svg-val">{fmt}</text>',
    ]


def _svg_grouped_bars(
    items: list[tuple[str, float | None, float | None]],
    unit: str,
    max_override: float | None = None,
    *,
    label_a: str = "Simulatore",
    label_b: str = "Reale",
) -> str:
    """Grafico SVG a barre raggruppate per funzione."""
    width = 560
    height = 225
    margin_l, margin_r, margin_t, margin_b = 54, 18, 28, 42
    plot_w = width - margin_l - margin_r
    plot_h = height - margin_t - margin_b

    values = [v for _, s, r in items for v in (s, r) if v is not None]
    computed_max = max(values) * 1.18 if values else 1.0
    max_val = max_override if max_override is not None else computed_max
    if max_val <= 0:
        max_val = 1.0

    parts = [
        f'<svg class="chart-svg" viewBox="0 0 {width} {height}" role="img">',
        f'<rect x="{margin_l}" y="6" width="11" height="11" rx="2" fill="#2563eb" />',
        f'<text x="{margin_l + 16}" y="15" class="svg-legend">{escape(label_a)}</text>',
        f'<rect x="{margin_l + 150}" y="6" width="11" height="11" rx="2" fill="#f97316" />',
        f'<text x="{margin_l + 166}" y="15" class="svg-legend">{escape(label_b)}</text>',
    ]

    ticks = 4
    for i in range(ticks + 1):
        frac = i / ticks
        y = margin_t + plot_h * (1 - frac)
        val = max_val * frac
        label = f"{val:.0f}%" if unit == "%" else f"{val:.2f}"
        parts.extend((
            f'<line x1="{margin_l}" y1="{y:.1f}" x2="{width - margin_r}" y2="{y:.1f}" class="svg-grid" />',
            f'<text x="{margin_l - 8}" y="{y + 4:.1f}" text-anchor="end" class="svg-axis">{label}</text>',
        ))

    count = max(len(items), 1)
    group_w = plot_w / count
    bar_w = min(24.0, group_w * 0.32)
    gap = 4.0

    for idx, (name, sim_v, real_v) in enumerate(items):
        cx = margin_l + group_w * (idx + 0.5)
        for offset, val, color, sys_name in (
            (-(bar_w + gap / 2), sim_v, "#2563eb", label_a),
            (gap / 2, real_v, "#f97316", label_b),
        ):
            parts.extend(_svg_bar_elements(
                name, cx + offset, bar_w, val, max_val, margin_t, plot_h, color, sys_name, unit,
            ))
        parts.append(
            f'<text x="{cx:.1f}" y="{height - 16}" text-anchor="middle" class="svg-label">{escape(name)}</text>'
        )

    parts.append(_SVG_CLOSE)
    return "".join(parts)


def _svg_node_distribution(node_counts: list[tuple[str, str, int]]) -> str:
    """Grafico SVG a barre orizzontali dei nodi di esecuzione nel sistema reale."""
    if not node_counts:
        return '<p class="empty-msg">Nessuna invocazione completata con ExecutionNode registrato.</p>'
    width = 560
    row_h = 30
    height = max(90, 24 + len(node_counts) * row_h)
    bar_x = 148
    bar_w = 320
    max_c = max(c for _, _, c in node_counts)
    area_colors = {
        "SIM_EDGE": "#0ea5e9",
        "SIM_REGIONAL": "#8b5cf6",
        "SIM_CLOUD": "#14b8a6",
    }
    parts = [f'<svg class="chart-svg" viewBox="0 0 {width} {height}" role="img" aria-label="Nodi di esecuzione reali">']
    for idx, (node, area, count) in enumerate(node_counts):
        y = 14 + idx * row_h
        w = max(4.0, (count / max_c) * bar_w)
        color = area_colors.get(area, "#64748b")
        parts.extend((
            f'<text x="{bar_x - 10}" y="{y + 15}" text-anchor="end" class="svg-label-bold">{escape(node)}</text>',
            f'<rect x="{bar_x}" y="{y + 2}" width="{bar_w}" height="18" rx="4" fill="#f1f5f9" />',
            (
                f'<rect x="{bar_x}" y="{y + 2}" width="{w:.1f}" height="18" rx="4" fill="{color}">'
                f'<title>{escape(node)} ({escape(area)}): {count} richieste</title></rect>'
            ),
            f'<text x="{bar_x + bar_w + 10}" y="{y + 15}" class="svg-muted">{count} ({escape(area)})</text>',
        ))
    parts.append(_SVG_CLOSE)
    return "".join(parts)


def _format_placement_pills(outcomes: list[Any], *, pill_cls: str) -> str:
    """Costruisce i badge HTML nodo [regione/area] ×N per le richieste completate."""
    counts = Counter(
        (getattr(item, "node", None) or "-", getattr(item, "region", None) or "-")
        for item in outcomes
        if item.status == "completed"
    )
    if not counts:
        return '<span class="muted">nessuna completata</span>'
    pills = []
    for (node, region), count in counts.most_common():
        pills.append(
            f'<span class="pill {pill_cls}">{escape(node)} '
            f'<span class="pill-region">[{escape(region)}]</span> ×{count}</span>'
        )
    return '<div class="pill-list">' + "".join(pills) + "</div>"


def _collect_node_counts(rows: dict[int, dict[str, Any]]) -> list[tuple[str, str, int]]:
    """Aggrega i conteggi `(ExecutionNode, ExecutionArea)` dal replay reale."""
    node_area_counter: Counter[tuple[str, str]] = Counter()
    for row in rows.values():
        resp = row.get("response")
        if row.get("success") and isinstance(resp, dict) and resp.get("ExecutionNode"):
            node_area_counter[(str(resp["ExecutionNode"]), str(resp.get("ExecutionArea") or "-"))] += 1
    return [(node, area, count) for (node, area), count in node_area_counter.most_common()]


def _collect_node_counts_from_outcomes(outcomes: list[Any]) -> list[tuple[str, str, int]]:
    """Aggrega i conteggi `(node, region)` a partire da una lista di Outcome completati."""
    counter: Counter[tuple[str, str]] = Counter()
    for item in outcomes:
        node = getattr(item, "node", None)
        if item.status == "completed" and node:
            counter[(str(node), str(getattr(item, "region", None) or "-"))] += 1
    return [(node, region, count) for (node, region), count in counter.most_common()]


def _build_fn_rows_html(
    fn_names: list[str],
    per_fn: dict[str, tuple[MetricSummary, MetricSummary]],
    *,
    label_a: str = "Simulatore",
    label_b: str = "Reale",
) -> list[str]:
    """Costruisce le righe HTML della tabella comparativa per funzione."""
    fn_rows_html = []
    for name in fn_names:
        s, r = per_fn[name]
        fn_rows_html.append(
            f"""
            <tr class="fn-group-start">
              <td rowspan="3" class="fn-name">{escape(name)}</td>
              <td><span class="pill pill-sim">{escape(label_a)}</span></td>
              <td class="num">{s.arrivals}</td>
              <td class="num">{s.completed}</td>
              <td class="num">{s.rejected}</td>
              <td class="num">{s.pending}</td>
              <td class="num">{s.errors}</td>
              <td class="num">{_fmt_pct(s.cold_pct)}</td>
              <td class="num">{_fmt_sec(s.mean_response_s)}</td>
              <td class="num">{_fmt_sec(s.p95_response_s)}</td>
              <td class="num">{_fmt_sec(s.mean_service_s)}</td>
            </tr>
            <tr>
              <td><span class="pill pill-real">{escape(label_b)}</span></td>
              <td class="num">{r.arrivals}</td>
              <td class="num">{r.completed}</td>
              <td class="num">{r.rejected}</td>
              <td class="num">{r.pending}</td>
              <td class="num">{r.errors}</td>
              <td class="num">{_fmt_pct(r.cold_pct)}</td>
              <td class="num">{_fmt_sec(r.mean_response_s)}</td>
              <td class="num">{_fmt_sec(r.p95_response_s)}</td>
              <td class="num">{_fmt_sec(r.mean_service_s)}</td>
            </tr>
            <tr class="delta-row">
              <td><span class="pill pill-delta">Δ ({escape(label_b)} − {escape(label_a)})</span></td>
              {_fmt_metrics_delta_cells(s, r)}
            </tr>"""
        )
    return fn_rows_html


@dataclass(frozen=True)
class RingLoadDistribution:
    """Statistiche sulla distribuzione del carico tra i nodi di un ring per una funzione."""

    total: int
    active_nodes: int
    ranked_shares: tuple[float, ...]
    top1_pct: float | None
    top4_pct: float | None
    jain_index: float | None


def _compute_ring_distribution(outcomes: list[Any]) -> RingLoadDistribution:
    """Calcola la distribuzione ordinata per rank delle invocazioni completate tra i nodi."""
    counts = Counter(
        getattr(item, "node", None)
        for item in outcomes
        if item.status == "completed" and getattr(item, "node", None)
    )
    total = sum(counts.values())
    if total <= 0:
        return RingLoadDistribution(
            total=0, active_nodes=0, ranked_shares=(), top1_pct=None, top4_pct=None, jain_index=None,
        )
    ordered = [count for _, count in counts.most_common()]
    shares = tuple(count / total for count in ordered)
    sum_sq = sum(c * c for c in ordered)
    jain = (total * total) / (len(ordered) * sum_sq) if sum_sq > 0 else None
    return RingLoadDistribution(
        total=total,
        active_nodes=len(ordered),
        ranked_shares=shares,
        top1_pct=shares[0] * 100.0,
        top4_pct=sum(shares[:4]) * 100.0,
        jain_index=jain,
    )


def _rank_tvd_pct(sim_dist: RingLoadDistribution, real_dist: RingLoadDistribution) -> float | None:
    """Total Variation Distance (%) tra le distribuzioni ordinate per rank di simulatore e reale."""
    if sim_dist.total == 0 or real_dist.total == 0:
        return None
    n = max(len(sim_dist.ranked_shares), len(real_dist.ranked_shares))
    tvd = 0.5 * sum(
        abs(
            (sim_dist.ranked_shares[i] if i < len(sim_dist.ranked_shares) else 0.0)
            - (real_dist.ranked_shares[i] if i < len(real_dist.ranked_shares) else 0.0)
        )
        for i in range(n)
    )
    return tvd * 100.0


def _fmt_rank_profile(dist: RingLoadDistribution, limit: int = 4) -> str:
    """Formatta le quote percentuali dei primi `limit` nodi in ordine di carico."""
    if not dist.ranked_shares:
        return '<span class="muted">n.d.</span>'
    parts = [f"{share * 100:.1f}%" for share in dist.ranked_shares[:limit]]
    suffix = " …" if len(dist.ranked_shares) > limit else ""
    return escape(" · ".join(parts) + suffix)


def _build_placement_rows_html(
    fn_names: list[str],
    simulated_outcomes: list[Any],
    real_outcomes: list[Any],
    *,
    label_a: str = "Simulatore",
    label_b: str = "Reale",
) -> tuple[list[str], list[str]]:
    """Costruisce le righe HTML per placement e per distribuzione del carico nel ring."""
    placement_rows_html: list[str] = []
    distribution_rows_html: list[str] = []
    for name in fn_names:
        sim_fn = [o for o in simulated_outcomes if o.function == name]
        real_fn = [o for o in real_outcomes if o.function == name]
        sim_nodes = {getattr(o, "node", None) for o in sim_fn if o.status == "completed" and getattr(o, "node", None)}
        real_nodes = {getattr(o, "node", None) for o in real_fn if o.status == "completed" and getattr(o, "node", None)}
        sim_dist = _compute_ring_distribution(sim_fn)
        real_dist = _compute_ring_distribution(real_fn)
        tvd = _rank_tvd_pct(sim_dist, real_dist)

        if not real_nodes and not sim_nodes:
            match_badge = '<span class="delta muted">n.d.</span>'
        elif sim_nodes == real_nodes:
            match_badge = '<span class="delta good">Allineato</span>'
        elif tvd is not None and tvd <= 20.0:
            match_badge = '<span class="delta info">Distribuzione allineata</span>'
        else:
            match_badge = '<span class="delta warn">Routing diverso</span>'

        placement_rows_html.append(
            f"""
            <tr>
              <td class="fn-name">{escape(name)}</td>
              <td>{_format_placement_pills(sim_fn, pill_cls="pill-sim")}</td>
              <td>{_format_placement_pills(real_fn, pill_cls="pill-real")}</td>
              <td>{match_badge}</td>
            </tr>"""
        )

        tvd_html = (
            '<span class="delta muted">n.d.</span>'
            if tvd is None
            else f'<span class="delta {"good" if tvd <= 15.0 else "info" if tvd <= 25.0 else "warn"}">{tvd:.1f}%</span>'
        )
        sim_jain = f"{sim_dist.jain_index:.2f}" if sim_dist.jain_index is not None else "n.d."
        real_jain = f"{real_dist.jain_index:.2f}" if real_dist.jain_index is not None else "n.d."
        distribution_rows_html.append(
            f"""
            <tr class="fn-group-start">
              <td rowspan="3" class="fn-name">{escape(name)}</td>
              <td><span class="pill pill-sim">{escape(label_a)}</span></td>
              <td class="num">{sim_dist.active_nodes}</td>
              <td class="num">{_fmt_pct(sim_dist.top1_pct)}</td>
              <td class="num">{_fmt_pct(sim_dist.top4_pct)}</td>
              <td class="num">{sim_jain}</td>
              <td>{_fmt_rank_profile(sim_dist)}</td>
              <td rowspan="3" class="num">{tvd_html}</td>
            </tr>
            <tr>
              <td><span class="pill pill-real">{escape(label_b)}</span></td>
              <td class="num">{real_dist.active_nodes}</td>
              <td class="num">{_fmt_pct(real_dist.top1_pct)}</td>
              <td class="num">{_fmt_pct(real_dist.top4_pct)}</td>
              <td class="num">{real_jain}</td>
              <td>{_fmt_rank_profile(real_dist)}</td>
            </tr>
            <tr class="delta-row">
              <td><span class="pill pill-delta">Δ ({escape(label_b)} − {escape(label_a)})</span></td>
              <td class="num">{_fmt_delta_cell(sim_dist.active_nodes, real_dist.active_nodes, kind="int")}</td>
              <td class="num">{_fmt_delta_cell(sim_dist.top1_pct, real_dist.top1_pct, kind="pct")}</td>
              <td class="num">{_fmt_delta_cell(sim_dist.top4_pct, real_dist.top4_pct, kind="pct")}</td>
              <td class="num">{_fmt_delta_cell(sim_dist.jain_index, real_dist.jain_index, kind="float2", lower_is_better=False)}</td>
              <td class="muted">-</td>
            </tr>"""
        )
    return placement_rows_html, distribution_rows_html


def _format_start_badge(warm_val: Any) -> str:
    if warm_val is True:
        return '<span class="pill pill-warm">Warm</span>'
    if warm_val is False:
        return '<span class="pill pill-cold">Cold</span>'
    return '<span class="muted">-</span>'


def _classify_request_status(row: dict[str, Any], cutoff_s: float) -> tuple[str, str]:
    end = row["sent_s"] + row["response_s"]
    if end > cutoff_s:
        return "pending", "Pendente"
    if row.get("success"):
        return "completed", "Completata"
    if row.get("http_status") == 429:
        return "rejected", "Rifiutata"
    return "error", "Errore"


def _build_request_rows_html(arrivals: list[Any], rows: dict[int, dict[str, Any]], cutoff_s: float) -> list[str]:
    """Costruisce le righe HTML di dettaglio per ogni singola richiesta reale."""
    req_rows_html = []
    for arrival in arrivals:
        row = rows[arrival.sequence]
        resp = row.get("response") if isinstance(row.get("response"), dict) else {}
        status_key, status_label = _classify_request_status(row, cutoff_s)
        start_badge = _format_start_badge(resp.get("IsWarmStart"))
        node = str(resp.get("ExecutionNode") or "-")
        area = str(resp.get("ExecutionArea") or "-")
        http_code = str(row.get("http_status") if row.get("http_status") is not None else row.get("error", "-"))

        req_rows_html.append(
            f"""
            <tr data-fn="{escape(arrival.function)}" data-status="{status_key}">
              <td class="num">#{arrival.sequence}</td>
              <td><strong>{escape(arrival.function)}</strong></td>
              <td class="num">{arrival.arrival_s:.3f}s</td>
              <td class="num">{row['sent_s']:.3f}s</td>
              <td class="num">{arrival.service_s:.3f}s</td>
              <td class="num">{row['response_s']:.3f}s</td>
              <td>{start_badge}</td>
              <td>{escape(node)}</td>
              <td><span class="muted">{escape(area)}</span></td>
              <td class="num">{escape(http_code)}</td>
              <td><span class="pill pill-{status_key}">{status_label}</span></td>
            </tr>"""
        )
    return req_rows_html


def _extract_scalable_ring_info(
    scenario: Any,
    sim_scaler: dict[str, Any] | None,
    real_scaler: dict[str, Any] | None,
) -> dict[str, Any]:
    """Estrae i metadati dei ring scalabili e delle regioni dallo scenario e dagli scaler."""
    from fnmatch import fnmatch

    primary_name = getattr(scenario, "primary_region", "edge") if scenario is not None else "edge"
    lb_mode = str(getattr(scenario, "load_balancer", "RoundRobin")) if scenario is not None else "RoundRobin"
    primary_cfg = scenario.regions.get(primary_name) if scenario is not None else None
    infra = getattr(primary_cfg, "infrastructure", None) if primary_cfg is not None else None
    rings = list(getattr(infra, "rings", ())) if infra is not None else []
    scaler_cfg = getattr(primary_cfg, "scaler", None) if primary_cfg is not None else None
    managed_ring_ids = set(getattr(scaler_cfg, "rings", None) or ())
    fn_registry = getattr(scenario, "function_registry", {}) if scenario is not None else {}

    scalable_rings: list[dict[str, Any]] = []
    static_nodes: list[tuple[str, str, int]] = []
    for ring in rings:
        scaling = getattr(ring, "scaling", None)
        is_scalable = scaling is not None and (
            getattr(scaling, "max_nodes", None) is None
            or scaling.max_nodes > len(ring.nodes)
            or ring.id in managed_ring_ids
        )
        if managed_ring_ids and ring.id not in managed_ring_ids:
            is_scalable = False
        if is_scalable:
            m_tag = str(getattr(ring, "machine_tag", ring.id) or ring.id)
            ring_fns = {
                fn_name
                for fn_name, fn_cfg in fn_registry.items()
                if getattr(fn_cfg, "tag_pattern", None) and fnmatch(m_tag, str(fn_cfg.tag_pattern))
            }
            init_names = [n.name for n in ring.nodes]
            scalable_rings.append({
                "ring_id": ring.id,
                "ring_arch": str(ring.arch),
                "machine_tag": m_tag,
                "ring_cpus": float(ring.cpus),
                "ring_mem": int(ring.memory_mb),
                "initial_nodes": init_names,
                "min_nodes": int(scaling.min_nodes),
                "max_nodes": int(scaling.max_nodes or max(len(init_names), 1)),
                "boot_time_s": float(scaling.boot_time_s),
                "functions": ring_fns,
            })
        else:
            for node in ring.nodes:
                policy = str(getattr(node, "policy", "default") or "default")
                static_nodes.append((node.name, policy, int(getattr(ring, "memory_mb", 512))))

    if scalable_rings:
        first = scalable_rings[0]
        ring_id = first["ring_id"]
        ring_arch = first["ring_arch"]
        ring_cpus = first["ring_cpus"]
        ring_mem = first["ring_mem"]
        initial_node_names = first["initial_nodes"]
        min_nodes = first["min_nodes"]
        max_nodes = first["max_nodes"]
        boot_time_s = first["boot_time_s"]
    else:
        ring_id = "edge-x86"
        ring_arch = "amd64"
        ring_cpus = 2.0
        ring_mem = 512
        initial_node_names = [f"edge-{i}" for i in range(1, 6)]
        min_nodes = 1
        max_nodes = 10
        boot_time_s = 3.0
        scalable_rings.append({
            "ring_id": ring_id,
            "ring_arch": ring_arch,
            "machine_tag": ring_id,
            "ring_cpus": ring_cpus,
            "ring_mem": ring_mem,
            "initial_nodes": initial_node_names,
            "min_nodes": min_nodes,
            "max_nodes": max_nodes,
            "boot_time_s": boot_time_s,
            "functions": set(),
        })

    sim_added = int((sim_scaler or {}).get("actuator", {}).get("scale_out_completed", 0))
    sim_removed = int((sim_scaler or {}).get("actuator", {}).get("scale_in_completed", 0))
    real_added = int((real_scaler or {}).get("actuator", {}).get("scale_out_completed", 0))
    real_removed = int((real_scaler or {}).get("actuator", {}).get("scale_in_completed", 0))
    sim_mode = str((sim_scaler or {}).get("mode", "")).upper()
    real_mode = str((real_scaler or {}).get("mode", "")).upper()
    if sim_mode and real_mode and sim_mode != real_mode:
        scaler_mode = f"{sim_mode} vs {real_mode}"
    else:
        scaler_mode = sim_mode or real_mode or "PPO"
    interval_s = float((real_scaler or sim_scaler or {}).get("interval_s", 5.0))

    remote_regions: list[tuple[str, list[str]]] = []
    if scenario is not None:
        for reg_name, reg_cfg in scenario.regions.items():
            if reg_name == primary_name:
                continue
            r_infra = getattr(reg_cfg, "infrastructure", None)
            r_nodes = [
                n.name
                for r in (getattr(r_infra, "rings", ()) if r_infra is not None else ())
                for n in r.nodes
            ]
            remote_regions.append((reg_name, r_nodes))

    return {
        "primary_name": primary_name,
        "lb_mode": lb_mode,
        "ring_id": ring_id,
        "ring_arch": ring_arch,
        "ring_cpus": ring_cpus,
        "ring_mem": ring_mem,
        "initial_nodes": initial_node_names,
        "min_nodes": min_nodes,
        "max_nodes": max_nodes,
        "boot_time_s": boot_time_s,
        "sim_final_nodes": max(min_nodes, len(initial_node_names) + sim_added - sim_removed),
        "real_final_nodes": max(min_nodes, len(initial_node_names) + real_added - real_removed),
        "added_count": max(sim_added, real_added),
        "scaler_mode": scaler_mode,
        "interval_s": interval_s,
        "scalable_rings": scalable_rings,
        "static_nodes": static_nodes,
        "remote_regions": remote_regions,
    }


def _svg_architecture_schematic(info: dict[str, Any]) -> str:
    """Diagramma SVG dell'architettura Serverledge e della sua espansione dinamica."""
    w = 980
    scalable_rings: list[dict[str, Any]] = info.get("scalable_rings") or []
    if len(scalable_rings) > 1:
        # Layout multi-ring: mostra i ring scalabili affiancati nella regione primaria.
        n_rings = len(scalable_rings)
        gap_x = 14
        col_w = (908 - gap_x * (n_rings - 1)) / n_rings
        chip_w = 78
        chip_gap = 6
        chip_h = 36
        row_gap = 8
        per_row = max(1, int((col_w - 24 + chip_gap) // (chip_w + chip_gap)))
        max_init_rows = max(
            max(1, (len(r["initial_nodes"]) + per_row - 1) // per_row)
            for r in scalable_rings
        )
        ring_h = max(116, 46 + max_init_rows * chip_h + (max_init_rows - 1) * row_gap + 16)
        primary_h = ring_h + 46
        h = 96 + primary_h + 24

        parts = [
            f'<svg class="chart-svg" viewBox="0 0 {w} {h}" role="img" aria-label="Schema architetturale multi-ring">',
            "<defs>",
            '<marker id="arr-slate" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
            '<path d="M 0 1 L 10 5 L 0 9 z" fill="#64748b" /></marker>',
            '<marker id="arr-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
            '<path d="M 0 1 L 10 5 L 0 9 z" fill="#059669" /></marker>',
            "</defs>",
            '<rect x="20" y="14" width="230" height="58" rx="10" fill="#eff6ff" stroke="#2563eb" stroke-width="1.5" />',
            '<text x="135" y="37" text-anchor="middle" class="svg-label-bold">Load Balancer</text>',
            f'<text x="135" y="56" text-anchor="middle" class="svg-muted">{escape(info["lb_mode"])} · Consistent Hashing</text>',
            '<rect x="360" y="14" width="250" height="58" rx="10" fill="#fefce8" stroke="#ca8a04" stroke-width="1.5" />',
            '<text x="485" y="37" text-anchor="middle" class="svg-label-bold">Zone Controller</text>',
            f'<text x="485" y="56" text-anchor="middle" class="svg-muted">Policy {escape(info["scaler_mode"])} · Δ = {info["interval_s"]:.0f} s</text>',
            '<rect x="720" y="14" width="240" height="58" rx="10" fill="#ecfdf5" stroke="#059669" stroke-width="1.5" />',
            '<text x="840" y="37" text-anchor="middle" class="svg-label-bold">Infra Controllers</text>',
            f'<text x="840" y="56" text-anchor="middle" class="svg-muted">gRPC · {n_rings} ring scalabili</text>',
            '<line x1="250" y1="43" x2="354" y2="43" stroke="#64748b" stroke-width="1.5" marker-end="url(#arr-slate)" />',
            '<text x="302" y="35" text-anchor="middle" class="svg-axis">telemetria</text>',
            '<line x1="610" y1="43" x2="714" y2="43" stroke="#059669" stroke-width="1.5" marker-end="url(#arr-green)" />',
            '<text x="662" y="35" text-anchor="middle" class="svg-axis">scale_out / in</text>',
            f'<rect x="20" y="96" width="940" height="{primary_h}" rx="12" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5" />',
            f'<text x="36" y="118" class="svg-label-bold">Regione primaria: {escape(info["primary_name"])}</text>',
            '<line x1="135" y1="72" x2="135" y2="124" stroke="#64748b" stroke-width="1.5" marker-end="url(#arr-slate)" />',
            '<line x1="840" y1="72" x2="840" y2="124" stroke="#059669" stroke-width="1.5" stroke-dasharray="4 3" marker-end="url(#arr-green)" />',
        ]
        for r_idx, ring in enumerate(scalable_rings):
            rx = 36 + r_idx * (col_w + gap_x)
            parts.extend((
                f'<rect x="{rx:.1f}" y="128" width="{col_w:.1f}" height="{ring_h}" rx="10" fill="#ffffff" stroke="#93c5fd" stroke-width="1.5" />',
                f'<text x="{rx + 12:.1f}" y="148" class="svg-label-bold">{escape(ring["ring_id"])} · {escape(ring["ring_arch"])}</text>',
                f'<text x="{rx + 12:.1f}" y="164" class="svg-muted">{ring["ring_cpus"]:.0f} CPU · {ring["ring_mem"]} MB · min {ring["min_nodes"]} / max {ring["max_nodes"]}</text>',
            ))
            for i, node_name in enumerate(ring["initial_nodes"]):
                row = i // per_row
                col = i % per_row
                nx = rx + 12 + col * (chip_w + chip_gap)
                ny = 176 + row * (chip_h + row_gap)
                parts.extend((
                    f'<rect x="{nx:.1f}" y="{ny}" width="{chip_w}" height="{chip_h}" rx="7" fill="#dbeafe" stroke="#2563eb" stroke-width="1.2" />',
                    f'<text x="{nx + chip_w / 2:.1f}" y="{ny + 16}" text-anchor="middle" class="svg-label-bold">{escape(node_name)}</text>',
                    f'<text x="{nx + chip_w / 2:.1f}" y="{ny + 29}" text-anchor="middle" class="svg-axis">iniziale</text>',
                ))
        parts.append(_SVG_CLOSE)
        return "".join(parts)

    initial_nodes: list[str] = info["initial_nodes"]
    added_count: int = info["added_count"]
    static_nodes: list[tuple[str, str, int]] = info["static_nodes"]
    remote_regions: list[tuple[str, list[str]]] = info["remote_regions"]

    # Calcola quante righe servono per i nodi iniziali e dinamici mantenendo chip leggibili.
    ring_w = 520 if static_nodes else 908
    chip_w = 84
    chip_gap = 8
    chip_h = 38
    row_gap = 10
    per_row = max(1, (ring_w - 28 + chip_gap) // (chip_w + chip_gap))
    init_rows = max(1, (len(initial_nodes) + per_row - 1) // per_row)
    dyn_rows = max(1, (added_count + per_row - 1) // per_row) if added_count > 0 else 1

    ring_inner_h = 36 + init_rows * chip_h + (init_rows - 1) * row_gap + 14 + dyn_rows * chip_h + (dyn_rows - 1) * row_gap + 14
    ring_h = max(144, ring_inner_h)
    primary_h = ring_h + 46
    primary_bottom = 96 + primary_h
    remote_y = primary_bottom + 24
    h = (remote_y + 76) if remote_regions else (primary_bottom + 34)

    parts = [
        f'<svg class="chart-svg" viewBox="0 0 {w} {h}" role="img" aria-label="Schema architetturale">',
        "<defs>",
        '<marker id="arr-slate" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        '<path d="M 0 1 L 10 5 L 0 9 z" fill="#64748b" /></marker>',
        '<marker id="arr-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        '<path d="M 0 1 L 10 5 L 0 9 z" fill="#059669" /></marker>',
        '<marker id="arr-purple" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        '<path d="M 0 1 L 10 5 L 0 9 z" fill="#7c3aed" /></marker>',
        "</defs>",
    ]

    # --- Fascia 1: Control Plane ---
    parts.extend((
        '<rect x="20" y="14" width="230" height="58" rx="10" fill="#eff6ff" stroke="#2563eb" stroke-width="1.5" />',
        '<text x="135" y="37" text-anchor="middle" class="svg-label-bold">Load Balancer</text>',
        f'<text x="135" y="56" text-anchor="middle" class="svg-muted">{escape(info["lb_mode"])} · Consistent Hashing</text>',
        '<rect x="360" y="14" width="250" height="58" rx="10" fill="#fefce8" stroke="#ca8a04" stroke-width="1.5" />',
        '<text x="485" y="37" text-anchor="middle" class="svg-label-bold">Zone Controller</text>',
        f'<text x="485" y="56" text-anchor="middle" class="svg-muted">Policy {escape(info["scaler_mode"])} · Δ = {info["interval_s"]:.0f} s</text>',
        '<rect x="720" y="14" width="240" height="58" rx="10" fill="#ecfdf5" stroke="#059669" stroke-width="1.5" />',
        '<text x="840" y="37" text-anchor="middle" class="svg-label-bold">Infra Controller</text>',
        f'<text x="840" y="56" text-anchor="middle" class="svg-muted">gRPC · min {info["min_nodes"]} / max {info["max_nodes"]} nodi</text>',
        '<line x1="250" y1="43" x2="354" y2="43" stroke="#64748b" stroke-width="1.5" marker-end="url(#arr-slate)" />',
        '<text x="302" y="35" text-anchor="middle" class="svg-axis">telemetria</text>',
        '<line x1="610" y1="43" x2="714" y2="43" stroke="#059669" stroke-width="1.5" marker-end="url(#arr-green)" />',
        '<text x="662" y="35" text-anchor="middle" class="svg-axis">scale_out / in</text>',
    ))

    # --- Fascia 2: Regione primaria ---
    parts.extend((
        f'<rect x="20" y="96" width="940" height="{primary_h}" rx="12" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5" />',
        f'<text x="36" y="118" class="svg-label-bold">Regione primaria: {escape(info["primary_name"])}</text>',
        '<line x1="135" y1="72" x2="135" y2="124" stroke="#64748b" stroke-width="1.5" marker-end="url(#arr-slate)" />',
    ))

    # Ring scalabile (a sinistra dentro la regione primaria)
    parts.extend((
        f'<rect x="36" y="128" width="{ring_w}" height="{ring_h}" rx="10" fill="#ffffff" stroke="#93c5fd" stroke-width="1.5" />',
        f'<text x="50" y="149" class="svg-label-bold">Ring scalabile: {escape(info["ring_id"])} · {escape(info["ring_arch"])}</text>',
        f'<text x="{36 + ring_w - 14}" y="149" text-anchor="end" class="svg-muted">'
        f'{info["ring_cpus"]:.0f} CPU · {info["ring_mem"]} MB</text>',
        f'<path d="M 840 72 L 840 86 L {36 + ring_w - 70} 86 L {36 + ring_w - 70} 124" '
        'fill="none" stroke="#059669" stroke-width="1.5" stroke-dasharray="4 3" marker-end="url(#arr-green)" />',
    ))

    # Nodi iniziali (multi-riga se necessario)
    init_y0 = 164
    for i, node_name in enumerate(initial_nodes):
        row = i // per_row
        col = i % per_row
        nx = 50 + col * (chip_w + chip_gap)
        ny = init_y0 + row * (chip_h + row_gap)
        parts.extend((
            f'<rect x="{nx}" y="{ny}" width="{chip_w}" height="{chip_h}" rx="7" fill="#dbeafe" stroke="#2563eb" stroke-width="1.2" />',
            f'<text x="{nx + chip_w / 2:.1f}" y="{ny + 17}" text-anchor="middle" class="svg-label-bold">{escape(node_name)}</text>',
            f'<text x="{nx + chip_w / 2:.1f}" y="{ny + 31}" text-anchor="middle" class="svg-axis">iniziale</text>',
        ))

    # Nodi aggiunti dinamicamente (multi-riga con chip sempre leggibili)
    dyn_y0 = init_y0 + init_rows * chip_h + (init_rows - 1) * row_gap + 14
    if added_count > 0:
        for i in range(added_count):
            row = i // per_row
            col = i % per_row
            nx = 50 + col * (chip_w + chip_gap)
            ny = dyn_y0 + row * (chip_h + row_gap)
            parts.extend((
                f'<rect x="{nx}" y="{ny}" width="{chip_w}" height="{chip_h}" rx="7" fill="#d1fae5" stroke="#059669" stroke-width="1.3" stroke-dasharray="4 2" />',
                f'<text x="{nx + chip_w / 2:.1f}" y="{ny + 17}" text-anchor="middle" class="svg-label-bold">+auto-{i + 1}</text>',
                f'<text x="{nx + chip_w / 2:.1f}" y="{ny + 31}" text-anchor="middle" class="svg-axis">scale-out</text>',
            ))
    else:
        parts.append(
            f'<text x="{50 + (ring_w - 28) / 2:.1f}" y="{dyn_y0 + 24}" text-anchor="middle" class="svg-muted">Nessun nodo aggiunto dinamicamente</text>'
        )

    # Nodi statici arm64 (a destra dentro la regione primaria)
    if static_nodes:
        sx = 574
        sw = 370
        parts.extend((
            f'<rect x="{sx}" y="128" width="{sw}" height="{ring_h}" rx="10" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5" />',
            f'<text x="{sx + 14}" y="149" class="svg-label-bold">Nodi statici arm64</text>',
            f'<text x="{sx + sw - 14}" y="149" text-anchor="end" class="svg-muted">offloading locale e remoto</text>',
        ))
        coords: dict[str, tuple[float, float]] = {}
        row1 = static_nodes[:3]
        row2 = static_nodes[3:]
        for idx, (nname, policy, mem_mb) in enumerate(row1):
            bx = sx + 14 + idx * 116
            by = 164
            coords[nname] = (bx + 54, by + 38)
            parts.extend((
                f'<rect x="{bx}" y="{by}" width="108" height="38" rx="7" fill="#f1f5f9" stroke="#64748b" stroke-width="1.1" />',
                f'<text x="{bx + 54}" y="{by + 16}" text-anchor="middle" class="svg-label-bold">{escape(nname)}</text>',
                f'<text x="{bx + 54}" y="{by + 30}" text-anchor="middle" class="svg-axis">{escape(policy)} · {mem_mb}M</text>',
            ))
        for idx, (nname, policy, mem_mb) in enumerate(row2):
            bx = sx + 14 + idx * 176
            by = 216
            coords[nname] = (bx + 80, by + 38)
            parts.extend((
                f'<rect x="{bx}" y="{by}" width="160" height="38" rx="7" fill="#f1f5f9" stroke="#64748b" stroke-width="1.1" />',
                f'<text x="{bx + 80}" y="{by + 16}" text-anchor="middle" class="svg-label-bold">{escape(nname)}</text>',
                f'<text x="{bx + 80}" y="{by + 30}" text-anchor="middle" class="svg-axis">{escape(policy)} · {mem_mb}M</text>',
            ))
        if "forwarder" in coords and "edge-worker" in coords:
            parts.append(
                f'<line x1="{sx + 300}" y1="202" x2="{sx + 270}" y2="214" '
                'stroke="#7c3aed" stroke-width="1.5" marker-end="url(#arr-purple)" />'
            )

    # --- Fascia 3: Regioni remote ---
    if remote_regions:
        ry = remote_y
        r_count = len(remote_regions)
        box_w = 290
        gap = 40
        total_w = r_count * box_w + (r_count - 1) * gap
        start_x = (w - total_w) / 2
        for idx, (rname, rnodes) in enumerate(remote_regions):
            rx = start_x + idx * (box_w + gap)
            node_text = ", ".join(rnodes) if rnodes else "-"
            parts.extend((
                f'<rect x="{rx:.1f}" y="{ry}" width="{box_w}" height="52" rx="10" fill="#f5f3ff" stroke="#7c3aed" stroke-width="1.4" />',
                f'<text x="{rx + box_w / 2:.1f}" y="{ry + 22}" text-anchor="middle" class="svg-label-bold">Regione remota: {escape(rname)}</text>',
                f'<text x="{rx + box_w / 2:.1f}" y="{ry + 40}" text-anchor="middle" class="svg-muted">{escape(node_text)}</text>',
                f'<line x1="{rx + box_w / 2:.1f}" y1="{primary_bottom}" x2="{rx + box_w / 2:.1f}" y2="{ry - 4}" '
                'stroke="#7c3aed" stroke-width="1.5" stroke-dasharray="4 3" marker-end="url(#arr-purple)" />',
            ))

    # Legenda compatta in fondo
    ly = h - 10
    parts.extend((
        f'<rect x="20" y="{ly - 10}" width="11" height="11" rx="2" fill="#dbeafe" stroke="#2563eb" />',
        f'<text x="36" y="{ly}" class="svg-legend">Nodo iniziale</text>',
        f'<rect x="148" y="{ly - 10}" width="11" height="11" rx="2" fill="#d1fae5" stroke="#059669" stroke-dasharray="3 2" />',
        f'<text x="164" y="{ly}" class="svg-legend">Nodo aggiunto dallo scaler</text>',
        f'<rect x="355" y="{ly - 10}" width="11" height="11" rx="2" fill="#f1f5f9" stroke="#64748b" />',
        f'<text x="371" y="{ly}" class="svg-legend">Nodo statico arm64</text>',
        f'<rect x="515" y="{ly - 10}" width="11" height="11" rx="2" fill="#f5f3ff" stroke="#7c3aed" />',
        f'<text x="531" y="{ly}" class="svg-legend">Offloading remoto</text>',
    ))

    parts.append(_SVG_CLOSE)
    return "".join(parts)


def _svg_pool_evolution(
    info: dict[str, Any],
    cutoff_s: float,
    sim_scaling_events: list[dict[str, Any]] | None,
    real_scaler: dict[str, Any] | None,
    *,
    arrivals: list[Any] | None = None,
    b_scaling_events: list[dict[str, Any]] | None = None,
    label_a: str = "Simulatore",
    label_b: str = "Reale",
) -> str:
    """Grafico SVG a gradini dell'evoluzione del pool con sovrapposizione del tasso di arrivo (req/s)."""
    width, height = 980, 235
    ml, mr, mt, mb = 54, 58, 30, 38
    pw = width - ml - mr
    ph = height - mt - mb
    t_max = max(cutoff_s, 1.0)
    y_max = max(info["max_nodes"], info["sim_final_nodes"], info["real_final_nodes"], 1) + 1
    initial_n = len(info["initial_nodes"])

    def _x(t: float) -> float:
        return ml + (min(max(t, 0.0), t_max) / t_max) * pw

    def _y(n: float) -> float:
        return mt + ph * (1.0 - n / y_max)

    # Calcola il tasso di arrivo (req/s) per finestra Delta per sovrapporlo sullo sfondo.
    bin_s = max(float(info.get("interval_s", 5.0)), 1.0)
    n_bins = max(1, int(t_max // bin_s) + (1 if t_max % bin_s > 1e-9 else 0))
    bin_counts = [0] * n_bins
    for item in arrivals or []:
        t_arr = float(getattr(item, "arrival_s", -1.0))
        if 0.0 <= t_arr <= t_max:
            b_idx = min(n_bins - 1, int(t_arr // bin_s))
            bin_counts[b_idx] += 1
    bin_rates: list[tuple[float, float, float]] = []
    for idx, cnt in enumerate(bin_counts):
        t0 = idx * bin_s
        t1 = min(t_max, (idx + 1) * bin_s)
        dur = max(t1 - t0, 1e-6)
        bin_rates.append((t0, t1, cnt / dur))
    max_rate = max((r for _, _, r in bin_rates), default=0.0)
    rate_y_max = max(max_rate * 1.15, 1.0) if max_rate > 0 else 1.0

    def _y_rate(rate: float) -> float:
        return mt + ph * (1.0 - min(rate, rate_y_max) / rate_y_max)

    def _pts_from_sim_events(events: list[dict[str, Any]] | None) -> list[tuple[float, int]]:
        pts: list[tuple[float, int]] = [(0.0, initial_n)]
        cur = initial_n
        for ev in sorted(events or [], key=lambda e: float(e["time_s"])):
            t = float(ev["time_s"])
            if t > t_max:
                continue
            pts.append((t, cur))
            cur = cur + 1 if ev["action"] == "scale_out" else max(info["min_nodes"], cur - 1)
            pts.append((t, cur))
        pts.append((t_max, cur))
        return pts

    sim_pts = _pts_from_sim_events(sim_scaling_events)

    if b_scaling_events is not None:
        real_pts = _pts_from_sim_events(b_scaling_events)
    else:
        real_pts = [(0.0, initial_n)]
        real_steps = (real_scaler or {}).get("steps") or []
        interval_s = float((real_scaler or {}).get("interval_s", 5.0))
        boot_s = float(info.get("boot_time_s", 0.0))
        cur_r = initial_n
        for step in real_steps:
            action = str(step.get("action", "hold"))
            outcome = str(step.get("outcome", ""))
            if action not in {"scale_out", "scale_in"} or outcome not in {"accepted", "in_progress", "completed"}:
                continue
            t = float(step.get("decision_id", 1)) * interval_s + (boot_s if action == "scale_out" else 0.0)
            if t > t_max:
                continue
            raw_nodes = str(step.get("node_name") or "")
            delta = len([n for n in raw_nodes.split(",") if n.strip()]) or 1
            real_pts.append((t, cur_r))
            cur_r = min(info["max_nodes"], cur_r + delta) if action == "scale_out" else max(info["min_nodes"], cur_r - delta)
            real_pts.append((t, cur_r))
        real_pts.append((t_max, cur_r))

    parts = [
        f'<svg class="chart-svg" viewBox="0 0 {width} {height}" role="img" aria-label="Evoluzione del pool scalabile">',
        f'<rect x="{ml}" y="7" width="12" height="4" rx="2" fill="#2563eb" />',
        f'<text x="{ml + 18}" y="13" class="svg-legend">{escape(label_a)}</text>',
        f'<rect x="{ml + 160}" y="7" width="12" height="4" rx="2" fill="#f97316" />',
        f'<text x="{ml + 178}" y="13" class="svg-legend">{escape(label_b)}</text>',
        f'<line x1="{ml + 320}" y1="9" x2="{ml + 340}" y2="9" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="4 3" />',
        f'<text x="{ml + 347}" y="13" class="svg-legend">Limiti min / max</text>',
        f'<rect x="{ml + 475}" y="4" width="12" height="10" rx="2" fill="#0ea5e9" fill-opacity="0.22" stroke="#0284c7" stroke-width="0.8" />',
        f'<text x="{ml + 493}" y="13" class="svg-legend">Arrivi (req/s)</text>',
    ]

    # Barre di sfondo per il tasso di arrivo (req/s)
    if max_rate > 0:
        base_y = _y(0)
        for t0, t1, rate in bin_rates:
            x0 = _x(t0)
            x1 = _x(t1)
            ry = _y_rate(rate)
            bh = max(0.0, base_y - ry)
            if bh > 0.5:
                parts.append(
                    f'<rect x="{x0:.1f}" y="{ry:.1f}" width="{max(1.0, x1 - x0 - 1.0):.1f}" height="{bh:.1f}" '
                    f'fill="#0ea5e9" fill-opacity="0.16" stroke="#0284c7" stroke-opacity="0.35" stroke-width="0.6">'
                    f'<title>{t0:.0f}-{t1:.0f} s: {rate:.1f} req/s</title></rect>'
                )
        # Asse Y destro (req/s)
        for i in range(5):
            frac = i / 4
            r_val = rate_y_max * frac
            yy = mt + ph * (1.0 - frac)
            parts.append(
                f'<text x="{width - mr + 8}" y="{yy + 4:.1f}" text-anchor="start" class="svg-axis" fill="#0284c7">{r_val:.0f}/s</text>'
            )

    # Griglia Y
    for n in range(0, y_max + 1, max(1, y_max // 5)):
        yy = _y(n)
        parts.extend((
            f'<line x1="{ml}" y1="{yy:.1f}" x2="{width - mr}" y2="{yy:.1f}" class="svg-grid" />',
            f'<text x="{ml - 8}" y="{yy + 4:.1f}" text-anchor="end" class="svg-axis">{n}</text>',
        ))
    # Griglia X
    for i in range(6):
        t = t_max * (i / 5)
        xx = _x(t)
        parts.append(f'<text x="{xx:.1f}" y="{height - 12}" text-anchor="middle" class="svg-axis">{t:.0f} s</text>')

    # Linee di riferimento min e max
    for label, val in (("min", info["min_nodes"]), ("max", info["max_nodes"])):
        yy = _y(val)
        parts.extend((
            f'<line x1="{ml}" y1="{yy:.1f}" x2="{width - mr}" y2="{yy:.1f}" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="5 4" />',
            f'<text x="{width - mr - 4}" y="{yy - 4:.1f}" text-anchor="end" class="svg-axis">{label}={val}</text>',
        ))

    def _polyline(pts: list[tuple[float, int]], color: str) -> str:
        coords = " ".join(f"{_x(t):.1f},{_y(n):.1f}" for t, n in pts)
        return f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2.4" stroke-linejoin="round" />'

    parts.append(_polyline(sim_pts, "#2563eb"))
    if real_scaler is not None or b_scaling_events is not None:
        parts.append(_polyline(real_pts, "#f97316"))
        for t, n in real_pts[1:-1:2]:
            parts.append(f'<circle cx="{_x(t):.1f}" cy="{_y(n):.1f}" r="3.2" fill="#f97316" />')

    parts.append(_SVG_CLOSE)
    return "".join(parts)


def _render_architecture_section(
    scenario: Any,
    cutoff_s: float,
    sim_scaler: dict[str, Any] | None,
    real_scaler: dict[str, Any] | None,
    sim_scaling_events: list[dict[str, Any]] | None,
    *,
    arrivals: list[Any] | None = None,
    b_scaling_events: list[dict[str, Any]] | None = None,
    label_a: str = "Simulatore",
    label_b: str = "Reale",
) -> str:
    """Genera la sezione HTML con lo schema architetturale e l'evoluzione del pool."""
    if scenario is None and sim_scaler is None and real_scaler is None:
        return ""
    info = _extract_scalable_ring_info(scenario, sim_scaler, real_scaler)
    schematic_svg = _svg_architecture_schematic(info)
    scalable_rings: list[dict[str, Any]] = info.get("scalable_rings") or []

    if len(scalable_rings) > 1:
        ring_names_str = ", ".join(r["ring_id"] for r in scalable_rings)
        charts_blocks: list[str] = []
        for ring in scalable_rings:
            rid = ring["ring_id"]
            r_info = {**info, **ring}
            r_sim_ev = [e for e in (sim_scaling_events or []) if e.get("ring") == rid]
            r_b_ev = (
                [e for e in b_scaling_events if e.get("ring") == rid]
                if b_scaling_events is not None
                else None
            )
            r_real_scaler = (
                {
                    **real_scaler,
                    "steps": [
                        s for s in (real_scaler.get("steps") or [])
                        if s.get("ring_id") == rid
                    ],
                }
                if real_scaler is not None
                else None
            )
            r_fns = ring.get("functions") or set()
            r_arrivals = (
                [a for a in (arrivals or []) if a.function in r_fns]
                if r_fns
                else arrivals
            )
            r_svg = _svg_pool_evolution(
                r_info, cutoff_s, r_sim_ev, r_real_scaler,
                arrivals=r_arrivals, b_scaling_events=r_b_ev, label_a=label_a, label_b=label_b,
            )
            charts_blocks.append(
                f'<h4 style="margin: 18px 0 6px; font-size: 0.92rem;">Ring {escape(rid)} '
                f'<span class="muted">({escape(ring["ring_arch"])} · {ring["ring_cpus"]:.0f} CPU · {ring["ring_mem"]} MB · min {ring["min_nodes"]} / max {ring["max_nodes"]})</span></h4>'
                f'{r_svg}'
            )
        return f"""
    <section id="architecture" class="card">
      <h2>Architettura ed evoluzione del cluster</h2>
      <p class="card-desc">Topologia multi-ring ed evoluzione dinamica dei ring scalabili ({escape(ring_names_str)}) durante l'esecuzione.</p>
      {schematic_svg}
      <h3 style="margin-top: 20px;">Evoluzione dei pool scalabili nel tempo</h3>
      <p class="card-desc">Numero di nodi attivi e tasso di arrivo per ciascun ring dal tempo iniziale al cutoff t = {cutoff_s:.2f} s.</p>
      {"".join(charts_blocks)}
    </section>
"""

    evolution_svg = _svg_pool_evolution(
        info, cutoff_s, sim_scaling_events, real_scaler,
        arrivals=arrivals, b_scaling_events=b_scaling_events, label_a=label_a, label_b=label_b,
    )
    return f"""
    <section id="architecture" class="card">
      <h2>Architettura ed evoluzione del cluster</h2>
      <p class="card-desc">Topologia delle regioni, percorsi di offloading ed evoluzione dinamica del ring {escape(info["ring_id"])} durante l'esecuzione.</p>
      {schematic_svg}
      <h3 style="margin-top: 20px;">Evoluzione del pool scalabile nel tempo</h3>
      <p class="card-desc">Numero di nodi attivi nel ring {escape(info["ring_id"])} dal tempo iniziale al cutoff t = {cutoff_s:.2f} s.</p>
      {evolution_svg}
    </section>
"""


def _render_scaler_section(
    sim_scaler: dict[str, Any] | None,
    real_scaler: dict[str, Any] | None,
    *,
    label_a: str = "Simulatore",
    label_b: str = "Reale",
) -> str:
    """Genera la sezione HTML di confronto affiancato delle metriche dello scaler."""
    if sim_scaler is None and real_scaler is None:
        return ""

    def _row(pill_cls: str, label: str, stats: dict[str, Any] | None) -> str:
        if not stats:
            return (
                f'<tr><td><span class="pill {pill_cls}">{escape(label)}</span></td>'
                '<td colspan="7" class="muted">Dati scaler non disponibili</td></tr>'
            )
        act = stats.get("actuator", {})
        costs = stats.get("costs", {})
        energy = costs.get("total_energy_kwh")
        d_cost = costs.get("total_d_cost_req_s")
        reward = costs.get("total_reward")
        energy_s = f"{energy:.5f} kWh" if isinstance(energy, (int, float)) else "n.d."
        d_s = f"{d_cost:.2f} req·s" if isinstance(d_cost, (int, float)) else "n.d."
        rew_s = f"{reward:.3f}" if isinstance(reward, (int, float)) else "n.d."
        return (
            f'<tr>'
            f'<td><span class="pill {pill_cls}">{escape(label)}</span></td>'
            f'<td>{escape(str(stats.get("mode", "n.d.")))}</td>'
            f'<td class="num">{stats.get("decisions", 0)}</td>'
            f'<td class="num">{act.get("scale_out_requested", 0)} / {act.get("scale_out_completed", 0)}</td>'
            f'<td class="num">{act.get("scale_in_requested", 0)} / {act.get("scale_in_completed", 0)}</td>'
            f'<td class="num">{escape(energy_s)}</td>'
            f'<td class="num">{escape(d_s)}</td>'
            f'<td class="num">{escape(rew_s)}</td>'
            f'</tr>'
        )

    def _delta_scaler_row(a: dict[str, Any] | None, b: dict[str, Any] | None) -> str:
        if not a or not b:
            return ""
        act_a, act_b = a.get("actuator", {}), b.get("actuator", {})
        costs_a, costs_b = a.get("costs", {}), b.get("costs", {})
        d_out_req = int(act_b.get("scale_out_requested", 0)) - int(act_a.get("scale_out_requested", 0))
        d_out_ok = int(act_b.get("scale_out_completed", 0)) - int(act_a.get("scale_out_completed", 0))
        d_in_req = int(act_b.get("scale_in_requested", 0)) - int(act_a.get("scale_in_requested", 0))
        d_in_ok = int(act_b.get("scale_in_completed", 0)) - int(act_a.get("scale_in_completed", 0))

        def _fmt_pair_delta(dr: int, do: int) -> str:
            sr = "+" if dr > 0 else ""
            so = "+" if do > 0 else ""
            cls = "neutral" if (dr == 0 and do == 0) else "info"
            return f'<span class="delta {cls}">{sr}{dr} / {so}{do}</span>'

        e_a = costs_a.get("total_energy_kwh")
        e_b = costs_b.get("total_energy_kwh")
        d_a = costs_a.get("total_d_cost_req_s")
        d_b = costs_b.get("total_d_cost_req_s")
        r_a = costs_a.get("total_reward")
        r_b = costs_b.get("total_reward")
        return (
            f'<tr class="delta-row">'
            f'<td><span class="pill pill-delta">Δ ({escape(label_b)} − {escape(label_a)})</span></td>'
            f'<td class="muted">-</td>'
            f'<td class="num">{_fmt_delta_cell(a.get("decisions", 0), b.get("decisions", 0), kind="int")}</td>'
            f'<td class="num">{_fmt_pair_delta(d_out_req, d_out_ok)}</td>'
            f'<td class="num">{_fmt_pair_delta(d_in_req, d_in_ok)}</td>'
            f'<td class="num">{_fmt_delta_cell(e_a if isinstance(e_a, (int, float)) else None, e_b if isinstance(e_b, (int, float)) else None, kind="kwh", lower_is_better=True)}</td>'
            f'<td class="num">{_fmt_delta_cell(d_a if isinstance(d_a, (int, float)) else None, d_b if isinstance(d_b, (int, float)) else None, kind="req_s", lower_is_better=True)}</td>'
            f'<td class="num">{_fmt_delta_cell(r_a if isinstance(r_a, (int, float)) else None, r_b if isinstance(r_b, (int, float)) else None, kind="reward", lower_is_better=False)}</td>'
            f'</tr>'
        )

    return f"""
    <section id="scaler" class="card">
      <h2>Metriche Autoscaler</h2>
      <p class="card-desc">Confronto delle decisioni di scaling, operazioni di scale-out e scale-in, energia consumata, costo di servizio D e reward accumulata nei due ambienti.</p>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Sistema</th>
              <th>Modalità</th>
              <th class="num">Decisioni</th>
              <th class="num">Scale-out req/ok</th>
              <th class="num">Scale-in req/ok</th>
              <th class="num">Energia</th>
              <th class="num">Costo D</th>
              <th class="num">Reward totale</th>
            </tr>
          </thead>
          <tbody>
            {_row("pill-sim", label_a, sim_scaler)}
            {_row("pill-real", label_b, real_scaler)}
            {_delta_scaler_row(sim_scaler, real_scaler)}
          </tbody>
        </table>
      </div>
    </section>
"""


def render_html_report(
    *,
    scenario_path: Path,
    results_path: Path | None,
    seed: int,
    cutoff_s: float,
    arrivals: list[Any],
    rows: dict[int, dict[str, Any]],
    simulated_outcomes: list[Any],
    real_outcomes: list[Any],
    sim_scaler: dict[str, Any] | None = None,
    real_scaler: dict[str, Any] | None = None,
    scenario: Any = None,
    sim_scaling_events: list[dict[str, Any]] | None = None,
    b_scaling_events: list[dict[str, Any]] | None = None,
    label_a: str = "Simulatore",
    label_b: str = "Reale",
    report_title: str = "Confronto Serverledge",
) -> str:
    """Costruisce una pagina HTML autonoma con CSS e grafici SVG integrati."""
    arch_section_html = _render_architecture_section(
        scenario, cutoff_s, sim_scaler, real_scaler, sim_scaling_events,
        arrivals=arrivals, b_scaling_events=b_scaling_events, label_a=label_a, label_b=label_b,
    )
    arch_nav_link = '<a href="#architecture">Architettura</a>' if arch_section_html else ''
    scaler_section_html = _render_scaler_section(
        sim_scaler, real_scaler, label_a=label_a, label_b=label_b,
    )
    scaler_nav_link = '<a href="#scaler">Autoscaler</a>' if scaler_section_html else ''
    sim_total = compute_metrics(simulated_outcomes)
    real_total = compute_metrics(real_outcomes)
    fn_names = sorted({item.function for item in arrivals})
    per_fn = {
        name: (
            compute_metrics([o for o in simulated_outcomes if o.function == name]),
            compute_metrics([o for o in real_outcomes if o.function == name]),
        )
        for name in fn_names
    }

    has_real_rows = bool(rows)
    node_counts = _collect_node_counts(rows) if has_real_rows else _collect_node_counts_from_outcomes(real_outcomes)
    real_final_ok = sum(1 for row in rows.values() if row.get("success")) if has_real_rows else real_total.completed
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    chart_outcomes = _svg_stacked_outcomes(sim_total, real_total, label_a=label_a, label_b=label_b)
    chart_resp = _svg_grouped_bars(
        [(n, per_fn[n][0].mean_response_s, per_fn[n][1].mean_response_s) for n in fn_names],
        "s", label_a=label_a, label_b=label_b,
    )
    chart_p95 = _svg_grouped_bars(
        [(n, per_fn[n][0].p95_response_s, per_fn[n][1].p95_response_s) for n in fn_names],
        "s", label_a=label_a, label_b=label_b,
    )
    chart_cold = _svg_grouped_bars(
        [(n, per_fn[n][0].cold_pct, per_fn[n][1].cold_pct) for n in fn_names],
        "%", max_override=100.0, label_a=label_a, label_b=label_b,
    )
    chart_service = _svg_grouped_bars(
        [(n, per_fn[n][0].mean_service_s, per_fn[n][1].mean_service_s) for n in fn_names],
        "s", label_a=label_a, label_b=label_b,
    )
    chart_nodes = _svg_node_distribution(node_counts)

    fn_rows_html = _build_fn_rows_html(fn_names, per_fn, label_a=label_a, label_b=label_b)
    placement_rows_html, distribution_rows_html = _build_placement_rows_html(
        fn_names, simulated_outcomes, real_outcomes, label_a=label_a, label_b=label_b,
    )
    req_rows_html = _build_request_rows_html(arrivals, rows, cutoff_s) if has_real_rows else []
    fn_filter_options = "".join(f'<option value="{escape(n)}">{escape(n)}</option>' for n in fn_names)
    requests_nav_link = '<a href="#requests">Richieste reali</a>' if has_real_rows else ''
    pair_caption = f"{escape(label_a)} vs {escape(label_b)}"
    hero_outcome_chip = (
        f'<span class="chip">Esito finale reale: <strong>{real_final_ok}/{len(rows)} OK</strong></span>'
        if has_real_rows
        else f'<span class="chip">Confronto: <strong>{pair_caption}</strong></span>'
    )
    sources_footer = (
        f'<code>{escape(str(scenario_path))}</code> · <code>{escape(str(results_path))}</code>'
        if results_path is not None
        else f'<code>{escape(str(scenario_path))}</code>'
    )

    return f"""<!DOCTYPE html>
<html lang="it">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{escape(report_title)} — {escape(scenario_path.name)}</title>
  <link rel="icon" type="image/svg+xml" href="{_FAVICON_URI}" />
  <style>
    :root {{
      --bg: #f8fafc;
      --surface: #ffffff;
      --surface-alt: #f1f5f9;
      --border: #e2e8f0;
      --text: #0f172a;
      --muted: #64748b;
      --sim: #2563eb;
      --real: #f97316;
      --good: #059669;
      --warn: #d97706;
      --bad: #dc2626;
      --radius: 12px;
      --shadow: 0 1px 3px rgba(15, 23, 42, 0.06), 0 1px 2px rgba(15, 23, 42, 0.04);
    }}
    * {{ box-sizing: border-box; }}
    html {{ scroll-behavior: smooth; }}
    body {{
      margin: 0;
      font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }}
    .topbar {{
      position: sticky;
      top: 0;
      z-index: 20;
      background: rgba(255, 255, 255, 0.92);
      backdrop-filter: blur(8px);
      border-bottom: 1px solid var(--border);
    }}
    .topbar-inner {{
      max-width: 1280px;
      margin: 0 auto;
      padding: 12px 24px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }}
    .brand {{
      display: flex;
      align-items: center;
      gap: 10px;
      font-weight: 700;
      font-size: 1rem;
    }}
    .brand-dot {{
      width: 10px;
      height: 10px;
      border-radius: 999px;
      background: linear-gradient(135deg, var(--sim), var(--real));
    }}
    .brand-logo {{
      height: 26px;
      width: auto;
      display: block;
    }}
    .brand-sep {{
      color: var(--border);
      font-weight: 400;
    }}
    .brand-sub {{
      color: var(--muted);
      font-weight: 600;
      font-size: 0.9rem;
    }}
    .nav {{
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
    }}
    .nav a {{
      text-decoration: none;
      color: var(--muted);
      font-size: 0.875rem;
      font-weight: 500;
      padding: 6px 12px;
      border-radius: 8px;
      transition: background 0.15s, color 0.15s;
    }}
    .nav a:hover {{
      background: var(--surface-alt);
      color: var(--text);
    }}
    main {{
      max-width: 1280px;
      margin: 0 auto;
      padding: 24px;
      display: flex;
      flex-direction: column;
      gap: 28px;
    }}
    section {{
      scroll-margin-top: 72px;
    }}
    .hero {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 20px 24px;
      box-shadow: var(--shadow);
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
    }}
    .hero h1 {{
      margin: 0 0 6px;
      font-size: 1.45rem;
      letter-spacing: -0.02em;
    }}
    .meta-chips {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      font-size: 0.82rem;
      color: var(--muted);
    }}
    .chip {{
      background: var(--surface-alt);
      border: 1px solid var(--border);
      padding: 4px 10px;
      border-radius: 999px;
    }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 14px;
    }}
    .kpi-card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 16px 18px;
      box-shadow: var(--shadow);
    }}
    .kpi-title {{
      font-size: 0.78rem;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--muted);
      margin-bottom: 10px;
    }}
    .kpi-pair {{
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      gap: 8px;
      margin-bottom: 6px;
    }}
    .kpi-val {{
      font-size: 1.25rem;
      font-weight: 700;
      font-variant-numeric: tabular-nums;
    }}
    .kpi-val.sim {{ color: var(--sim); }}
    .kpi-val.real {{ color: var(--real); }}
    .kpi-sub {{
      font-size: 0.8rem;
      color: var(--muted);
      display: flex;
      justify-content: space-between;
      align-items: center;
    }}
    h2 {{
      margin: 0 0 14px;
      font-size: 1.15rem;
      letter-spacing: -0.01em;
    }}
    .charts-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
      gap: 16px;
    }}
    .card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 18px 20px;
      box-shadow: var(--shadow);
    }}
    .card h3 {{
      margin: 0 0 4px;
      font-size: 0.98rem;
    }}
    .card-desc {{
      margin: 0 0 12px;
      font-size: 0.82rem;
      color: var(--muted);
    }}
    .chart-svg {{
      width: 100%;
      height: auto;
      display: block;
    }}
    .svg-grid {{ stroke: #e2e8f0; stroke-width: 1; }}
    .svg-axis {{ fill: #64748b; font-size: 11px; }}
    .svg-label {{ fill: #334155; font-size: 11.5px; font-weight: 500; }}
    .svg-label-bold {{ fill: #0f172a; font-size: 12px; font-weight: 600; }}
    .svg-muted {{ fill: #64748b; font-size: 11.5px; }}
    .svg-legend {{ fill: #334155; font-size: 11.5px; font-weight: 500; }}
    .svg-val {{ fill: #334155; font-size: 10px; font-weight: 600; }}
    .svg-na {{ fill: #94a3b8; font-size: 10px; }}
    .svg-inbar {{ fill: #ffffff; font-size: 11.5px; font-weight: 700; }}
    .table-wrap {{
      overflow-x: auto;
      border-radius: 10px;
      border: 1px solid var(--border);
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.86rem;
      background: var(--surface);
    }}
    th, td {{
      padding: 10px 12px;
      text-align: left;
      border-bottom: 1px solid var(--border);
      white-space: nowrap;
    }}
    th {{
      background: var(--surface-alt);
      font-weight: 600;
      font-size: 0.78rem;
      text-transform: uppercase;
      letter-spacing: 0.03em;
      color: var(--muted);
    }}
    td.num, th.num {{
      text-align: right;
      font-variant-numeric: tabular-nums;
    }}
    tr:last-child td {{ border-bottom: none; }}
    tr.fn-group-start td {{ border-top: 2px solid var(--border); }}
    tr.delta-row td {{ background: #f8fafc; }}
    td.fn-name {{
      font-weight: 700;
      background: #fafcff;
    }}
    .pill {{
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 0.76rem;
      font-weight: 600;
    }}
    .pill-sim {{ background: #dbeafe; color: #1d4ed8; }}
    .pill-real {{ background: #ffedd5; color: #c2410c; }}
    .pill-delta {{ background: #f1f5f9; color: #334155; border: 1px solid #cbd5e1; }}
    .pill-completed {{ background: #d1fae5; color: #047857; }}
    .pill-rejected {{ background: #fee2e2; color: #b91c1c; }}
    .pill-pending {{ background: #fef3c7; color: #b45309; }}
    .pill-error {{ background: #e0e7ff; color: #4338ca; }}
    .pill-warm {{ background: #ecfdf5; color: #047857; }}
    .pill-cold {{ background: #eff6ff; color: #1d4ed8; }}
    .pill-region {{ opacity: 0.75; font-weight: 500; }}
    .pill-list {{ display: flex; flex-wrap: wrap; gap: 6px; }}
    .delta {{
      font-size: 0.8rem;
      font-weight: 600;
      padding: 2px 7px;
      border-radius: 6px;
    }}
    .delta.good {{ background: #d1fae5; color: #065f46; }}
    .delta.warn {{ background: #fef3c7; color: #92400e; }}
    .delta.neutral {{ background: var(--surface-alt); color: #334155; }}
    .delta.info {{ background: #e0f2fe; color: #0369a1; }}
    .delta.muted, .muted {{ color: var(--muted); }}
    .filters {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      align-items: center;
      margin-bottom: 14px;
    }}
    .filters input, .filters select {{
      padding: 7px 11px;
      border: 1px solid var(--border);
      border-radius: 8px;
      font-size: 0.86rem;
      background: var(--surface);
      color: var(--text);
    }}
    .filters input {{ min-width: 220px; }}
    .filter-count {{
      margin-left: auto;
      font-size: 0.82rem;
      color: var(--muted);
    }}
    .empty-msg {{ color: var(--muted); font-size: 0.9rem; }}
    footer {{
      text-align: center;
      font-size: 0.8rem;
      color: var(--muted);
      padding: 12px 0 28px;
    }}
    @media (max-width: 640px) {{
      .charts-grid {{ grid-template-columns: 1fr; }}
      main {{ padding: 14px; }}
    }}
  </style>
</head>
<body>
  <header class="topbar">
    <div class="topbar-inner">
      <div class="brand">
        {_logo_img_html()}
        <span class="brand-sep">|</span>
        <span class="brand-sub">{escape(report_title)}</span>
      </div>
      <nav class="nav">
        <a href="#overview">Panoramica</a>
        {arch_nav_link}
        <a href="#charts">Grafici</a>
        <a href="#summary">Riepilogo</a>
        {scaler_nav_link}
        <a href="#functions">Per funzione</a>
        <a href="#placement">Placement &amp; Forward</a>
        {requests_nav_link}
      </nav>
    </div>
  </header>

  <main>
    <section class="hero" id="overview">
      <div>
        <h1>Confronto {pair_caption}</h1>
        <div class="meta-chips">
          <span class="chip">Scenario: <strong>{escape(scenario_path.name)}</strong></span>
          <span class="chip">Seed: <strong>{seed}</strong></span>
          <span class="chip">Arrivi: <strong>{len(arrivals)}</strong></span>
          <span class="chip">Cutoff: <strong>t = {cutoff_s:.3f} s</strong></span>
          {hero_outcome_chip}
        </div>
      </div>
      <div class="meta-chips">
        <span class="chip">Generato: {generated_at}</span>
      </div>
    </section>

    <section class="kpi-grid" aria-label="Indicatori principali">
      <div class="kpi-card">
        <div class="kpi-title">Completate</div>
        <div class="kpi-pair">
          <span class="kpi-val sim">{sim_total.completed}</span>
          <span class="kpi-val real">{real_total.completed}</span>
        </div>
        <div class="kpi-sub"><span>{pair_caption}</span>{_fmt_delta(sim_total.completed, real_total.completed, 'n')}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-title">Rifiutate</div>
        <div class="kpi-pair">
          <span class="kpi-val sim">{sim_total.rejected}</span>
          <span class="kpi-val real">{real_total.rejected}</span>
        </div>
        <div class="kpi-sub"><span>{pair_caption}</span>{_fmt_delta(sim_total.rejected, real_total.rejected, 'n')}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-title">Risposta media</div>
        <div class="kpi-pair">
          <span class="kpi-val sim">{_fmt_sec(sim_total.mean_response_s)}</span>
          <span class="kpi-val real">{_fmt_sec(real_total.mean_response_s)}</span>
        </div>
        <div class="kpi-sub"><span>{pair_caption}</span>{_fmt_delta(sim_total.mean_response_s, real_total.mean_response_s, 's')}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-title">Latenza p95</div>
        <div class="kpi-pair">
          <span class="kpi-val sim">{_fmt_sec(sim_total.p95_response_s)}</span>
          <span class="kpi-val real">{_fmt_sec(real_total.p95_response_s)}</span>
        </div>
        <div class="kpi-sub"><span>{pair_caption}</span>{_fmt_delta(sim_total.p95_response_s, real_total.p95_response_s, 's')}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-title">Cold Start %</div>
        <div class="kpi-pair">
          <span class="kpi-val sim">{_fmt_pct(sim_total.cold_pct)}</span>
          <span class="kpi-val real">{_fmt_pct(real_total.cold_pct)}</span>
        </div>
        <div class="kpi-sub"><span>{pair_caption}</span>{_fmt_delta(sim_total.cold_pct, real_total.cold_pct, '%')}</div>
      </div>
    </section>
    {arch_section_html}
    <section id="charts">
      <h2>Confronto grafico</h2>
      <div class="charts-grid">
        <div class="card">
          <h3>Distribuzione esiti complessivi</h3>
          <p class="card-desc">Confronto tra richieste completate, rifiutate, pendenti ed errori al cutoff t = {cutoff_s:.2f} s.</p>
          {chart_outcomes}
        </div>
        <div class="card">
          <h3>Nodi di esecuzione reali</h3>
          <p class="card-desc">Distribuzione delle invocazioni completate sui worker reali Serverledge.</p>
          {chart_nodes}
        </div>
        <div class="card">
          <h3>Tempo di risposta medio per funzione (s)</h3>
          <p class="card-desc">Include attesa in coda, eventuale cold start, offload e tempo di servizio.</p>
          {chart_resp}
        </div>
        <div class="card">
          <h3>Latenza p95 per funzione (s)</h3>
          <p class="card-desc">95° percentile del tempo di risposta sulle richieste completate entro il cutoff.</p>
          {chart_p95}
        </div>
        <div class="card">
          <h3>Tasso di Cold Start per funzione (%)</h3>
          <p class="card-desc">Percentuale di invocazioni servite con avvio di un nuovo container.</p>
          {chart_cold}
        </div>
        <div class="card">
          <h3>Tempo di servizio medio per funzione (s)</h3>
          <p class="card-desc">Verifica l'allineamento tra durate campionate dal simulatore e sleep reali.</p>
          {chart_service}
        </div>
      </div>
    </section>

    <section id="summary" class="card">
      <h2>Riepilogo generale</h2>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Sistema</th>
              <th class="num">Arrivi</th>
              <th class="num">Completate</th>
              <th class="num">Rifiutate</th>
              <th class="num">Pendenti</th>
              <th class="num">Errori</th>
              <th class="num">Cold %</th>
              <th class="num">Risposta media</th>
              <th class="num">p95</th>
              <th class="num">Servizio medio</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><span class="pill pill-sim">{escape(label_a)}</span></td>
              <td class="num">{sim_total.arrivals}</td>
              <td class="num">{sim_total.completed}</td>
              <td class="num">{sim_total.rejected}</td>
              <td class="num">{sim_total.pending}</td>
              <td class="num">{sim_total.errors}</td>
              <td class="num">{_fmt_pct(sim_total.cold_pct)}</td>
              <td class="num">{_fmt_sec(sim_total.mean_response_s)}</td>
              <td class="num">{_fmt_sec(sim_total.p95_response_s)}</td>
              <td class="num">{_fmt_sec(sim_total.mean_service_s)}</td>
            </tr>
            <tr>
              <td><span class="pill pill-real">{escape(label_b)}</span></td>
              <td class="num">{real_total.arrivals}</td>
              <td class="num">{real_total.completed}</td>
              <td class="num">{real_total.rejected}</td>
              <td class="num">{real_total.pending}</td>
              <td class="num">{real_total.errors}</td>
              <td class="num">{_fmt_pct(real_total.cold_pct)}</td>
              <td class="num">{_fmt_sec(real_total.mean_response_s)}</td>
              <td class="num">{_fmt_sec(real_total.p95_response_s)}</td>
              <td class="num">{_fmt_sec(real_total.mean_service_s)}</td>
            </tr>
            <tr class="delta-row">
              <td><span class="pill pill-delta">Δ ({escape(label_b)} − {escape(label_a)})</span></td>
              {_fmt_metrics_delta_cells(sim_total, real_total)}
            </tr>
          </tbody>
        </table>
      </div>
    </section>
    {scaler_section_html}
    <section id="functions" class="card">
      <h2>Dettaglio per funzione</h2>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Funzione</th>
              <th>Sistema</th>
              <th class="num">Arrivi</th>
              <th class="num">Completate</th>
              <th class="num">Rifiutate</th>
              <th class="num">Pendenti</th>
              <th class="num">Errori</th>
              <th class="num">Cold %</th>
              <th class="num">Risposta media</th>
              <th class="num">p95</th>
              <th class="num">Servizio medio</th>
            </tr>
          </thead>
          <tbody>
            {"".join(fn_rows_html)}
          </tbody>
        </table>
      </div>
    </section>

    <section id="placement" class="card">
      <h2>Placement e forwarding</h2>
      <p class="card-desc">Confronto dei nodi e della distribuzione del carico nel ring sulle invocazioni completate.</p>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Funzione</th>
              <th>{escape(label_a)}</th>
              <th>{escape(label_b)}</th>
              <th>Esito routing</th>
            </tr>
          </thead>
          <tbody>
            {"".join(placement_rows_html)}
          </tbody>
        </table>
      </div>
      <h3 style="margin-top: 20px;">Distribuzione del carico nel ring</h3>
      <p class="card-desc">Confronto per rank indipendente dai nomi dei nodi: nodi attivi, concentrazione sul nodo primario e sui primi 4 nodi, indice di Jain e distanza TVD tra i profili ordinati.</p>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Funzione</th>
              <th>Sistema</th>
              <th class="num">Nodi attivi</th>
              <th class="num">Quota #1</th>
              <th class="num">Quota Top-4</th>
              <th class="num">Indice Jain</th>
              <th>Profilo rank</th>
              <th class="num">Scarto TVD</th>
            </tr>
          </thead>
          <tbody>
            {"".join(distribution_rows_html)}
          </tbody>
        </table>
      </div>
    </section>

    {f'''
    <section id="requests" class="card">
      <h2>Esploratore richieste reali</h2>
      <div class="filters">
        <input id="req-search" type="search" placeholder="Cerca nodo, area, #seq, HTTP..." />
        <select id="req-fn">
          <option value="">Tutte le funzioni</option>
          {fn_filter_options}
        </select>
        <select id="req-status">
          <option value="">Tutti gli esiti</option>
          <option value="completed">Completate</option>
          <option value="rejected">Rifiutate</option>
          <option value="pending">Pendenti</option>
          <option value="error">Errori</option>
        </select>
        <span class="filter-count" id="req-count"></span>
      </div>
      <div class="table-wrap">
        <table id="req-table">
          <thead>
            <tr>
              <th class="num">#</th>
              <th>Funzione</th>
              <th class="num">Arrivo</th>
              <th class="num">Invio</th>
              <th class="num">Servizio</th>
              <th class="num">Risposta</th>
              <th>Start</th>
              <th>Nodo reale</th>
              <th>Area</th>
              <th class="num">HTTP</th>
              <th>Esito</th>
            </tr>
          </thead>
          <tbody>
            {"".join(req_rows_html)}
          </tbody>
        </table>
      </div>
    </section>''' if has_real_rows else ''}

    <footer>
      File sorgenti: {sources_footer}
    </footer>
  </main>

  <script>
    (function () {{
      const search = document.getElementById('req-search');
      if (!search) return;
      const fnSel = document.getElementById('req-fn');
      const stSel = document.getElementById('req-status');
      const countEl = document.getElementById('req-count');
      const rows = Array.from(document.querySelectorAll('#req-table tbody tr'));

      function applyFilters() {{
        const q = search.value.trim().toLowerCase();
        const fn = fnSel.value;
        const st = stSel.value;
        let visible = 0;
        for (const row of rows) {{
          const matchFn = !fn || row.dataset.fn === fn;
          const matchSt = !st || row.dataset.status === st;
          const matchQ = !q || row.textContent.toLowerCase().includes(q);
          const show = matchFn && matchSt && matchQ;
          row.style.display = show ? '' : 'none';
          if (show) visible++;
        }}
        countEl.textContent = visible + ' / ' + rows.length + ' richieste';
      }}

      search.addEventListener('input', applyFilters);
      fnSel.addEventListener('change', applyFilters);
      stSel.addEventListener('change', applyFilters);
      applyFilters();
    }})();
  </script>
</body>
</html>
"""
