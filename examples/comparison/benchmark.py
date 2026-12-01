"""Benchmark automatico multi-seed per confrontare policy di autoscaling (Hold, Threshold, PPO, DDQN).

Esegue ciascuna policy su N seed out-of-sample dello stesso scenario, calcola media e
deviazione standard di tutte le metriche principali (completate, rifiutate, latenza media/p95,
energia, costo D, reward totale) ed esporta:
  - benchmark.csv   (risultati per singolo seed)
  - benchmark.html  (report grafico autonomo con barre media ± std)
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from datetime import datetime
from html import escape
from pathlib import Path
from statistics import mean, stdev
import sys
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
VALIDATION_DIR = ROOT_DIR / "examples" / "validation"
for p in (str(ROOT_DIR), str(VALIDATION_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from compare import _simulate_outcomes, _with_overrides  # noqa: E402
from report_html import _FAVICON_URI, _logo_img_html, compute_metrics  # noqa: E402
from simulator.io.scenario import Scenario  # noqa: E402


@dataclass(frozen=True)
class SeedRunMetrics:
    """Metriche raccolte su un singolo (mode, seed)."""

    mode: str
    seed: int
    arrivals: int
    completed: int
    rejected: int
    cold_pct: float
    mean_response_s: float
    p95_response_s: float
    scale_out: int
    scale_in: int
    energy_kwh: float
    d_cost_req_s: float
    reward: float


def _mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    if len(values) == 1:
        return float(values[0]), 0.0
    return float(mean(values)), float(stdev(values))


def _run_single(base_scenario: Scenario, mode: str, seed: int, arrivals: int) -> SeedRunMetrics:
    scenario = _with_overrides(base_scenario, mode_name=mode, seed=seed)
    _, outcomes, scaler_stats, _ = _simulate_outcomes(scenario, arrivals)
    summary = compute_metrics(outcomes)
    act = (scaler_stats or {}).get("actuator", {})
    costs = (scaler_stats or {}).get("costs", {})
    return SeedRunMetrics(
        mode=mode,
        seed=seed,
        arrivals=summary.arrivals,
        completed=summary.completed,
        rejected=summary.rejected,
        cold_pct=float(summary.cold_pct or 0.0),
        mean_response_s=float(summary.mean_response_s or 0.0),
        p95_response_s=float(summary.p95_response_s or 0.0),
        scale_out=int(act.get("scale_out_completed", 0)),
        scale_in=int(act.get("scale_in_completed", 0)),
        energy_kwh=float(costs.get("total_energy_kwh", 0.0)),
        d_cost_req_s=float(costs.get("total_d_cost_req_s", 0.0)),
        reward=float(costs.get("total_reward", 0.0)),
    )


def _aggregate_by_mode(modes: list[str], rows: list[SeedRunMetrics]) -> dict[str, dict[str, tuple[float, float]]]:
    agg: dict[str, dict[str, tuple[float, float]]] = {}
    for mode in modes:
        subset = [r for r in rows if r.mode == mode]
        agg[mode] = {
            "completed": _mean_std([float(r.completed) for r in subset]),
            "rejected": _mean_std([float(r.rejected) for r in subset]),
            "cold_pct": _mean_std([r.cold_pct for r in subset]),
            "mean_response_s": _mean_std([r.mean_response_s for r in subset]),
            "p95_response_s": _mean_std([r.p95_response_s for r in subset]),
            "scale_out": _mean_std([float(r.scale_out) for r in subset]),
            "scale_in": _mean_std([float(r.scale_in) for r in subset]),
            "energy_kwh": _mean_std([r.energy_kwh for r in subset]),
            "d_cost_req_s": _mean_std([r.d_cost_req_s for r in subset]),
            "reward": _mean_std([r.reward for r in subset]),
        }
    return agg


def _write_csv(path: Path, rows: list[SeedRunMetrics]) -> None:
    fields = [
        "mode", "seed", "arrivals", "completed", "rejected", "cold_pct",
        "mean_response_s", "p95_response_s", "scale_out", "scale_in",
        "energy_kwh", "d_cost_req_s", "reward",
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({f: getattr(r, f) for f in fields})


def _svg_bar_chart(
    modes: list[str],
    values: list[tuple[float, float]],
    *,
    title: str,
    unit: str,
    higher_is_better: bool = False,
) -> str:
    width, height = 460, 210
    ml, mr, mt, mb = 60, 18, 28, 38
    pw, ph = width - ml - mr, height - mt - mb
    palette = ["#64748b", "#0ea5e9", "#2563eb", "#7c3aed", "#059669"]

    abs_vals = [abs(m) + s for m, s in values]
    max_v = max(abs_vals) * 1.18 if abs_vals and max(abs_vals) > 0 else 1.0
    all_neg = all(m <= 0 for m, _ in values) and any(m < 0 for m, _ in values)

    parts = [f'<svg class="chart-svg" viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}">']
    for i in range(5):
        frac = i / 4
        y = mt + ph * (1.0 - frac)
        val = (-max_v * frac) if all_neg else (max_v * frac)
        lbl = f"{val:.4f}" if unit == "kWh" else (f"{val:.0f}" if abs(max_v) >= 20 else f"{val:.2f}")
        parts.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{width - mr}" y2="{y:.1f}" stroke="#e2e8f0" />')
        parts.append(f'<text x="{ml - 8}" y="{y + 4:.1f}" text-anchor="end" class="svg-axis">{lbl}</text>')

    step = pw / max(len(modes), 1)
    bw = min(56.0, step * 0.52)
    for idx, (mode, (mu, sd)) in enumerate(zip(modes, values)):
        cx = ml + step * (idx + 0.5)
        mag = abs(mu)
        bh = max(2.0, (mag / max_v) * ph)
        by = mt + ph - bh
        color = palette[idx % len(palette)]
        val_txt = f"{mu:.4f}" if unit == "kWh" else (f"{mu:.1f}" if abs(mu) >= 20 else f"{mu:.2f}")
        parts.append(
            f'<rect x="{cx - bw / 2:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="5" fill="{color}" fill-opacity="0.88">'
            f'<title>{escape(mode)}: {val_txt} ± {sd:.2f} {escape(unit)}</title></rect>'
        )
        # Error bar (±1 std)
        if sd > 0 and math.isfinite(sd):
            eh = (sd / max_v) * ph
            y_top = max(mt, by - eh)
            y_bot = min(mt + ph, by + eh)
            parts.append(f'<line x1="{cx:.1f}" y1="{y_top:.1f}" x2="{cx:.1f}" y2="{y_bot:.1f}" stroke="#0f172a" stroke-width="1.6" />')
            parts.append(f'<line x1="{cx - 5:.1f}" y1="{y_top:.1f}" x2="{cx + 5:.1f}" y2="{y_top:.1f}" stroke="#0f172a" stroke-width="1.6" />')
            parts.append(f'<line x1="{cx - 5:.1f}" y1="{y_bot:.1f}" x2="{cx + 5:.1f}" y2="{y_bot:.1f}" stroke="#0f172a" stroke-width="1.6" />')
        parts.append(f'<text x="{cx:.1f}" y="{max(14.0, by - 6):.1f}" text-anchor="middle" class="svg-val">{val_txt}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{height - 14}" text-anchor="middle" class="svg-label">{escape(mode)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def _render_html(
    *,
    scenario_path: Path,
    modes: list[str],
    seeds: list[int],
    arrivals: int,
    rows: list[SeedRunMetrics],
    agg: dict[str, dict[str, tuple[float, float]]],
) -> str:
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    chart_rew = _svg_bar_chart(modes, [agg[m]["reward"] for m in modes], title="Reward totale", unit="", higher_is_better=True)
    chart_rej = _svg_bar_chart(modes, [agg[m]["rejected"] for m in modes], title="Richieste rifiutate", unit="req")
    chart_ene = _svg_bar_chart(modes, [agg[m]["energy_kwh"] for m in modes], title="Energia consumata", unit="kWh")
    chart_d = _svg_bar_chart(modes, [agg[m]["d_cost_req_s"] for m in modes], title="Costo D (SLO excess)", unit="req·s")

    best_mode = max(modes, key=lambda m: agg[m]["reward"][0])
    summary_rows = []
    for mode in modes:
        m = agg[mode]
        badge = ' <span class="badge-best">Migliore</span>' if mode == best_mode else ""
        summary_rows.append(
            f"<tr>"
            f"<td><strong>{escape(mode)}</strong>{badge}</td>"
            f'<td class="num">{m["completed"][0]:.1f} ± {m["completed"][1]:.1f}</td>'
            f'<td class="num">{m["rejected"][0]:.1f} ± {m["rejected"][1]:.1f}</td>'
            f'<td class="num">{m["cold_pct"][0]:.1f}% ± {m["cold_pct"][1]:.1f}</td>'
            f'<td class="num">{m["mean_response_s"][0]:.3f} s ± {m["mean_response_s"][1]:.3f}</td>'
            f'<td class="num">{m["p95_response_s"][0]:.3f} s ± {m["p95_response_s"][1]:.3f}</td>'
            f'<td class="num">{m["scale_out"][0]:.1f} / {m["scale_in"][0]:.1f}</td>'
            f'<td class="num">{m["energy_kwh"][0]:.5f} ± {m["energy_kwh"][1]:.5f}</td>'
            f'<td class="num">{m["d_cost_req_s"][0]:.1f} ± {m["d_cost_req_s"][1]:.1f}</td>'
            f'<td class="num"><strong>{m["reward"][0]:.2f} ± {m["reward"][1]:.2f}</strong></td>'
            f"</tr>"
        )

    seed_rows = [
        f"<tr><td>{r.seed}</td><td><strong>{escape(r.mode)}</strong></td>"
        f'<td class="num">{r.completed}</td><td class="num">{r.rejected}</td>'
        f'<td class="num">{r.mean_response_s:.3f} s</td><td class="num">{r.p95_response_s:.3f} s</td>'
        f'<td class="num">{r.scale_out} / {r.scale_in}</td>'
        f'<td class="num">{r.energy_kwh:.5f} kWh</td><td class="num">{r.d_cost_req_s:.1f}</td>'
        f'<td class="num">{r.reward:.2f}</td></tr>'
        for r in rows
    ]

    return f"""<!DOCTYPE html>
<html lang="it">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Benchmark Multi-Seed Serverledge — {escape(scenario_path.name)}</title>
  <link rel="icon" type="image/svg+xml" href="{_FAVICON_URI}" />
  <style>
    :root {{ --bg:#f8fafc; --surface:#ffffff; --border:#e2e8f0; --text:#0f172a; --muted:#64748b; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; font-family:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); line-height:1.5; }}
    .topbar {{ background:#fff; border-bottom:1px solid var(--border); padding:12px 24px; display:flex; align-items:center; justify-content:space-between; }}
    .brand {{ display:flex; align-items:center; gap:10px; font-weight:700; }}
    .brand-logo {{ height:26px; width:auto; display:block; }}
    main {{ max-width:1280px; margin:0 auto; padding:24px; display:flex; flex-direction:column; gap:24px; }}
    .card {{ background:var(--surface); border:1px solid var(--border); border-radius:12px; padding:18px 20px; box-shadow:0 1px 3px rgba(15,23,42,.06); }}
    h1 {{ margin:0 0 6px; font-size:1.4rem; }}
    h2 {{ margin:0 0 12px; font-size:1.1rem; }}
    h3 {{ margin:0 0 6px; font-size:0.95rem; }}
    .muted {{ color:var(--muted); font-size:0.85rem; }}
    .chips {{ display:flex; flex-wrap:wrap; gap:8px; margin-top:8px; }}
    .chip {{ background:#f1f5f9; border:1px solid var(--border); padding:4px 10px; border-radius:999px; font-size:0.82rem; color:var(--muted); }}
    .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(440px,1fr)); gap:16px; }}
    .chart-svg {{ width:100%; height:auto; display:block; }}
    .svg-axis {{ fill:#64748b; font-size:10.5px; }}
    .svg-label {{ fill:#334155; font-size:11.5px; font-weight:600; }}
    .svg-val {{ fill:#0f172a; font-size:10.5px; font-weight:600; }}
    table {{ width:100%; border-collapse:collapse; font-size:0.85rem; }}
    th, td {{ padding:9px 11px; border-bottom:1px solid var(--border); text-align:left; white-space:nowrap; }}
    th {{ background:#f1f5f9; font-size:0.76rem; text-transform:uppercase; color:var(--muted); }}
    td.num, th.num {{ text-align:right; font-variant-numeric:tabular-nums; }}
    .table-wrap {{ overflow-x:auto; border:1px solid var(--border); border-radius:10px; }}
    .badge-best {{ background:#d1fae5; color:#047857; padding:2px 7px; border-radius:999px; font-size:0.72rem; font-weight:700; margin-left:6px; }}
    pre {{ background:#0f172a; color:#e2e8f0; padding:14px; border-radius:10px; overflow-x:auto; font-size:0.8rem; }}
  </style>
</head>
<body>
  <header class="topbar">
    <div class="brand">{_logo_img_html()} <span style="color:#cbd5e1">|</span> <span style="color:#64748b;font-weight:600;font-size:0.9rem;">Benchmark Multi-Seed</span></div>
    <span class="muted">Generato il {generated_at}</span>
  </header>
  <main>
    <section class="card">
      <h1>Benchmark Multi-Seed — {escape(scenario_path.name)}</h1>
      <div class="chips">
        <span class="chip">Policy: <strong>{escape(", ".join(modes))}</strong></span>
        <span class="chip">Seed out-of-sample: <strong>{len(seeds)}</strong> ({seeds[0]}..{seeds[-1]})</span>
        <span class="chip">Arrivi per replica: <strong>{arrivals}</strong></span>
        <span class="chip">Migliore (reward media): <strong>{escape(best_mode)}</strong></span>
      </div>
    </section>
    <section class="card">
      <h2>Riepilogo statistico (media ± deviazione standard)</h2>
      <div class="table-wrap">
        <table>
          <thead><tr>
            <th>Policy</th><th class="num">Completate</th><th class="num">Rifiutate</th><th class="num">Cold %</th>
            <th class="num">Risposta media</th><th class="num">p95</th><th class="num">Out / In</th>
            <th class="num">Energia (kWh)</th><th class="num">Costo D (req·s)</th><th class="num">Reward totale</th>
          </tr></thead>
          <tbody>{"".join(summary_rows)}</tbody>
        </table>
      </div>
    </section>
    <section class="grid">
      <div class="card"><h3>Reward totale (più alta / meno negativa è meglio)</h3>{chart_rew}</div>
      <div class="card"><h3>Richieste rifiutate (media ± std)</h3>{chart_rej}</div>
      <div class="card"><h3>Energia consumata in kWh (media ± std)</h3>{chart_ene}</div>
      <div class="card"><h3>Costo D — eccesso SLO in req·s (media ± std)</h3>{chart_d}</div>
    </section>
    <section class="card">
      <h2>Dettaglio per singolo seed</h2>
      <div class="table-wrap">
        <table>
          <thead><tr>
            <th>Seed</th><th>Policy</th><th class="num">Completate</th><th class="num">Rifiutate</th>
            <th class="num">Risposta media</th><th class="num">p95</th><th class="num">Out / In</th>
            <th class="num">Energia</th><th class="num">Costo D</th><th class="num">Reward</th>
          </tr></thead>
          <tbody>{"".join(seed_rows)}</tbody>
        </table>
      </div>
    </section>
  </main>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", type=Path, default=ROOT_DIR / "examples/scenarios/training.toml")
    parser.add_argument("--modes", type=str, default="Hold,Threshold,PPO", help="Elenco policy separate da virgola (es. Hold,Threshold,PPO,DDQN)")
    parser.add_argument("--seeds", type=int, default=10, help="Numero di seed out-of-sample (default: 10)")
    parser.add_argument("--base-seed", type=int, default=99000, help="Primo seed di valutazione (default: 99000)")
    parser.add_argument("--arrivals", type=int, default=3200, help="Numero di arrivi per replica (default: 3200)")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory in cui salvare HTML e CSV")
    args = parser.parse_args()

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    seeds = [args.base_seed + i for i in range(args.seeds)]
    base_scenario = Scenario.load(args.scenario)

    rows: list[SeedRunMetrics] = []
    for seed in seeds:
        for mode in modes:
            res = _run_single(base_scenario, mode, seed, args.arrivals)
            rows.append(res)
            print(
                f"seed={seed} | {mode:<10} | ok={res.completed:<5} rej={res.rejected:<4} | "
                f"E={res.energy_kwh:.5f} kWh | D={res.d_cost_req_s:7.1f} | R={res.reward:8.2f}",
                flush=True,
            )

    agg = _aggregate_by_mode(modes, rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "benchmark.csv"
    html_path = args.output_dir / "benchmark.html"

    _write_csv(csv_path, rows)
    html_path.write_text(
        _render_html(
            scenario_path=args.scenario,
            modes=modes,
            seeds=seeds,
            arrivals=args.arrivals,
            rows=rows,
            agg=agg,
        ),
        encoding="utf-8",
    )

    print("\n=== Riepilogo Multi-Seed (media ± std) ===")
    for mode in modes:
        m = agg[mode]
        print(
            f"  {mode:<10} | ok={m['completed'][0]:6.1f}±{m['completed'][1]:4.1f} | "
            f"rej={m['rejected'][0]:5.1f}±{m['rejected'][1]:4.1f} | "
            f"E={m['energy_kwh'][0]:.5f}±{m['energy_kwh'][1]:.5f} kWh | "
            f"D={m['d_cost_req_s'][0]:6.1f}±{m['d_cost_req_s'][1]:5.1f} | "
            f"R={m['reward'][0]:7.2f}±{m['reward'][1]:5.2f}"
        )
    print(f"\nCSV:  {csv_path}")
    print(f"HTML: {html_path}")


if __name__ == "__main__":
    main()
