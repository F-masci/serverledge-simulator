"""Compare a real replay with the simulator at the last scheduled arrival."""

import argparse
import json
import os
import webbrowser
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import mean

from numpy import percentile
from simulator.core.simulation import Simulation
from simulator.io.scaler import ScalerMode
from simulator.io.scenario import Scenario
from simulator.observer import (
    NodeRegistered, NodeRemoved, Notification, RequestArrived, RequestCompleted, RequestRejected, observer,
)
from simulator.utils.report import _percent, _seconds, _table

from replay import Arrival
from report_html import render_html_report


def _safe_cli_path(path: Path) -> Path:
    """Risolve il percorso canonico e verifica che resti nella directory di lavoro corrente."""
    resolved = os.path.realpath(path)
    base_dir = os.path.realpath(os.getcwd())
    if resolved != base_dir and not resolved.startswith(base_dir + os.sep):
        raise ValueError(f"Percorso fuori dalla directory consentita: {path}")
    return Path(resolved)


@dataclass(frozen=True)
class Outcome:
    function: str
    status: str
    response_s: float | None = None
    service_s: float | None = None
    warm: bool | None = None
    node: str | None = None
    region: str | None = None


def format_placement(outcomes: list[Outcome]) -> str:
    """Formatta la distribuzione dei nodi/regioni di esecuzione per le richieste completate."""
    counts = Counter(
        (item.node or "-", item.region or "-")
        for item in outcomes
        if item.status == "completed"
    )
    if not counts:
        return "nessuna"
    return ", ".join(f"{node} [{region}] ×{count}" for (node, region), count in counts.most_common())


def summarize(outcomes: list[Outcome]) -> tuple[object, ...]:
    counts = Counter(item.status for item in outcomes)
    completed = [item for item in outcomes if item.status == "completed"]
    durations = [item.response_s for item in completed if item.response_s is not None]
    services = [item.service_s for item in completed if item.service_s is not None]
    starts = [item.warm for item in completed if item.warm is not None]
    return (
        len(outcomes), counts["completed"], counts["rejected"], counts["pending"], counts["error"],
        _percent(starts.count(False) / len(starts) if starts else None),
        _seconds(mean(durations) if durations else None),
        _seconds(float(percentile(durations, 95)) if durations else None),
        _seconds(mean(services) if services else None),
    )


def _load_replay_rows(results_path: Path) -> dict[int, dict]:
    """Carica e valida le righe JSONL prodotte dal replay reale."""
    rows: dict[int, dict] = {}
    for line in results_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        sequence = row["sequence"]
        if sequence in rows:
            raise ValueError(f"Sequenza duplicata: {sequence}")
        rows[sequence] = row
    if not rows or set(rows) != set(range(1, len(rows) + 1)):
        raise ValueError("Il file deve contenere un record per ogni richiesta, numerate da 1")
    return rows


def _simulate_outcomes(
    scenario: Scenario, total_requests: int,
) -> tuple[list[Arrival], list[Outcome], dict | None, list[dict]]:
    """Esegue la traccia sul simulatore e raccoglie esiti, metriche scaler ed eventi di topologia."""
    recorded_arrivals: list[tuple[int, str, float, object]] = []
    simulated: Counter[str] = Counter()
    simulated_outcomes: list[Outcome] = []
    sim_scaling_events: list[dict] = []
    simulation = Simulation(scenario)

    def record(event: Notification) -> None:
        if isinstance(event, RequestArrived) and event.run_id == simulation.run_id:
            recorded_arrivals.append((len(recorded_arrivals) + 1, event.function.name, event.sim_time_s, event.request))
        elif isinstance(event, RequestCompleted):
            node_name = event.node.id.key if event.node is not None else None
            fallback_region = event.region.name if getattr(event, "region", None) is not None else None
            region_name = event.node.region.name if event.node is not None else fallback_region
            simulated_outcomes.append(Outcome(
                event.function.name, "completed", event.response_time_s,
                event.service_time_s, event.request.warm, node_name, region_name,
            ))
            simulated[event.function.name] += 1
        elif isinstance(event, RequestRejected):
            simulated_outcomes.append(Outcome(event.function.name, "rejected"))
            simulated[event.function.name] += 1
        elif isinstance(event, NodeRegistered) and event.sim_time_s > 0.0 and event.region.name == scenario.primary_region:
            sim_scaling_events.append({
                "time_s": event.sim_time_s,
                "action": "scale_out",
                "node": event.node.id.key,
                "ring": event.ring.id,
            })
        elif isinstance(event, NodeRemoved) and event.sim_time_s > 0.0 and event.region.name == scenario.primary_region:
            sim_scaling_events.append({
                "time_s": event.sim_time_s,
                "action": "scale_in",
                "node": event.node.id.key,
                "ring": event.ring.id,
            })

    unsubscribe = observer.subscribe(record)
    try:
        simulation.run(arrivals=total_requests)
    finally:
        unsubscribe()

    arrivals: list[Arrival] = []
    for seq, fn_name, arrival_s, req in recorded_arrivals:
        duration = req.service_duration
        if duration is None:
            assert req.function.sampler is not None
            duration = req.function.sampler.service.sample()
        arrivals.append(Arrival(seq, fn_name, arrival_s, duration))

    primary_region = simulation.regions.get(scenario.primary_region)
    sim_scaler = (
        primary_region.scaler.metrics_snapshot()
        if primary_region is not None and primary_region.scaler is not None
        else None
    )

    functions = Counter(arrival.function for arrival in arrivals)
    for name, count in (functions - simulated).items():
        simulated_outcomes.extend(Outcome(name, "pending") for _ in range(count))
    return arrivals, simulated_outcomes, sim_scaler, sim_scaling_events


def _build_real_outcomes(arrivals: list, rows: dict[int, dict], cutoff: float) -> list[Outcome]:
    """Converte i record del replay reale in `Outcome` coerenti con il cutoff temporale."""
    real_outcomes: list[Outcome] = []
    for arrival in arrivals:
        row = rows[arrival.sequence]
        if (row.get("function"), row.get("arrival_s"), row.get("service_s")) != (
            arrival.function, arrival.arrival_s, arrival.service_s,
        ):
            raise ValueError(f"La richiesta #{arrival.sequence} differisce dalla traccia. Verifica scenario e seed.")

        end = row["sent_s"] + row["response_s"]
        if end > cutoff:
            real_outcomes.append(Outcome(arrival.function, "pending"))
        elif row["success"]:
            response = row["response"]
            real_outcomes.append(Outcome(
                arrival.function, "completed", row["response_s"],
                response.get("Duration"), response.get("IsWarmStart"),
                response.get("ExecutionNode"), response.get("ExecutionArea"),
            ))
        else:
            status = "rejected" if row["http_status"] == 429 else "error"
            real_outcomes.append(Outcome(arrival.function, status))
    return real_outcomes


def _scaler_summary_row(system_label: str, stats: dict | None) -> tuple[object, ...]:
    """Estrae una riga tabellare leggibile dallo snapshot metriche dello scaler (simulato o reale)."""
    if not stats:
        return (system_label, "n.d.", "n.d.", "n.d.", "n.d.", "n.d.", "n.d.", "n.d.")
    actuator = stats.get("actuator", {})
    costs = stats.get("costs", {})
    so_req = actuator.get("scale_out_requested", 0)
    so_ok = actuator.get("scale_out_completed", 0)
    si_req = actuator.get("scale_in_requested", 0)
    si_ok = actuator.get("scale_in_completed", 0)
    energy = costs.get("total_energy_kwh")
    d_cost = costs.get("total_d_cost_req_s")
    reward = costs.get("total_reward")
    return (
        system_label,
        stats.get("mode", "n.d."),
        stats.get("decisions", 0),
        f"{so_req}/{so_ok}",
        f"{si_req}/{si_ok}",
        f"{energy:.5f} kWh" if isinstance(energy, (int, float)) else "n.d.",
        f"{d_cost:.2f} req·s" if isinstance(d_cost, (int, float)) else "n.d.",
        f"{reward:.3f}" if isinstance(reward, (int, float)) else "n.d.",
    )


def _with_overrides(
    scenario: Scenario,
    *,
    mode_name: str | None = None,
    seed: int | None = None,
) -> Scenario:
    """Restituisce una copia dello scenario con modalità scaler e/o seed sovrascritti."""
    if not mode_name and seed is None:
        return scenario
    new_regions = dict(scenario.regions)
    if mode_name:
        mode = ScalerMode(mode_name)
        reg_name = scenario.primary_region
        reg_cfg = scenario.regions[reg_name]
        base_scaler = reg_cfg.scaler if reg_cfg.scaler is not None else scenario.scaler
        new_regions[reg_name] = replace(reg_cfg, scaler=replace(base_scaler, mode=mode))
    functions = [replace(fn, sampler=None) for fn in scenario.function_registry.values()]
    copied = object.__new__(Scenario)
    object.__setattr__(copied, "seed", scenario.seed if seed is None else seed)
    object.__setattr__(copied, "load_balancer", scenario.load_balancer)
    object.__setattr__(copied, "load_balancer_replicas", scenario.load_balancer_replicas)
    object.__setattr__(copied, "load_balancer_resource_cache", scenario.load_balancer_resource_cache)
    object.__setattr__(copied, "load_balancer_refresh_interval_s", scenario.load_balancer_refresh_interval_s)
    object.__setattr__(copied, "scaler", scenario.scaler)
    object.__setattr__(copied, "scheduler", scenario.scheduler)
    object.__setattr__(copied, "containers", scenario.containers)
    object.__setattr__(copied, "primary_region", scenario.primary_region)
    object.__setattr__(copied, "regions", new_regions)
    object.__setattr__(copied, "invocation", scenario.invocation)
    registry = copied._register_functions(functions)
    object.__setattr__(copied, "function_registry", dict(registry))
    return copied


def _print_comparison_tables(
    cutoff: float,
    functions: Counter[str],
    simulated_outcomes: list[Outcome],
    real_outcomes: list[Outcome],
    rows: dict[int, dict],
    sim_scaler: dict | None = None,
    real_scaler: dict | None = None,
    *,
    label_a: str = "Simulatore",
    label_b: str = "Reale",
) -> None:
    """Stampa le tabelle testuali di confronto tra i due sistemi/configurazioni."""
    headers = ("Sistema", "Arrivi", "Completate", "Rifiutate", "Pendenti", "Errori",
               "Cold %", "Risposta media", "p95", "Servizio medio")
    print(f"Confronto a t = {_seconds(cutoff)} dall'inizio della traccia")
    print(_table("Invocazioni e latenza", headers, [
        (label_a, *summarize(simulated_outcomes)), (label_b, *summarize(real_outcomes)),
    ]))
    if sim_scaler is not None or real_scaler is not None:
        print()
        scaler_headers = (
            "Sistema", "Modalità", "Decisioni",
            "Scale-out (req/ok)", "Scale-in (req/ok)",
            "Energia", "Costo D", "Reward totale",
        )
        print(_table("Metriche Autoscaler", scaler_headers, [
            _scaler_summary_row(label_a, sim_scaler),
            _scaler_summary_row(label_b, real_scaler),
        ]))
    print()
    print(_table("Invocazioni per funzione", ("Funzione", *headers), (
        (name, system, *summarize([item for item in outcomes if item.function == name]))
        for name in sorted(functions)
        for system, outcomes in ((label_a, simulated_outcomes), (label_b, real_outcomes))
    )))
    print()
    print(_table(
        "Placement e forwarding per funzione",
        ("Funzione", label_a, label_b),
        (
            (
                name,
                format_placement([item for item in simulated_outcomes if item.function == name]),
                format_placement([item for item in real_outcomes if item.function == name]),
            )
            for name in sorted(functions)
        ),
    ))
    if rows:
        print(f'\nEsito finale del replay reale: {sum(row["success"] for row in rows.values())}/{len(rows)} riuscite.')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="?", type=Path, help="File JSONL prodotto dal replay reale (ometti con --sim-vs-sim)")
    parser.add_argument("--scenario", type=Path,
                        default=Path(__file__).resolve().parents[1] / "scenarios/validation.toml")
    parser.add_argument("--scenario-b", type=Path, default=None, help="Secondo file scenario per confronto simulazione vs simulazione")
    parser.add_argument("--sim-vs-sim", action="store_true", help="Confronta due run di simulazione invece di simulatore vs reale")
    parser.add_argument("--arrivals", type=int, default=2000, help="Numero di arrivi per --sim-vs-sim (default: 2000)")
    parser.add_argument("--seed", type=int, default=None, help="Sovrascrive il seed dello scenario (utile per valutare su tracce non viste in training)")
    parser.add_argument("--mode-a", type=str, default=None, help="Sovrascrive scaler.mode per la run A (es. Hold, None, Threshold, PPO)")
    parser.add_argument("--mode-b", type=str, default=None, help="Sovrascrive scaler.mode per la run B (es. PPO, Threshold, Hold)")
    parser.add_argument("--label-a", type=str, default=None, help="Etichetta personalizzata per la run A")
    parser.add_argument("--label-b", type=str, default=None, help="Etichetta personalizzata per la run B")
    parser.add_argument("--real-scaler", type=Path, help="File JSON delle metriche dello Zone Controller reale")
    parser.add_argument("--html", type=Path, help="Salva un report grafico HTML autonomo al percorso indicato")
    parser.add_argument("--title", type=str, default="Confronto Serverledge", help="Titolo del report HTML")
    parser.add_argument("--open", action="store_true", help="Apri automaticamente il report HTML nel browser")
    args = parser.parse_args()

    sim_vs_sim = args.sim_vs_sim or args.results is None

    try:
        scenario_path = _safe_cli_path(args.scenario)
        scenario_b_path = _safe_cli_path(args.scenario_b) if args.scenario_b else scenario_path
        html_path = _safe_cli_path(args.html) if args.html else None
        results_path = _safe_cli_path(args.results) if args.results else None
        real_scaler_path = _safe_cli_path(args.real_scaler) if args.real_scaler else None
        rows = _load_replay_rows(results_path) if (not sim_vs_sim and results_path is not None) else {}
        real_scaler = (
            json.loads(real_scaler_path.read_text(encoding="utf-8"))
            if (not sim_vs_sim and real_scaler_path is not None)
            else None
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))

    scenario_a = _with_overrides(Scenario.load(scenario_path), mode_name=args.mode_a, seed=args.seed)
    total_arrivals = args.arrivals if sim_vs_sim else len(rows)
    arrivals, outcomes_a, scaler_a, events_a = _simulate_outcomes(scenario_a, total_arrivals)
    cutoff = arrivals[-1].arrival_s

    if sim_vs_sim:
        scenario_b = _with_overrides(Scenario.load(scenario_b_path), mode_name=args.mode_b, seed=args.seed)
        _, outcomes_b, scaler_b, events_b = _simulate_outcomes(scenario_b, total_arrivals)
        mode_a_lbl = args.mode_a or (scaler_a or {}).get("mode", "None")
        mode_b_lbl = args.mode_b or (scaler_b or {}).get("mode", "None")
        label_a = args.label_a or f"Sim A ({mode_a_lbl})"
        label_b = args.label_b or f"Sim B ({mode_b_lbl})"
        display_scenario = scenario_b
    else:
        if len(arrivals) != len(rows):
            parser.error("Il numero di arrivi del simulatore differisce dal file reale")
        try:
            outcomes_b = _build_real_outcomes(arrivals, rows, cutoff)
        except ValueError as error:
            parser.error(str(error))
        scaler_b = real_scaler
        events_b = None
        label_a = args.label_a or "Simulatore"
        label_b = args.label_b or "Reale"
        display_scenario = scenario_a

    functions = Counter(arrival.function for arrival in arrivals)
    _print_comparison_tables(
        cutoff, functions, outcomes_a, outcomes_b, rows,
        sim_scaler=scaler_a, real_scaler=scaler_b,
        label_a=label_a, label_b=label_b,
    )

    if html_path is not None:
        html_content = render_html_report(
            scenario_path=scenario_path,
            results_path=results_path,
            seed=scenario_a.seed,
            cutoff_s=cutoff,
            arrivals=arrivals,
            rows=rows,
            simulated_outcomes=outcomes_a,
            real_outcomes=outcomes_b,
            sim_scaler=scaler_a,
            real_scaler=scaler_b,
            scenario=display_scenario,
            sim_scaling_events=events_a,
            b_scaling_events=events_b,
            label_a=label_a,
            label_b=label_b,
            report_title=args.title,
        )
        html_path.parent.mkdir(parents=True, exist_ok=True)
        html_path.write_text(html_content, encoding="utf-8")
        print(f"Report HTML salvato in: {html_path}")
        if args.open:
            webbrowser.open(html_path.as_uri())


if __name__ == "__main__":
    main()
