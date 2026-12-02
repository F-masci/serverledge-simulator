"""Contabilità continua di energia K_t, attese D_t, reward e osservazioni per regione."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from simulator.observer.notifications import (
    ContainerStateChanged, NodeRegistered, NodeRemoved, Notification, RequestAccepted,
    RequestArrived, RequestCompleted, RequestDelivered, RequestForwarded, RequestQueued,
    RequestRejected,
)
from scaler.config import RewardConfig
from scaler.contracts import FEATURES_PER_RING, RingObservation, ZoneObservation
from scaler.core import ObservationEncoder, RewardCalculator

from .actuator import RegionActuator, RingActuator

if TYPE_CHECKING:
    from simulator.model.execution.request import Request
    from simulator.model.topology.node import Node

_JOULES_PER_KWH = 3_600_000.0


@dataclass
class _NodePowerState:
    """Stato di potenza istantanea (W) e costo di allocazione di un nodo nel tempo."""

    ring_actuator: RingActuator
    used_cpus: float
    total_cpus: float
    draining: bool = False


@dataclass
class _PendingRequest:
    """Tracciamento in memoria di una richiesta pendente nella regione."""

    enter_time_s: float
    ring_id: str | None
    slo_target_s: float | None


@dataclass
class IntervalSnapshot:
    """Riepilogo chiuso di un intervallo di controllo [t - Delta, t]."""

    start_s: float
    end_s: float
    energy_kwh: float
    allocation_cost: float
    k_cost: float
    wait_req_s: float
    rejection_penalty_req_s: float
    d_cost_req_s: float
    reward: float
    ring_observations: dict[str, dict[str, float | int]]
    feature_vector: np.ndarray


class RegionAccounting:
    """
    Traccia in tempo continuo costi infrastrutturali K_t, tempi di permanenza D_t
    e osservazioni per ring di una singola regione.

    Implementa la reward a due termini della rev-1:
        r_t = -[w_K * K_t / K_ref + w_T * D_t / D_ref]
    dove:
      - K_t integra energia (kWh) su tutte le fasi (idle, esecuzione, boot, drain)
        più l'eventuale costo di allocazione;
      - D_t integra N_pendenti(u) du (richiesta-secondi) più max(0, T_timeout - a)
        per ogni richiesta rifiutata/fallita di età a.
    """

    def __init__(
        self,
        actuator: RegionActuator,
        reward_config: RewardConfig,
        *,
        interval_s: float,
        history_length: int = 1,
    ) -> None:
        self._actuator = actuator
        self._region = actuator.region
        self._reward_config = reward_config
        self._interval_s = interval_s
        self._history_length = history_length

        # Istante di avanzamento degli integrali continui e inizio intervallo corrente.
        self._last_time_s = 0.0
        self._interval_start_s = 0.0

        # Stato potenza nodi attivi e in drain (chiave = oggetto Node) per i soli ring gestiti.
        self._node_power: dict[Node, _NodePowerState] = {}
        infra = self._region.infrastructure
        assert infra is not None
        self._scoped_rings = len(actuator.rings) < len(infra.rings)
        for ring_act in actuator.rings.values():
            for node in ring_act.ring:
                self._node_power[node] = _NodePowerState(
                    ring_actuator=ring_act,
                    used_cpus=node.resources.used_cpus,
                    total_cpus=node.resources.total_cpus,
                    draining=False,
                )

        # Richieste pendenti nella regione indicizzate direttamente per oggetto Request.
        self._pending: dict[Request, _PendingRequest] = {}
        # Attivo appena viene osservata almeno una funzione con SLO configurato:
        # in quel caso le funzioni prive di SLO non vengono considerate nel costo QoS D_t.
        self._slo_mode = False

        # Accumulatori di intervallo per ring e totali regionali.
        self._interval_energy_j_by_ring: dict[str, float] = dict.fromkeys(actuator.ring_order, 0.0)
        self._interval_alloc_by_ring: dict[str, float] = dict.fromkeys(actuator.ring_order, 0.0)
        self._interval_wait_req_s_by_ring: dict[str, float] = dict.fromkeys(actuator.ring_order, 0.0)
        self._interval_rej_pen_by_ring: dict[str, float] = dict.fromkeys(actuator.ring_order, 0.0)
        self._interval_arrivals_by_ring: dict[str, int] = dict.fromkeys(actuator.ring_order, 0)
        self._interval_rejections_by_ring: dict[str, int] = dict.fromkeys(actuator.ring_order, 0)
        self._interval_wait_req_s_total = 0.0
        self._interval_rej_pen_total = 0.0

        # Accumulatori cumulativi dell'intera replica.
        self.total_energy_kwh = 0.0
        self.total_allocation_cost = 0.0
        self.total_k_cost = 0.0
        self.total_wait_req_s = 0.0
        self.total_rejection_penalty_req_s = 0.0
        self.total_d_cost_req_s = 0.0
        self.total_reward = 0.0
        self.intervals_closed = 0
        self.total_energy_kwh_by_ring: dict[str, float] = dict.fromkeys(actuator.ring_order, 0.0)
        self.total_d_cost_by_ring: dict[str, float] = dict.fromkeys(actuator.ring_order, 0.0)

        # Encoder e calcolatore reward condivisi con il core indipendente dal simulatore.
        self._encoder = ObservationEncoder(
            actuator.ring_order, reward_config, interval_s=interval_s, history_length=history_length,
        )
        self._reward_calc = RewardCalculator(reward_config)

    ### Properties ###

    @property
    def obs_dim(self) -> int:
        """Dimensione del vettore di osservazione concatenato sullo storico breve."""
        return self._encoder.obs_dim

    ### Continuous-Time Integration ###

    def _instant_power_w(self, state: _NodePowerState) -> float:
        """Calcola la potenza istantanea (W) del nodo in base a fase e utilizzo CPU."""
        cfg = state.ring_actuator.config
        base_w = cfg.effective_drain_power_w if state.draining else cfg.idle_power_w
        util = min(1.0, max(0.0, state.used_cpus / state.total_cpus)) if state.total_cpus > 0 else 0.0
        return base_w + max(0.0, cfg.max_power_w - base_w) * util

    def advance_to(self, now: float) -> None:
        """Avanza gli integrali continui di energia, allocazione e richieste pendenti fino a now."""
        if now <= self._last_time_s:
            return
        t_start = self._last_time_s
        dt = now - t_start
        self._last_time_s = now

        self._advance_active_nodes(dt)
        self._advance_provisioning_nodes(dt)
        self._advance_pending_requests(t_start, now)

    def _advance_active_nodes(self, dt: float) -> None:
        """Integra energia e costo di allocazione dei nodi pronti e in drain."""
        for state in self._node_power.values():
            ring_id = state.ring_actuator.ring_id
            self._interval_energy_j_by_ring[ring_id] += self._instant_power_w(state) * dt
            alloc_rate = state.ring_actuator.config.allocation_cost_per_s
            if alloc_rate > 0.0:
                self._interval_alloc_by_ring[ring_id] += alloc_rate * dt

    def _advance_provisioning_nodes(self, dt: float) -> None:
        """Integra energia e costo di allocazione dei nodi in fase di boot."""
        for ring_id, ring_act in self._actuator.rings.items():
            prov_count = ring_act.provisioning_count
            if prov_count <= 0:
                continue
            self._interval_energy_j_by_ring[ring_id] += (
                prov_count * ring_act.config.effective_boot_power_w * dt
            )
            if ring_act.config.allocation_cost_per_s > 0.0:
                self._interval_alloc_by_ring[ring_id] += (
                    prov_count * ring_act.config.allocation_cost_per_s * dt
                )

    def _advance_pending_requests(self, t_start: float, t_end: float) -> None:
        """Integra il contributo QoS delle richieste pendenti su `[t_start, t_end]`."""
        n_pending = len(self._pending)
        if n_pending <= 0:
            return
        if not self._slo_mode:
            dt = t_end - t_start
            self._interval_wait_req_s_total += n_pending * dt
            for pending in self._pending.values():
                if pending.ring_id is not None and pending.ring_id in self._interval_wait_req_s_by_ring:
                    self._interval_wait_req_s_by_ring[pending.ring_id] += dt
            return

        # Modalità SLO per funzione: integra solo l'eccesso oltre `slo_target_s`
        # e ignora le funzioni che non hanno uno SLO configurato (`slo_target_s is None`).
        for pending in self._pending.values():
            if pending.slo_target_s is None:
                continue
            eff_start = max(t_start, pending.enter_time_s + pending.slo_target_s)
            if t_end > eff_start:
                excess = t_end - eff_start
                self._interval_wait_req_s_total += excess
                if pending.ring_id is not None and pending.ring_id in self._interval_wait_req_s_by_ring:
                    self._interval_wait_req_s_by_ring[pending.ring_id] += excess

    ### Actuator Hooks ###

    def complete_drain(self, node: Node, now: float) -> None:
        """Completa il drain di un nodo e rimuove il suo stato di potenza dalla contabilità."""
        self.advance_to(now)
        self._node_power.pop(node, None)

    ### Observer Notification Handling ###

    def on_notification(self, notification: Notification) -> None:
        """Aggiorna in tempo continuo contabilità energetica, richieste pendenti e drain."""
        now = notification.sim_time_s
        match notification:
            case NodeRegistered():
                self._on_node_registered(notification, now)
            case NodeRemoved():
                self._on_node_removed(notification, now)
            case ContainerStateChanged():
                self._on_container_state_changed(notification, now)
            case RequestArrived():
                self._on_request_arrived(notification, now)
            case RequestDelivered():
                self._on_request_delivered(notification, now)
            case RequestForwarded():
                self._on_request_forwarded(notification, now)
            case RequestQueued() | RequestAccepted():
                self._on_request_assigned(notification, now)
            case RequestCompleted():
                self._on_request_completed(notification, now)
            case RequestRejected():
                self._on_request_rejected(notification, now)

    def _on_node_registered(self, notification: NodeRegistered, now: float) -> None:
        if notification.region is not self._region:
            return
        ring_act = self._actuator.ring_actuator_for(notification.ring)
        if ring_act is None:
            return
        self.advance_to(now)
        self._node_power[notification.node] = _NodePowerState(
            ring_actuator=ring_act,
            used_cpus=notification.resources.used_cpus,
            total_cpus=notification.resources.total_cpus,
            draining=False,
        )

    def _on_node_removed(self, notification: NodeRemoved, now: float) -> None:
        if notification.region is not self._region:
            return
        self.advance_to(now)
        state = self._node_power.get(notification.node)
        if state is not None:
            state.draining = True
            state.used_cpus = notification.resources.used_cpus

    def _on_container_state_changed(self, notification: ContainerStateChanged, now: float) -> None:
        if notification.region is not self._region:
            return
        self.advance_to(now)
        state = self._node_power.get(notification.node)
        if state is not None and notification.resources is not None:
            state.used_cpus = notification.resources.used_cpus
        self._actuator.check_node_drain(notification.node, now)

    def _on_request_arrived(self, notification: RequestArrived, now: float) -> None:
        if notification.region is not self._region:
            return
        self.advance_to(now)
        slo_s = notification.request.function.slo_target_s
        if slo_s is not None:
            self._slo_mode = True
        self._pending[notification.request] = _PendingRequest(enter_time_s=now, ring_id=None, slo_target_s=slo_s)

    def _on_request_delivered(self, notification: RequestDelivered, now: float) -> None:
        if notification.region is not self._region:
            return
        self.advance_to(now)
        slo_s = notification.request.function.slo_target_s
        if slo_s is not None:
            self._slo_mode = True
        self._pending.setdefault(
            notification.request,
            _PendingRequest(enter_time_s=now, ring_id=None, slo_target_s=slo_s),
        )

    def _on_request_forwarded(self, notification: RequestForwarded, now: float) -> None:
        if notification.source_region is not self._region:
            return
        self.advance_to(now)
        self._pending.pop(notification.request, None)

    def _on_request_assigned(self, notification: RequestQueued | RequestAccepted, now: float) -> None:
        if notification.region is not self._region:
            return
        self.advance_to(now)
        ring_id = notification.ring.id if notification.ring is not None else None
        slo_s = notification.request.function.slo_target_s
        if slo_s is not None:
            self._slo_mode = True
        pending = self._pending.get(notification.request)
        if pending is None:
            self._pending[notification.request] = _PendingRequest(
                enter_time_s=now, ring_id=ring_id, slo_target_s=slo_s,
            )
            prev_ring = None
        else:
            prev_ring = pending.ring_id
            pending.ring_id = ring_id
            if pending.slo_target_s is None:
                pending.slo_target_s = slo_s
        if prev_ring is None and ring_id in self._interval_arrivals_by_ring:
            self._interval_arrivals_by_ring[ring_id] += 1

    def _on_request_completed(self, notification: RequestCompleted, now: float) -> None:
        if notification.request in self._pending:
            self.advance_to(now)
            self._pending.pop(notification.request, None)
        if notification.node is not None and notification.region is self._region:
            self._actuator.check_node_drain(notification.node, now)

    def _on_request_rejected(self, notification: RequestRejected, now: float) -> None:
        if notification.request not in self._pending and notification.region is not self._region:
            return
        self.advance_to(now)
        entry = self._pending.pop(notification.request, None)
        enter_t = entry.enter_time_s if entry is not None else now
        fallback_ring = entry.ring_id if entry is not None else None
        slo_s = entry.slo_target_s if entry is not None else notification.request.function.slo_target_s
        ring_id = notification.ring.id if notification.ring is not None else fallback_ring
        if self._slo_mode and slo_s is None:
            return
        age = max(0.0, now - enter_t)
        accrued_excess = max(0.0, age - (slo_s or 0.0))
        penalty = max(0.0, self._reward_config.timeout_penalty_s - accrued_excess)
        self._interval_rej_pen_total += penalty
        if ring_id is not None and ring_id in self._interval_rej_pen_by_ring:
            self._interval_rej_pen_by_ring[ring_id] += penalty
            self._interval_rejections_by_ring[ring_id] += 1

    ### Interval Closure & Observation Construction ###

    def zone_observation(self, now: float) -> ZoneObservation:
        """Costruisce il DTO immutabile `ZoneObservation` (compatibile con gRPC/infrascaler)."""
        self.advance_to(now)
        energy_kwh_by_ring = {
            r: joules / _JOULES_PER_KWH for r, joules in self._interval_energy_j_by_ring.items()
        }
        backlog_by_ring: dict[str, list[float]] = {r: [] for r in self._actuator.ring_order}
        for pending in self._pending.values():
            if pending.ring_id is not None and pending.ring_id in backlog_by_ring:
                backlog_by_ring[pending.ring_id].append(max(0.0, now - pending.enter_time_s))

        rings: list[RingObservation] = []
        for ring_id in self._actuator.ring_order:
            ring_act = self._actuator.rings[ring_id]
            ready_nodes = tuple(ring_act.ring)
            total_cpus = sum(n.resources.total_cpus for n in ready_nodes)
            used_cpus = sum(n.resources.used_cpus for n in ready_nodes)
            total_mem = sum(n.resources.total_memory for n in ready_nodes)
            busy_mem = sum(n.resources.busy_pool_used_mem for n in ready_nodes)
            ages = backlog_by_ring[ring_id]
            rings.append(RingObservation(
                ring_id=ring_id,
                recent_arrivals=self._interval_arrivals_by_ring[ring_id],
                backlog_count=len(ages),
                backlog_max_age_s=max(ages) if ages else 0.0,
                cpu_utilization=used_cpus / total_cpus if total_cpus > 0 else 0.0,
                memory_utilization=busy_mem / total_mem if total_mem > 0 else 0.0,
                ready_nodes=ring_act.ready_count,
                provisioning_nodes=ring_act.provisioning_count,
                draining_nodes=ring_act.draining_count,
                est_remaining_boot_s=ring_act.estimated_remaining_boot_s(now),
                remaining_quota=ring_act.remaining_quota,
                min_nodes=ring_act.min_nodes,
                max_nodes=ring_act.max_nodes,
                boot_time_s=ring_act.config.boot_time_s,
                interval_energy_kwh=energy_kwh_by_ring[ring_id],
                interval_delay_req_s=(
                    self._interval_wait_req_s_by_ring[ring_id] + self._interval_rej_pen_by_ring[ring_id]
                ),
                interval_rejections=self._interval_rejections_by_ring[ring_id],
                can_scale_out=ring_act.can_scale_out(now),
                can_scale_in=ring_act.can_scale_in(now),
            ))

        # Se lo scaler gestisce un sottoinsieme dei ring della regione (es. solo `edge-x86`),
        # D_t aggrega esclusivamente attese e penalità dei ring gestiti.
        wait_req_s = (
            sum(self._interval_wait_req_s_by_ring.values())
            if self._scoped_rings
            else self._interval_wait_req_s_total
        )
        rej_pen_req_s = (
            sum(self._interval_rej_pen_by_ring.values())
            if self._scoped_rings
            else self._interval_rej_pen_total
        )
        return ZoneObservation(
            region_id=self._region.name,
            timestamp_s=now,
            state_version=self._actuator.state_version,
            rings=tuple(rings),
            interval_energy_kwh=sum(energy_kwh_by_ring.values()),
            interval_allocation_cost=sum(self._interval_alloc_by_ring.values()),
            interval_wait_req_s=wait_req_s,
            interval_rejection_penalty_req_s=rej_pen_req_s,
        )

    def observe(self, now: float) -> tuple[dict[str, dict[str, float | int]], np.ndarray]:
        """Costruisce l'osservazione strutturata e il vettore normalizzato allo stato corrente."""
        zone_obs = self.zone_observation(now)
        ring_obs = {ring.ring_id: ring.to_metrics_dict() for ring in zone_obs.rings}
        return ring_obs, self._encoder.peek(zone_obs)

    def close_interval(self, now: float, *, record_step: bool = True) -> IntervalSnapshot:
        """Chiude l'intervallo [interval_start_s, now], calcola K_t, D_t, reward e osservazione."""
        zone_obs = self.zone_observation(now)
        breakdown = self._reward_calc.compute(zone_obs)
        stacked_vec = self._encoder.push(zone_obs)
        ring_obs = {ring.ring_id: ring.to_metrics_dict() for ring in zone_obs.rings}

        energy_kwh = zone_obs.interval_energy_kwh
        allocation_cost = zone_obs.interval_allocation_cost
        wait_req_s = zone_obs.interval_wait_req_s
        rej_pen_s = zone_obs.interval_rejection_penalty_req_s

        # Aggiorna i totali cumulativi della replica.
        self.total_energy_kwh += energy_kwh
        self.total_allocation_cost += allocation_cost
        self.total_k_cost += breakdown.k_cost
        self.total_wait_req_s += wait_req_s
        self.total_rejection_penalty_req_s += rej_pen_s
        self.total_d_cost_req_s += breakdown.d_cost_req_s
        for ring in zone_obs.rings:
            self.total_energy_kwh_by_ring[ring.ring_id] += ring.interval_energy_kwh
            self.total_d_cost_by_ring[ring.ring_id] += ring.interval_delay_req_s
        if record_step:
            self.total_reward += breakdown.reward
            self.intervals_closed += 1

        snapshot = IntervalSnapshot(
            start_s=self._interval_start_s,
            end_s=now,
            energy_kwh=energy_kwh,
            allocation_cost=allocation_cost,
            k_cost=breakdown.k_cost,
            wait_req_s=wait_req_s,
            rejection_penalty_req_s=rej_pen_s,
            d_cost_req_s=breakdown.d_cost_req_s,
            reward=breakdown.reward,
            ring_observations=ring_obs,
            feature_vector=stacked_vec,
        )

        # Reset accumulatori di intervallo.
        self._interval_start_s = now
        for ring_id in self._actuator.ring_order:
            self._interval_energy_j_by_ring[ring_id] = 0.0
            self._interval_alloc_by_ring[ring_id] = 0.0
            self._interval_wait_req_s_by_ring[ring_id] = 0.0
            self._interval_rej_pen_by_ring[ring_id] = 0.0
            self._interval_arrivals_by_ring[ring_id] = 0
            self._interval_rejections_by_ring[ring_id] = 0
        self._interval_wait_req_s_total = 0.0
        self._interval_rej_pen_total = 0.0

        return snapshot

    def summary(self) -> dict:
        """Restituisce il riepilogo cumulativo delle metriche di costo e reward."""
        return {
            'intervals': self.intervals_closed,
            'total_energy_kwh': self.total_energy_kwh,
            'total_allocation_cost': self.total_allocation_cost,
            'total_k_cost': self.total_k_cost,
            'total_wait_req_s': self.total_wait_req_s,
            'total_rejection_penalty_req_s': self.total_rejection_penalty_req_s,
            'total_d_cost_req_s': self.total_d_cost_req_s,
            'total_reward': self.total_reward,
            'mean_reward': (self.total_reward / self.intervals_closed) if self.intervals_closed > 0 else None,
            'pending_requests': len(self._pending),
            'by_ring': {
                ring_id: {
                    'energy_kwh': self.total_energy_kwh_by_ring[ring_id],
                    'delay_req_s': self.total_d_cost_by_ring[ring_id],
                }
                for ring_id in self._actuator.ring_order
            },
        }
