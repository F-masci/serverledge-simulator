"""Test end-to-end di `GrpcScalingBackend` e `ZoneControllerDaemon` su gRPC reale."""

from __future__ import annotations

from concurrent import futures
import unittest

import grpc

from scaler.config import RewardConfig
from scaler.contracts import CommandOutcome, ScalingActionKind, ScalingCommand
from scaler.core import ZoneController
from scaler.daemon import HoldOnlyPolicy, ThresholdBaselinePolicy, ZoneControllerDaemon
from scaler.grpc import GrpcScalingBackend
from scaler.grpc.v1 import scaling_pb2, scaling_pb2_grpc


class _FakeInfraServicer(scaling_pb2_grpc.InfraControllerServiceServicer):
    """Servicer gRPC minimale per simulare un Infra Controller Go nei test end-to-end."""

    def __init__(
        self,
        observation: scaling_pb2.RingObservation,
        *,
        fail_first_execute_after_store: bool = False,
    ) -> None:
        self._obs = observation
        self._fail_first_after_store = fail_first_execute_after_store
        self.observe_calls: list[scaling_pb2.ObserveRingRequest] = []
        self.execute_calls: list[scaling_pb2.ScalingCommand] = []
        self.status_calls: list[str] = []
        self._commands: dict[str, scaling_pb2.ScalingResult] = {}

    def ObserveRing(self, request, context):  # noqa: N802
        self.observe_calls.append(request)
        return self._obs

    def ExecuteScalingCommand(self, request, context):  # noqa: N802
        self.execute_calls.append(request)
        if request.command_id in self._commands:
            return self._commands[request.command_id]

        result = scaling_pb2.ScalingResult(
            command=request,
            outcome=scaling_pb2.COMMAND_OUTCOME_ACCEPTED,
            node_name=f'{self._obs.ring_id}-node-new',
        )
        self._commands[request.command_id] = result

        if self._fail_first_after_store and len(self.execute_calls) == 1:
            context.abort(grpc.StatusCode.DEADLINE_EXCEEDED, 'simulated timeout after accept')
        return result

    def GetCommandStatus(self, request, context):  # noqa: N802
        self.status_calls.append(request.command_id)
        if request.command_id not in self._commands:
            context.abort(grpc.StatusCode.NOT_FOUND, 'unknown command_id')
        return self._commands[request.command_id]


def _start_fake_server(servicer: _FakeInfraServicer) -> tuple[grpc.Server, str]:
    """Avvia un server gRPC locale su porta effimera e restituisce `(server, '127.0.0.1:port')`."""
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    scaling_pb2_grpc.add_InfraControllerServiceServicer_to_server(servicer, server)
    port = server.add_insecure_port('127.0.0.1:0')
    server.start()
    return server, f'127.0.0.1:{port}'


class TestGrpcZoneController(unittest.TestCase):
    def test_zone_controller_control_step_over_grpc(self) -> None:
        amd_obs = scaling_pb2.RingObservation(
            ring_id='amd64',
            timestamp_s=100.0,
            state_version=3,
            recent_arrivals=20,
            backlog_count=4,
            backlog_max_age_s=1.5,
            interval_delay_req_s=5.0,
            interval_rejections=1,
            cpu_utilization=0.88,
            memory_utilization=0.60,
            ready_nodes=1,
            provisioning_nodes=0,
            draining_nodes=0,
            est_remaining_boot_s=0.0,
            remaining_quota=2,
            min_nodes=1,
            max_nodes=3,
            boot_time_s=15.0,
            interval_energy_kwh=0.02,
            interval_allocation_cost=0.01,
            can_scale_out=True,
            can_scale_in=False,
        )
        arm_obs = scaling_pb2.RingObservation(
            ring_id='arm64',
            timestamp_s=101.0,
            state_version=2,
            recent_arrivals=5,
            backlog_count=0,
            backlog_max_age_s=0.0,
            interval_delay_req_s=1.0,
            interval_rejections=0,
            cpu_utilization=0.15,
            memory_utilization=0.10,
            ready_nodes=2,
            provisioning_nodes=0,
            draining_nodes=0,
            est_remaining_boot_s=0.0,
            remaining_quota=1,
            min_nodes=1,
            max_nodes=3,
            boot_time_s=15.0,
            interval_energy_kwh=0.01,
            interval_allocation_cost=0.02,
            can_scale_out=True,
            can_scale_in=True,
        )

        amd_srv = _FakeInfraServicer(amd_obs)
        arm_srv = _FakeInfraServicer(arm_obs)
        s1, addr1 = _start_fake_server(amd_srv)
        s2, addr2 = _start_fake_server(arm_srv)
        self.addCleanup(lambda: s1.stop(grace=0))
        self.addCleanup(lambda: s2.stop(grace=0))

        ring_endpoints = {'amd64': addr1, 'arm64': addr2}
        with GrpcScalingBackend(
            region_id='ROME',
            ring_endpoints=ring_endpoints,
            rejection_timeout_s=10.0,
        ) as backend:
            policy = ThresholdBaselinePolicy(backend.ring_ids, scale_out_threshold=0.75, scale_in_threshold=0.25)
            controller = ZoneController(
                region_id='ROME',
                ring_ids=backend.ring_ids,
                policy=policy,
                reward_config=RewardConfig(),
                interval_s=5.0,
            )
            daemon = ZoneControllerDaemon(controller=controller, backend=backend, interval_s=0.01)

            obs, cmd, result, breakdown = daemon.run_once(deterministic=True)

        # Osservazione aggregata sui due ring.
        self.assertEqual(obs.region_id, 'ROME')
        self.assertEqual(obs.state_version, 5)
        self.assertAlmostEqual(obs.interval_energy_kwh, 0.03)
        self.assertAlmostEqual(obs.interval_allocation_cost, 0.03)
        self.assertAlmostEqual(obs.interval_wait_req_s, 6.0)
        self.assertAlmostEqual(obs.interval_rejection_penalty_req_s, 10.0)
        self.assertLess(breakdown.reward, 0.0)

        # La policy a soglie deve scegliere SCALE_OUT sul ring amd64 (CPU 0.88 >= 0.75).
        self.assertEqual(cmd.action, ScalingActionKind.SCALE_OUT)
        self.assertEqual(cmd.ring_id, 'amd64')
        self.assertEqual(result.outcome, CommandOutcome.ACCEPTED)
        self.assertEqual(result.node_name, 'amd64-node-new')
        self.assertEqual(len(amd_srv.execute_calls), 1)
        self.assertEqual(len(arm_srv.execute_calls), 0)

    def test_execute_reconciles_via_get_command_status_after_timeout(self) -> None:
        obs = scaling_pb2.RingObservation(ring_id='amd64', ready_nodes=1, max_nodes=2, can_scale_out=True)
        servicer = _FakeInfraServicer(obs, fail_first_execute_after_store=True)
        server, addr = _start_fake_server(servicer)
        self.addCleanup(lambda: server.stop(grace=0))

        cmd = ScalingCommand(
            command_id='ROME-cmd-timeout-1',
            decision_id=1,
            ring_id='amd64',
            action=ScalingActionKind.SCALE_OUT,
            state_version=1,
            issued_at_s=50.0,
        )

        with GrpcScalingBackend(region_id='ROME', ring_endpoints={'amd64': addr}) as backend:
            result = backend.execute(cmd)

        # Dopo il timeout, il backend deve riconciliare via GetCommandStatus senza duplicare ExecuteScalingCommand.
        self.assertEqual(result.outcome, CommandOutcome.ACCEPTED)
        self.assertEqual(result.node_name, 'amd64-node-new')
        self.assertEqual(len(servicer.execute_calls), 1)
        self.assertEqual(servicer.status_calls, ['ROME-cmd-timeout-1'])

    def test_hold_action_completes_locally_without_rpc(self) -> None:
        obs = scaling_pb2.RingObservation(ring_id='amd64', ready_nodes=1, max_nodes=2)
        servicer = _FakeInfraServicer(obs)
        server, addr = _start_fake_server(servicer)
        self.addCleanup(lambda: server.stop(grace=0))

        with GrpcScalingBackend(region_id='ROME', ring_endpoints={'amd64': addr}) as backend:
            controller = ZoneController(
                region_id='ROME',
                ring_ids=backend.ring_ids,
                policy=HoldOnlyPolicy(),
                reward_config=RewardConfig(),
                interval_s=5.0,
            )
            daemon = ZoneControllerDaemon(controller=controller, backend=backend, interval_s=0.01)
            steps = daemon.run_forever(max_steps=2, deterministic=True, wait_first=False)

        self.assertEqual(steps, 2)
        self.assertEqual(len(servicer.observe_calls), 2)
        self.assertEqual(len(servicer.execute_calls), 0)


if __name__ == '__main__':
    unittest.main()
