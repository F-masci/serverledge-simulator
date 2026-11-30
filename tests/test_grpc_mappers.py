"""Test dei mapper Protobuf usati dal backend gRPC infrascaler.v1."""

import unittest

from scaler.contracts import (
    CommandOutcome,
    RingObservation,
    ScalingActionKind,
    ScalingCommand,
    ScalingResult,
)
from scaler.grpc import (
    command_to_proto,
    result_from_proto,
    ring_observation_from_proto,
)
from scaler.grpc.v1 import scaling_pb2


class TestGrpcMappers(unittest.TestCase):
    def test_ring_observation_from_proto(self) -> None:
        msg = scaling_pb2.RingObservation(
            ring_id='arm64',
            timestamp_s=100.5,
            state_version=7,
            recent_arrivals=42,
            backlog_count=3,
            backlog_max_age_s=1.25,
            interval_delay_req_s=6.4,
            interval_rejections=1,
            cpu_utilization=0.72,
            memory_utilization=0.58,
            ready_nodes=2,
            provisioning_nodes=1,
            draining_nodes=0,
            est_remaining_boot_s=8.5,
            remaining_quota=2,
            min_nodes=1,
            max_nodes=5,
            boot_time_s=15.0,
            interval_energy_kwh=0.012,
            interval_allocation_cost=0.03,
            can_scale_out=True,
            can_scale_in=True,
            pending_operations=1,
        )
        decoded = scaling_pb2.RingObservation()
        decoded.ParseFromString(msg.SerializeToString())

        expected = RingObservation(
            ring_id='arm64',
            recent_arrivals=42,
            backlog_count=3,
            backlog_max_age_s=1.25,
            cpu_utilization=0.72,
            memory_utilization=0.58,
            ready_nodes=2,
            provisioning_nodes=1,
            draining_nodes=0,
            est_remaining_boot_s=8.5,
            remaining_quota=2,
            min_nodes=1,
            max_nodes=5,
            boot_time_s=15.0,
            interval_energy_kwh=0.012,
            interval_delay_req_s=6.4,
            interval_rejections=1,
            can_scale_out=True,
            can_scale_in=True,
        )
        self.assertEqual(ring_observation_from_proto(decoded), expected)

    def test_command_to_proto_and_result_from_proto(self) -> None:
        cmd = ScalingCommand(
            command_id='ROME-cmd-12',
            decision_id=12,
            ring_id='amd64',
            action=ScalingActionKind.SCALE_IN,
            state_version=9,
            issued_at_s=250.0,
        )
        proto_cmd = command_to_proto(cmd, deadline_s=260.0)
        self.assertEqual(proto_cmd.action, scaling_pb2.SCALING_ACTION_KIND_SCALE_IN)
        self.assertEqual(proto_cmd.deadline_s, 260.0)

        proto_res = scaling_pb2.ScalingResult(
            command=proto_cmd,
            outcome=scaling_pb2.COMMAND_OUTCOME_ACCEPTED,
            node_name='amd64-node-2',
        )
        decoded = scaling_pb2.ScalingResult()
        decoded.ParseFromString(proto_res.SerializeToString())

        expected = ScalingResult(
            command=cmd,
            outcome=CommandOutcome.ACCEPTED,
            reason=None,
            node_name='amd64-node-2',
            completed_at_s=None,
        )
        self.assertEqual(result_from_proto(decoded), expected)


if __name__ == '__main__':
    unittest.main()
