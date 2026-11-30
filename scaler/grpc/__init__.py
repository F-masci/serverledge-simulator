"""Stub Protobuf/gRPC generati, mapper e backend client per il contratto infrascaler.v1."""

from .backend import GrpcScalingBackend
from .mappers import (
    command_to_proto,
    result_from_proto,
    ring_observation_from_proto,
)

__all__ = [
    'GrpcScalingBackend',
    'command_to_proto',
    'result_from_proto',
    'ring_observation_from_proto',
]
