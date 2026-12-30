# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Read method names and constants, not model weights, from an ExecuTorch ET12 Program."""

from __future__ import annotations

import struct
from collections.abc import Iterator
from typing import BinaryIO

INT = 2  # schema/program.fbs: KernelTypes.Int


class _Program:
    def __init__(self, file: BinaryIO):
        self.file = file
        self.start = 0
        self.end = file.seek(0, 2)

    def check(self, pos: int, size: int) -> None:
        if pos < self.start or pos + size > self.end:
            raise ValueError("PTE offset outside program")

    def read(self, pos: int, size: int) -> bytes:
        self.check(pos, size)
        self.file.seek(pos)
        data = self.file.read(size)
        if len(data) != size:
            raise ValueError("Truncated PTE")
        return data

    def uint32(self, pos: int) -> int:
        return int.from_bytes(self.read(pos, 4), "little")

    def target(self, pos: int) -> int:
        delta = self.uint32(pos)
        if delta < 4 or delta % 4:
            raise ValueError("Invalid FlatBuffer offset")
        return pos + delta

    def field(self, table: int, slot: int, size: int = 4) -> int:
        # FlatBuffers may reuse a vtable *after* its table (signed displacement).
        vtable = table - int.from_bytes(self.read(table, 4), "little", signed=True)
        vsize, object_size = struct.unpack("<HH", self.read(vtable, 4))
        self.check(vtable, vsize)
        self.check(table, object_size)
        if (vtable % 2 or vsize % 2 or vsize < 6 + 2 * slot
                or not (vtable + vsize <= table or table + object_size <= vtable)):
            raise ValueError("Invalid FlatBuffer vtable")
        field = int.from_bytes(self.read(vtable + 4 + 2 * slot, 2), "little")
        if field % min(size, 4) or not 4 <= field <= object_size - size:
            raise ValueError("Missing or invalid PTE field")
        return table + field

    def field_target(self, table: int, slot: int) -> int:
        return self.target(self.field(table, slot))

    def plans(self) -> Iterator[tuple[str, int]]:
        """Each method's name and ExecutionPlan table."""
        if self.read(4, 4) != b"ET12":
            raise ValueError("Not an ET12 program")
        root = self.target(0)
        # schema/extended_header.h: eh00 restricts all FlatBuffer offsets to
        # program_size, excluding the (potentially many GB of) appended segments.
        header = self.read(8, 4)
        self.start = 8
        if header == b"eh00":
            length, program_size, segments = struct.unpack("<IQQ", self.read(12, 20))
            if length < 24 or not 8 + length <= program_size <= self.end:
                raise ValueError("Invalid extended PTE header")
            segment_size = int.from_bytes(self.read(32, 8), "little") if length >= 32 else 0
            if (segments and segments < program_size) or (segment_size and not segments):
                raise ValueError("Invalid PTE segment base")
            if segments + segment_size > self.end:
                raise ValueError("Truncated PTE segments")
            self.start, self.end = 8 + length, program_size
        elif header.startswith(b"eh"):
            raise ValueError("Unknown extended PTE header")

        # schema/program.fbs: Program.execution_plan (slot 1) is a vector of
        # ExecutionPlan tables; ExecutionPlan.name (slot 0) is a UTF-8 string.
        plans = self.field_target(root, 1)
        count = self.uint32(plans)
        if count > 256:  # Capability probing must have bounded work even for bad inputs.
            raise ValueError("Too many PTE methods")
        self.check(plans + 4, 4 * count)
        for index in range(count):
            plan = self.target(plans + 4 + 4 * index)
            name = self.field_target(plan, 0)
            size = self.uint32(name)
            if not 0 < size <= 256:
                raise ValueError("Invalid PTE method name")
            data = self.read(name + 4, size + 1)
            if data[-1] != 0 or b"\0" in data[:-1]:
                raise ValueError("Invalid PTE method name")
            yield data[:-1].decode("utf-8"), plan

    def constant_int(self, plan: int) -> int:
        """The integer a constant method returns: the value (slot 2) its only output (slot 4) names."""
        values, outputs = self.field_target(plan, 2), self.field_target(plan, 4)
        if self.uint32(outputs) != 1:
            raise ValueError("Expected one PTE output")
        index = self.uint32(outputs + 4)
        if index >= self.uint32(values):
            raise ValueError("PTE output outside values")
        value = self.target(values + 4 + 4 * index)
        if self.read(self.field(value, 0, 1), 1)[0] != INT:
            raise ValueError("Expected an integer PTE output")
        return int.from_bytes(self.read(self.field(self.field_target(value, 1), 0, 8), 8), "little", signed=True)


def has_vision_encoder(file: BinaryIO) -> bool:
    """Probe just the plan directory; the worker validates the executable itself."""
    # Read every name, so a directory truncated after the vision method is still an error.
    return "vision_encoder" in [name for name, _ in _Program(file).plans()]


def max_context(file: BinaryIO) -> int | None:
    """The longest context the export declares, or None when it declares none."""
    program = _Program(file)
    for name, plan in program.plans():
        if name == "get_max_context_len":
            return program.constant_int(plan)
    return None
