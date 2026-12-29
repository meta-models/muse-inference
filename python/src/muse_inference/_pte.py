# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Inspect ExecuTorch programs and prepare pinned Glimmer CUDA exports."""

from __future__ import annotations

import hashlib
import mmap
import struct
import tempfile
from contextlib import ExitStack
from pathlib import Path
from typing import BinaryIO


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

    def field_target(self, table: int, slot: int) -> int:
        # FlatBuffers may reuse a vtable *after* its table (signed displacement).
        vtable = table - int.from_bytes(self.read(table, 4), "little", signed=True)
        vsize, object_size = struct.unpack("<HH", self.read(vtable, 4))
        self.check(vtable, vsize)
        self.check(table, object_size)
        if (vtable % 2 or vsize % 2 or vsize < 6 + 2 * slot
                or not (vtable + vsize <= table or table + object_size <= vtable)):
            raise ValueError("Invalid FlatBuffer vtable")
        field = int.from_bytes(self.read(vtable + 4 + 2 * slot, 2), "little")
        if field % 4 or not 4 <= field <= object_size - 4:
            raise ValueError("Missing or invalid PTE field")
        return self.target(table + field)

    def has_vision_encoder(self) -> bool:
        if self.read(4, 4) != b"ET12":
            return False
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
            return False  # Unknown extended-header format.

        # schema/program.fbs: Program.execution_plan (slot 1) is a vector of
        # ExecutionPlan tables; ExecutionPlan.name (slot 0) is a UTF-8 string.
        plans = self.field_target(root, 1)
        count = self.uint32(plans)
        if count > 256:  # Capability probing must have bounded work even for bad inputs.
            return False
        self.check(plans + 4, 4 * count)
        found = False
        for index in range(count):
            plan = self.target(plans + 4 + 4 * index)
            name = self.field_target(plan, 0)
            size = self.uint32(name)
            if not 0 < size <= 256:
                return False
            data = self.read(name + 4, size + 1)
            if data[-1] != 0 or b"\0" in data[:-1]:
                return False
            found |= data[:-1].decode("utf-8") == "vision_encoder"
        return found


def has_vision_encoder(file: BinaryIO) -> bool:
    """Probe just the plan directory; the worker validates the executable itself."""
    return _Program(file).has_vision_encoder()


# Published Glimmer 1.5 CUDA programs only. Size is a cheap filter before
# hashing; each pair pins both the original and the non-exec-stack copy.
# meta-models/Muse-Glimmer-1.5-30B-ExecuTorch @ 07516b672ef4b9a08400ced2d10454b0a2e1e584
_CUDA_PROGRAMS = {
    419_317_792: (  # cuda-int4-text-vision
        "63f67d331fdcf2392f6c0bea2bc3e5112eedaae4ac8497f07d68a281d2593af9",
        "da2155260ecdc829e8be1e80f110c09e3decdf17c061cfeecc4cda4501a9b83b",
    ),
    341_855_424: (  # cuda-int4-text
        "ed08db4ac7ee460aaee8f187d73c0cf0b214ba35ae7f7a36b3bfb120bbd5f4c0",
        "89097fd6637d480687dce243f55eac699c4ca4d7f1927427e8385a8ca8d71e9a",
    ),
    122_523_120: (  # cuda-nvfp4-text-vision
        "a93620c0e2c5338f43aa1c324ea9ca3bca429ec12c2ff17b68636b9e2dde1592",
        "10a4077cad717032af3755e52231f865b777edbb6f429e32fb9276eb1fa8c82a",
    ),
    101_060_720: (  # cuda-nvfp4-text
        "d4f4e28bd6d9fb2af4f9833a98489d20d4de9793b65d9cae4bbc7e44b1866c03",
        "e1a664676c296bbbc3cd6c3ea351874010d369109a1d249555c759ad3965d305",
    ),
}


def cuda_program(model: Path, stack: ExitStack) -> Path:
    """Keep the snapshot intact when loading the CUDA exports affected by #82."""
    digests = _CUDA_PROGRAMS.get(model.stat().st_size)
    if digests is None:
        return model
    original, expected = digests
    with model.open("rb") as source, mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_COPY) as data:
        if hashlib.sha256(data).hexdigest() != original:
            return model

        # glibc 2.41+ rejects dlopen of the embedded AOTI libraries on a
        # non-executable stack. In these exact exports every match is an
        # ELF64 PT_GNU_STACK header. Drop PF_X without changing any offsets.
        header = struct.pack("<II", 0x6474E551, 7)
        pos = data.find(header)
        while pos != -1:
            data[pos + 4] = 6  # PF_R | PF_W
            pos = data.find(header, pos + len(header))
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("Unexpected CUDA program digest after clearing executable stack flags")

        directory = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="muse-cuda-")))
        prepared = directory / "model.pte"
        prepared.write_bytes(data)
    # Look up companions beside the snapshot link, not its resolved blob.
    for name in ("aoti_cuda_blob.ptd", "pos_embed.bin"):
        companion = model.with_name(name)
        if companion.is_file():
            (directory / name).symlink_to(companion.absolute())
    return prepared
