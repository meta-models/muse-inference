# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

import io
import struct

import pytest
from muse_inference import runtime
from muse_inference._pte import has_vision_encoder, max_context
from muse_inference.config import load_settings
from muse_inference.glimmer import context_limit


def test_explicit_pte_and_snapshot_sibling_determine_vision(tmp_path, monkeypatch, text_pte, vision_pte):
    monkeypatch.setattr(runtime.platform, "system", lambda: "Darwin")
    snapshot = tmp_path / "snapshot"
    blobs = tmp_path / "blobs"
    snapshot.mkdir()
    blobs.mkdir()
    text, vision = snapshot / "one.pte", snapshot / "two.pte"
    for link, blob, data in [(text, "a", text_pte), (vision, "b", vision_pte)]:
        (blobs / blob).write_bytes(data)
        link.symlink_to(blobs / blob)
    sidecar = snapshot / "pos_embed.bin"
    (blobs / "pos_embed.bin").touch()  # Only the snapshot sibling counts.
    sidecar.symlink_to(blobs / "c")
    settings = load_settings({})

    def check(model, expected):
        selected = runtime.resolve_model(model)
        assert runtime.supports_images(selected) is expected
        options = runtime.server_options(selected, settings)
        if expected:
            assert options[options.index("--pos-embed-path") + 1] == str(sidecar)
        else:
            assert "--pos-embed-path" not in options

    check(vision, False)  # Broken sidecar link.
    (blobs / "c").touch()
    check(vision, True)
    check(text, False)  # Contains the exact string in metadata, but not as a plan name.
    sidecar.unlink()
    check(vision, False)


@pytest.mark.parametrize("pos,replacement", [
    (0, b"\xff" * 4),       # Root beyond EOF.
    (4, b"ET11"),           # Different schema.
    (8, b"\x07\x00"),      # Odd vtable size.
    (14, b"\x00\x00"),     # Absent execution_plan field.
    (24, b"\xff" * 4),      # Unbounded vector length.
    (28, b"\x00" * 4),      # Null plan offset.
    (32, b"\x01\x00\x00\x00"),  # Unaligned table offset.
    (36, b"\xff\xff\xff\x80"),  # Signed vtable displacement out of bounds.
    (44, b"\xff" * 4),      # Unbounded string length.
    (62, b"!"),             # Missing string terminator.
    (84, b"\xff"),          # Invalid UTF-8 in the other method name.
])
def test_malformed_plan_directory_is_text_only(tmp_path, vision_pte, pos, replacement):
    data = bytearray(vision_pte)
    data[pos:pos + len(replacement)] = replacement
    model = tmp_path / "selected.pte"
    model.write_bytes(data)
    model.with_name("pos_embed.bin").touch()
    assert not runtime.supports_images(model)


def extended_program(pte, segment_size):
    # Insert the optional eh00 header as ExecuTorch does: only the root uoffset
    # changes; all other FlatBuffer offsets are relative to the referenced table/field.
    root, = struct.unpack_from("<I", pte)
    size = len(pte) + 32
    return struct.pack("<I4s4sIQQQ", root + 32, b"ET12", b"eh00", 32, size, size, segment_size) + pte[8:]


def test_extended_pte_never_reads_weights(vision_pte):
    program = extended_program(vision_pte, 65536)

    class MetadataOnly(io.BytesIO):
        def read(self, size=-1):
            assert 0 <= size <= 257 and self.tell() + size <= len(program)
            return super().read(size)

    assert has_vision_encoder(MetadataOnly(program + bytes(65536)))


def test_invalid_extended_pte_is_text_only(tmp_path, vision_pte):
    model = tmp_path / "bad.pte"
    model.with_name("pos_embed.bin").touch()
    data = extended_program(vision_pte, 32)
    model.write_bytes(data)  # File ends before declared segments.
    assert not runtime.supports_images(model)
    # The bytes containing valid method names now lie in segment data, not the Program.
    model.write_bytes(data[:16] + struct.pack("<QQQ", 64, 64, len(data) - 64) + data[40:])
    assert not runtime.supports_images(model)


def test_truncated_directory_after_vision_method_is_text_only(tmp_path, vision_pte):
    # Swap the two vector entries (relative offsets) so the valid vision method is first.
    data = vision_pte[:28] + struct.pack("<II", 8, 40) + vision_pte[36:-1]
    model = tmp_path / "truncated.pte"
    model.with_name("pos_embed.bin").touch()
    model.write_bytes(data)
    assert not runtime.supports_images(model)


def test_context_limit_reads_the_declared_constant(tmp_path, context_pte, text_pte):
    model = tmp_path / "model.pte"
    for data, expected in [
        (context_pte(876544), 876544),
        (context_pte(2**33), 2**33),
        (extended_program(context_pte(1048576), 0), 1048576),
        (text_pte, None),  # Declares no limit.
        (context_pte(0), None), (context_pte(-1), None),
        (b"downloaded", None), (b"", None),
    ]:
        model.write_bytes(data)
        assert context_limit(model) == expected
    model.unlink()
    assert context_limit(model) is None


@pytest.mark.parametrize("pos,replacement", [
    (87, b"\x03"),              # The value is a Bool, not an Int.
    (52, b"\x02\x00\x00\x00"),  # Two outputs.
    (56, b"\x02\x00\x00\x00"),  # Output index past the values.
    (68, b"\xff" * 4),          # Value offset outside the program.
])
def test_malformed_context_constant_is_no_limit(tmp_path, context_pte, pos, replacement):
    data = bytearray(context_pte(876544))
    data[pos:pos + len(replacement)] = replacement
    with pytest.raises(ValueError):
        max_context(io.BytesIO(data))
    model = tmp_path / "model.pte"
    model.write_bytes(data)
    assert context_limit(model) is None
