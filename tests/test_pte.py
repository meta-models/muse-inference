# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

import io
import struct

import pytest
from muse_inference import runtime
from muse_inference._pte import has_vision_encoder
from muse_inference.config import load_settings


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


def test_cuda_program_keeps_snapshot_and_sidecars_on_worker_failure(tmp_path, monkeypatch):
    # A tiny stand-in for a pinned export. Two ELF64 PT_GNU_STACK records surround
    # an unrelated payload and a pre-existing non-executable stack descriptor.
    from contextlib import ExitStack
    from hashlib import sha256

    from muse_inference import _pte

    rwe = struct.pack("<II", 0x6474E551, 7)
    rw = struct.pack("<II", 0x6474E551, 6)
    original = rwe + b"data" + rw + rwe
    expected = rw + b"data" + rw + rw
    pins = {len(original): (sha256(original).hexdigest(), sha256(expected).hexdigest())}
    monkeypatch.setattr(_pte, "_CUDA_PROGRAMS", pins)
    blob = tmp_path / "blob"
    blob.write_bytes(original)
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    model = snapshot / "renamed.pte"
    model.symlink_to(blob)
    for name in ("aoti_cuda_blob.ptd", "pos_embed.bin"):
        (snapshot / name).write_bytes(name.encode())

    prepared = model
    with pytest.raises(RuntimeError, match="worker failed"), ExitStack() as stack:
        prepared = _pte.cuda_program(model, stack)
        assert prepared.read_bytes() == expected
        assert blob.read_bytes() == original
        for name in ("aoti_cuda_blob.ptd", "pos_embed.bin"):
            assert prepared.with_name(name).samefile(snapshot / name)
        raise RuntimeError("worker failed")
    assert not prepared.parent.exists()
    assert model.is_symlink() and model.read_bytes() == original


def test_cuda_program_requires_both_digests(tmp_path, monkeypatch):
    from contextlib import ExitStack
    from hashlib import sha256

    from muse_inference import _pte

    model = tmp_path / "model.pte"
    payload = struct.pack("<II", 0x6474E551, 7)
    model.write_bytes(payload)
    pins = {len(payload): (sha256(b"other").hexdigest(), "unused")}
    monkeypatch.setattr(_pte, "_CUDA_PROGRAMS", pins)
    with ExitStack() as stack:
        assert _pte.cuda_program(model, stack) == model
        pins[len(payload)] = (sha256(payload).hexdigest(), "wrong")
        with pytest.raises(ValueError, match="digest"):
            _pte.cuda_program(model, stack)
    assert model.read_bytes() == payload
