# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Run Meta’s Muse models locally."""

import contextlib
from importlib.metadata import PackageNotFoundError, version

from .client import Client

__all__ = ["Client", "__version__"]
__version__ = "0.1.0rc7"
with contextlib.suppress(PackageNotFoundError):
    # A ROCm wheel adds a local version label, for example 0.1.0rc7+rocm10.0.
    _installed = version("muse-inference")
    if _installed.split("+", 1)[0] == __version__:
        __version__ = _installed
