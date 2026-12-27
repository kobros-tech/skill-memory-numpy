# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""Exceptions raised by the package."""


class CapacityError(RuntimeError):
    """A configured memory limit cannot hold what was asked of it."""
