# SPDX-FileCopyrightText: General Forecast, Inc.
# SPDX-License-Identifier: MIT

"""`api/openapi.yaml` is gfi's spec at the pinned commit, changed only by `api/sync.py`."""

import hashlib
import re
import tomllib
from pathlib import Path

API = Path(__file__).resolve().parents[1] / "api"


def test_the_spec_is_the_pinned_copy_of_gfis():
    pin = tomllib.loads((API / "pin.toml").read_text())
    assert re.fullmatch(r"[0-9a-f]{40}", pin["commit"])
    found = hashlib.sha256((API / "openapi.yaml").read_bytes()).hexdigest()
    assert found == pin["sha256"], (
        "api/openapi.yaml differs from the gfi commit api/pin.toml names; "
        "copy it with `uv run python api/sync.py <gfi checkout>` instead of editing it"
    )
