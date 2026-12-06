"""Legacy API unit tests run in explicit local no-auth mode.

Security regressions override this per test and exercise fail-closed behavior.
"""

import pytest


@pytest.fixture(autouse=True)
def local_unit_test_mode(monkeypatch):
    monkeypatch.setenv("TARS_REQUIRE_AUTH", "false")
