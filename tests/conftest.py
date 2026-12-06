"""Shared test set-up."""

import pytest


@pytest.fixture(autouse=True)
def _own_trust_file(tmp_path_factory, monkeypatch):
    """The allowed controllers go to a file of the test's own, never the user's ~/.config/robot_studio one."""
    from studio import external

    path = tmp_path_factory.mktemp("trust") / "trusted_controllers.json"
    monkeypatch.setattr(external, "_trust_file", lambda: path)
