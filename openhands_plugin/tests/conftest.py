import os
import socket
import sys
from pathlib import Path

import pytest

# The plug-in lives in openhands_plugin/, which need not be installed to run the tests.
PLUGIN = Path(__file__).resolve().parents[1]
if str(PLUGIN) not in sys.path:
    sys.path.insert(0, str(PLUGIN))

# litellm, which the OpenHands SDK imports, otherwise downloads its price list on import.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
os.environ.setdefault("OPENHANDS_SUPPRESS_BANNER", "1")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """The tests are offline: any attempt to open a connection fails the test."""

    def refuse(self, address, *args, **kwargs):
        raise RuntimeError(f"a test tried to connect to {address!r}")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
