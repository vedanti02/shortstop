"""tool_ab/run_arm.py with a temporary fix for Modal sandboxes that never start (Dec 4, 2026).

    python predictor/run_arm_pinned.py --arm search --slice 0:100 -w 16 --stop ...   # run_arm.py's arguments

From 2026-12-04 17:20 UTC every task sandbox failed with "Runtime did not start within 600 s". The
swe-rex server that run_arm.py's Modal environment starts inside each sandbox is installed fresh with
`pipx run swe-rex`, so it takes the newest packages. opentelemetry-api 1.46.0, released then, made
get_logger's arguments keyword-only, and fastapi 0.162.5 (the newest fastapi pip installs on the
Python 3.10 task images) calls it positionally, so the server answered every request with HTTP 500.

This wrapper pins opentelemetry-api below 1.46 for that install (PIP_CONSTRAINT in the sandbox's
start-up command) and then runs tool_ab/run_arm.py unchanged. It was used for the live runs of
predictor/results/live_warm_start.md after 12:38 local time. A lasting fix belongs in the harness
(tool_ab), or goes away once fastapi or opentelemetry ship a compatible release.
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

import swerex.deployment.modal as swerex_modal

RUN_ARM = Path(__file__).resolve().parents[1] / "tool_ab" / "run_arm.py"
PIN = "opentelemetry-api<1.46"

_start_command = swerex_modal.ModalDeployment._start_swerex_cmd


def _pinned_start_command(self, token: str) -> str:
    return (f"printf '{PIN}\\n' > /tmp/swerex-constraints.txt && "
            "export PIP_CONSTRAINT=/tmp/swerex-constraints.txt && " + _start_command(self, token))


if __name__ == "__main__":
    swerex_modal.ModalDeployment._start_swerex_cmd = _pinned_start_command
    sys.argv = [str(RUN_ARM), *sys.argv[1:]]
    runpy.run_path(str(RUN_ARM), run_name="__main__")
