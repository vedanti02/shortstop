# Live early-stopped tool A/B run (stop-100, 2026-11-29)

Written by:

```bash
python -I predictor/live_monitor.py report --data data/tool_ab/remote/stop-100 \
    --arms baseline descriptions search compressed --baseline baseline \
    --logs data/tool_ab/remote/stop-100/live --truth data/tool_ab/remote/rerun-2026-11-23/full-100-v2
```

| Arm | Tasks | Score (95% interval) | Started | Stopped early | Tokens | True rate | Share of full-run tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 100 | 0.347 (0.194 to 0.500) | 16 | 89 | 6.59M | 0.390 (covered) | 9.4% |
| descriptions | 100 | 0.218 (0.038 to 0.397) | 16 | 88 | 6.26M | 0.260 (covered) | 7.1% |
| search | 100 | 0.404 (0.221 to 0.586) | 16 | 89 | 5.13M | 0.343 (covered) | 6.8% |
| compressed | 100 | 0.327 (0.170 to 0.483) | 16 | 88 | 6.28M | 0.320 (covered) | 9.6% |

| Change | Tasks | Difference (95% interval) | Verdict | True difference |
| --- | --- | --- | --- | --- |
| descriptions | 100 | -0.130 (-0.297 to +0.038) | no detectable difference | -0.130 |
| search | 100 | +0.056 (-0.091 to +0.203) | no detectable difference | -0.051 |
| compressed | 100 | -0.020 (-0.050 to +0.009) | no detectable difference | -0.070 |

Every stop record passes the monitor's checks.
