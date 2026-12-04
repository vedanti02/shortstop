"""SWE-rebench tasks in the SWE-bench harness: their images and grading specs.

SWE-rebench (nebius/SWE-rebench on Hugging Face) ships a prebuilt image per task (docker_image)
and the task's install and test settings (install_config) in swebench's spec format, including
test_cmd and the name of the log parser. swebench itself only knows the repositories of its own
datasets, so register() adds each task's settings to swebench's lookup tables before
make_test_spec and get_eval_report read them.
"""

from __future__ import annotations

import json

DATASET = "nebius/SWE-rebench"
ENV_ONLY = {"packages", "reqs_path", "env_yml_path", "pip_packages"}


def is_rebench(dataset: str) -> bool:
    return "rebench" in dataset.lower()


def image_for(instance: dict) -> str:
    """The task's prebuilt image on Docker Hub."""
    return f"docker.io/{instance['docker_image']}:latest"


def register(instances: list[dict]) -> int:
    """Add each instance's install_config to swebench's tables, keyed by (repo, version) as
    swebench keys them. Returns how many (repo, version) pairs already held a different config
    (the first one is kept; their tests then run with that config)."""
    from swebench.harness import log_parsers
    from swebench.harness.constants import MAP_REPO_TO_EXT, MAP_REPO_VERSION_TO_SPECS

    conflicts = 0
    for inst in instances:
        config = inst["install_config"]
        config = json.loads(config) if isinstance(config, str) else dict(config)
        # unused settings are None in the dataset; swebench expects them absent. The settings that
        # only build the environment go too: the image is prebuilt, only the eval script runs here,
        # and swebench would fetch them from GitHub for repositories it does not know.
        config = {k: v for k, v in config.items() if v is not None and k not in ENV_ONLY}
        repo, version = inst["repo"], inst["version"]
        known = MAP_REPO_VERSION_TO_SPECS.setdefault(repo, {})
        if version in known and known[version].get("test_cmd") != config.get("test_cmd"):
            conflicts += 1
            continue
        known.setdefault(version, config)
        MAP_REPO_TO_EXT.setdefault(repo, "py")
        parser = getattr(log_parsers.python, config.get("log_parser") or "parse_log_pytest",
                         log_parsers.python.parse_log_pytest)
        log_parsers.MAP_REPO_TO_PARSER.setdefault(repo, parser)
    return conflicts
