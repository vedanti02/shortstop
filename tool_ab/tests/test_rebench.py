"""rebench.py: SWE-rebench tasks get their own image and grading spec in swebench's harness."""

import pytest

pytest.importorskip("swebench")

import rebench

TEST_CMD = "pytest --no-header -rA --tb=line --color=no -p no:cacheprovider -W ignore::DeprecationWarning"
INSTANCE = {
    "instance_id": "someone__tinylib-7",
    "repo": "someone/tinylib",
    "version": "0.1",
    "base_commit": "abc123",
    "test_patch": "diff --git a/tests/test_core.py b/tests/test_core.py\n--- a/tests/test_core.py\n"
                  "+++ b/tests/test_core.py\n@@ -1 +1 @@\n-x\n+y\n",
    "FAIL_TO_PASS": '["tests/test_core.py::test_new"]',
    "PASS_TO_PASS": '["tests/test_core.py::test_old"]',
    "install_config": {"install": "pip install -e .", "log_parser": "parse_log_pytest", "python": "3.9",
                       "test_cmd": TEST_CMD, "pre_install": None, "env_vars": None,  # None: unused
                       "packages": "requirements.txt", "reqs_path": ["requirements.txt"]},  # environment only
    "docker_image": "swerebench/sweb.eval.x86_64.someone_1776_tinylib-7",
}


def test_image_comes_from_the_dataset():
    assert rebench.image_for(INSTANCE) == "docker.io/swerebench/sweb.eval.x86_64.someone_1776_tinylib-7:latest"
    assert rebench.is_rebench("nebius/SWE-rebench") and not rebench.is_rebench("princeton-nlp/SWE-bench_Verified")


def test_registered_task_builds_a_spec_and_is_graded_with_its_parser():
    from swebench.harness.log_parsers import MAP_REPO_TO_PARSER
    from swebench.harness.test_spec.test_spec import make_test_spec

    assert rebench.register([INSTANCE]) == 0
    spec = make_test_spec(INSTANCE)
    assert TEST_CMD in spec.eval_script and "tests/test_core.py" in spec.eval_script
    log = "PASSED tests/test_core.py::test_new\nFAILED tests/test_core.py::test_old - boom\n"
    status = MAP_REPO_TO_PARSER[INSTANCE["repo"]](log, spec)
    assert status == {"tests/test_core.py::test_new": "PASSED", "tests/test_core.py::test_old": "FAILED"}


def test_a_second_config_for_the_same_repo_and_version_is_counted_not_used():
    other = {**INSTANCE, "instance_id": "someone__tinylib-8",
             "install_config": {**INSTANCE["install_config"], "test_cmd": "pytest -x"}}
    rebench.register([INSTANCE])
    assert rebench.register([other]) == 1
