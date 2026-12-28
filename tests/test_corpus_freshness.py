"""Capability sub-suites must participate in the corpus drift check."""

import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest


diff_corpora = runpy.run_path(
    str(Path(__file__).parent / "scripts" / "check_corpus_freshness.py")
)["_diff"]


@pytest.mark.parametrize("suite", ["evalCondition", "feature", "run"])
def test_nested_suites_report_missing_drift_and_local_cases(suite):
    upstream = {"savedGroupReferencesV2": {suite: [["missing", True], ["changed", True]]}}
    local = {"savedGroupReferencesV2": {suite: [["changed", False], ["local", True]]}}
    key = "savedGroupReferencesV2." + suite
    missing, _, extras, drift, _ = diff_corpora(upstream, local, {})
    assert missing[key] == ["missing"]
    assert drift[key] == ["changed"]
    assert extras[key] == ["local"]

    missing, skipped, _, drift, skipped_drift = diff_corpora(upstream, local, {
        "missing": {key: {"missing"}}, "drift": {key: {"changed"}},
    })
    assert missing[key] == drift[key] == []
    assert skipped[key] == ["missing"]
    assert skipped_drift[key] == ["changed"]


@pytest.mark.parametrize("capability", [None, {}, [], {"evalCondition": {}}])
def test_missing_or_malformed_capability_suite_cannot_hide_missing_cases(capability):
    upstream = {"savedGroupReferencesV2": {"evalCondition": [["new", True]]}}
    local = {"savedGroupReferencesV2": capability}
    missing, _, _, _, _ = diff_corpora(upstream, local, {})
    assert missing["savedGroupReferencesV2.evalCondition"] == ["new"]


@pytest.mark.parametrize("encoding", ["ascii", "cp1252", "utf-8"])
@pytest.mark.parametrize("actionable", [False, True])
@pytest.mark.parametrize("json_output", [False, True])
def test_cli_reports_unicode_cases_with_limited_output_encoding(tmp_path, encoding, actionable, json_output):
    tests_dir = Path(__file__).parent
    upstream = json.loads((tests_dir / "cases.json").read_text(encoding="utf-8"))
    if actionable:
        name = "missing case \u0307"
        upstream["evalCondition"].append([name, {}, {}, True])
    else:
        extra = next(case for case in upstream["evalCondition"] if "\u0307" in case[0])
        name = extra[0]
        upstream["evalCondition"].remove(extra)
    source = tmp_path / "cases.json"
    source.write_text(json.dumps(upstream), encoding="utf-8")
    command = [sys.executable, str(tests_dir / "scripts" / "check_corpus_freshness.py"), "--js-source", str(source)]
    if json_output:
        command.append("--json")
    result = subprocess.run(
        command,
        env={**os.environ, "PYTHONIOENCODING": encoding + ":strict"},
        capture_output=True,
        timeout=10,
    )
    assert result.returncode == int(actionable), result.stderr.decode(encoding)
    assert result.stderr == b""
    output = result.stdout.decode(encoding)
    if json_output:
        report = json.loads(output)
        category = "missing_actionable" if actionable else "extras"
        assert name in report[category]["evalCondition"]
    else:
        displayed_name = name.encode(encoding, errors="backslashreplace").decode(encoding)
        assert displayed_name in output
