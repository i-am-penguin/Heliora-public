from tools.heliora_sim.ci_gate import KNOWN_FAILURES_PATH, compare, read_known


def _result(name, status):
  return {"scenario": name, "status": status}


def test_new_failure_is_reported():
  results = [_result("a", "PASS"), _result("b", "FAIL"), _result("c", "FAIL")]
  assert compare(results, {"b"}) == (["c"], [])


def test_unknown_status_counts_as_failure():
  assert compare([_result("a", "ERROR")], set()) == (["a"], [])


def test_fixed_scenario_is_reported_and_warning_is_not_a_failure():
  results = [_result("a", "WARN"), _result("b", "PASS")]
  assert compare(results, {"b", "not_run"}) == ([], ["b"])


def test_known_failures_file_has_only_scenario_names():
  known = read_known(KNOWN_FAILURES_PATH)
  assert known
  assert all(" " not in name for name in known)
