import math

import numpy as np
import pytest

from openpilot.selfdrive.heliora.stop_evidence import COAST_S, FROZEN_M, PROOF_M, StopLine

DT, V = 0.05, 14.0


def drive(line, messages, v=V):
  return [line.update(DT, v, m) for m in messages]


def approaching(start, seconds, noise=0.0, seed=0):
  """The line as Tesla reports it: ten times a second, rounded, with its noise."""
  rng, out = np.random.default_rng(seed), []
  for i in range(int(seconds / DT)):
    if i % 2 == 0:
      seen = round(start - V * DT * i + noise * rng.normal(), 1)
    out.append(seen)
  return out


@pytest.mark.parametrize("noise", [0.0, 1.0])
def test_a_line_that_comes_closer_is_trusted_after_a_few_meters(noise):
  for seed in range(20):
    out = drive(StopLine(), approaching(80.0, 4.0, noise, seed))
    first = next(i for i, m in enumerate(out) if math.isfinite(m))
    assert PROOF_M <= (first + 1) * V * DT <= 2 * PROOF_M
    assert abs(out[-1] - (80.0 - V * 3.95)) < 3.0


def test_a_line_that_stays_or_jumps_is_not():
  assert not any(map(math.isfinite, drive(StopLine(), np.random.default_rng(0).uniform(10, 120, 200).round(1))[20:]))
  line = StopLine()
  out = drive(line, [40.0] * 60)
  assert line.frozen and math.isinf(out[-1])
  assert sum(map(math.isfinite, out)) * V * DT <= FROZEN_M


def test_a_short_gap_or_one_wrong_message_changes_nothing():
  line, seen = StopLine(), approaching(80.0, 4.0)
  seen[40:50] = [math.inf] * 10
  seen[60] = 12.0
  out = drive(line, seen)
  assert all(abs(m - (80.0 - V * DT * i)) < 1.5 for i, m in enumerate(out) if i > 12)
  gone = drive(line, [math.inf] * int(2 * COAST_S / DT))
  assert math.isfinite(gone[10]) and math.isinf(gone[-1])


def test_a_new_line_has_to_prove_itself():
  line = StopLine()
  drive(line, approaching(40.0, 2.0))
  out = drive(line, approaching(90.0, 4.0))
  assert abs(out[-1] - (90.0 - V * 3.95)) < 3.0


def test_standing_at_the_line():
  line = StopLine()
  assert drive(line, [4.0] * 100, v=0.0) == [4.0] * 100
  assert math.isinf(drive(StopLine(), [60.0], v=0.0)[0])
