import re
import unittest
from pathlib import Path


class TestPrivateParams(unittest.TestCase):
  def test_heliora_keys_and_destinations_stay_out_of_the_logs(self):
    text = (Path(__file__).parents[1] / "params_keys.h").read_text()
    params = dict(re.findall(r'^ *\{"(Heliora\w+)", \{([^,]+),', text, re.M))
    private = {k for k in params if re.search(r"(Key|Token|Refresh|Secret|Vin|ClientId|DestLat|DestLon|DestName|FeedUrl|RelayUrl)$", k)}
    assert len(private) >= 13
    assert {k for k in private if "DONT_LOG" not in params[k]} == set()


if __name__ == "__main__":
  unittest.main()
