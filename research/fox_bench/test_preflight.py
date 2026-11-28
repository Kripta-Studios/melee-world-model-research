import unittest

from research.fox_bench.preflight import EXPECTED, validate_command


def command():
    return [
        "python", "run_faynt_tactical.py", EXPECTED["candidate"], EXPECTED["opponent"],
        "--games", "48", "--lanes", "48", "--workers", "1", "--seed", "12000",
        "--stages", "BATTLEFIELD,FINAL_DESTINATION", "--out", "/tmp/output",
    ]


class CommandValidationTest(unittest.TestCase):
    def test_frozen_campaign_is_accepted(self):
        validate_command(command())

    def test_disabling_ucf_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "no_ucf"):
            validate_command(command() + ["--no-ucf"])

    def test_nondefault_temperature_is_rejected(self):
        changed = command()
        changed[2] = "faynt:10M-Arena,tactical=risk1,temperature=0.5/FOX"
        with self.assertRaisesRegex(ValueError, "temperature"):
            validate_command(changed)

    def test_changed_game_count_is_rejected(self):
        changed = command()
        changed[changed.index("48")] = "4"
        with self.assertRaisesRegex(ValueError, "differs"):
            validate_command(changed)

    def test_swapping_candidate_and_opponent_is_rejected(self):
        changed = command()
        changed[2], changed[3] = changed[3], changed[2]
        with self.assertRaisesRegex(ValueError, "candidate"):
            validate_command(changed)


if __name__ == "__main__":
    unittest.main()
