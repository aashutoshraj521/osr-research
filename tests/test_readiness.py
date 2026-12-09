import unittest
from unittest.mock import patch, Mock
from readiness import preflight


class Gates(unittest.TestCase):
    def test_inventory(self):
        with self.assertRaises(ValueError):
            preflight({})
        with self.assertRaises(FileNotFoundError):
            preflight({"verified_inventory": "absent-fixture/no-inventory"})

    def test_archives(self):
        cfg = dict(verified_inventory="fixture", train_expected_xml=544546,
                   validation_expected_xml=50000, train_archive="train",
                   validation_archive="val", train_xml="tx", validation_xml="vx")
        record = dict(train_xml_count=544546, validation_xml_count=50000,
                      sha256={"validation_archive": "damaged"})
        with patch("readiness.json.loads", return_value=record), patch("readiness.Path") as path:
            file = path.return_value
            file.is_file.return_value = False
            with self.assertRaisesRegex(ValueError, "train_archive"):
                preflight(cfg)
            file.is_file.return_value = True
            file.stat.side_effect = [Mock(st_size=n) for n in (1,147897477120,6744924160,20861852,2221290)]
            with self.assertRaisesRegex(ValueError, "incomplete"):
                preflight(cfg)
            with self.assertRaisesRegex(ValueError, "Noncanonical"):
                preflight(cfg)
