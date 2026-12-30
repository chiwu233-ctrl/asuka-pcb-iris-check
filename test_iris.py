import unittest
from check_iris import paths

HEADER = "%FSLAX45Y45*%\n%MOMM*%\n"
BOX = "G36*\nX0Y0D02*\nX200000Y0D01*\nX200000Y-100000D01*\nX0Y-100000D01*\nX0Y0D01*\nG37*\n"

class RegionTests(unittest.TestCase):
    def test_units_and_y_direction(self):
        (dark, shape), = paths(HEADER + BOX)
        self.assertTrue(dark)
        self.assertEqual(shape.bounds, (0, 0, 2, 1))
        self.assertAlmostEqual(shape.area, 2)

    def test_clear_polarity(self):
        (dark, _), = paths(HEADER + "%LPC*%\n" + BOX)
        self.assertFalse(dark)

    def test_reject_open_contour(self):
        with self.assertRaises(ValueError):
            list(paths(HEADER + BOX.replace("X0Y0D01*", "")))

    def test_reject_inches(self):
        with self.assertRaises(ValueError):
            list(paths(HEADER.replace("MOMM", "MOIN") + BOX))
