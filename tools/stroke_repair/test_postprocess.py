"""Causal checks for mask polarity and attached-spur-only CPU repair."""
import unittest
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import label

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.stroke_repair.postprocess import defect_regions, repair_mask


class PostprocessTests(unittest.TestCase):
    def test_defect_region_mask_encodings_agree(self):
        mask = np.zeros((64, 64), dtype=bool)
        mask[31, 10:30] = True
        mask[31, 33:53] = True
        expected = defect_regions(mask)
        self.assertTrue(expected.any())
        np.testing.assert_array_equal(defect_regions(mask.astype(np.uint8)), expected)
        np.testing.assert_array_equal(defect_regions(mask.astype(np.uint8) * 255), expected)

    def test_only_weak_attached_spur_is_removed(self):
        mask = np.zeros((96, 96), dtype=bool)
        mask[46:51, 12:82] = True
        mask[42:48, 45:46] = True
        mask[18, 18:24] = True
        evidence = mask.astype(np.float32)
        evidence[42:47, 45] = 0.1
        repaired, audit = repair_mask(mask, evidence=evidence)
        self.assertGreater(audit["removed_pixels"], 0)
        self.assertTrue(repaired[18, 18:24].all())
        self.assertEqual(label(repaired)[1], 2)


if __name__ == "__main__":
    unittest.main()
