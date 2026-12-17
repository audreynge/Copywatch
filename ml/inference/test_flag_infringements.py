import unittest
import numpy as np
import pandas as pd
from ml.inference.flag_infringements import flag_infringements


class FlagInfringementsTest(unittest.TestCase):
  def test_flags_only_each_crops_best_reference_and_keeps_best_crop_per_pair(self):
    references = np.eye(3)
    crop_embeddings = np.array([
      [0.95, 0.9, 0.0],  # close to both r0 and r1: only r0, its best, may be flagged
      [1.0, 0.0, 0.0],   # same candidate and reference, higher score: replaces the crop above
      [0.0, 0.2, 1.0],   # clear match for r2
      [1.0, 1.0, 1.0],   # equally like everything, below threshold
    ])
    crops = pd.DataFrame({
      'candidate_id': ['A', 'A', 'B', 'B'],
      'crop': ['whole', '2x2 r0c0', 'whole', '3x3 r1c1'],
    })

    flagged = flag_infringements(crop_embeddings, references, crops, ['r0', 'r1', 'r2'], threshold=0.6)

    self.assertEqual([(m['candidate_id'], m['reference_id'], m['crop']) for m in flagged], [
      ('A', 'r0', '2x2 r0c0'),
      ('B', 'r2', 'whole'),
    ])
    self.assertAlmostEqual(flagged[0]['similarity'], 1.0)


if __name__ == '__main__':
  unittest.main()
