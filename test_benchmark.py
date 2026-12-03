import unittest
import pandas as pd
import numpy as np
from benchmark import prepare, ordered_splits, cutoff, assess


class Tests(unittest.TestCase):
    def test_duration_excluded(self):
        features, y = prepare(pd.DataFrame({"duration":[1,2], "job":["unknown","admin"], "y":["yes","no"]}))
        self.assertNotIn("duration", features)
        self.assertTrue(pd.isna(features.iloc[0]["job"]))
        self.assertEqual(y.tolist(), [1,0])

    def test_duplicate_profiles_do_not_cross_splits(self):
        x = pd.DataFrame({"feature":[1,2,3,4,5,6,1,7,2,8]})
        parts = ordered_splits(x, pd.Series(range(10)))
        values = [set(a.feature) for a,_ in parts]
        self.assertEqual(sum(map(len,values)), len(set.union(*values)))

    def test_threshold_and_metrics(self):
        y = np.array([0,1,0,1])
        scores = np.array([.1,.9,.2,.8])
        self.assertEqual(cutoff(y,scores),.8)
        self.assertEqual(assess(y,scores,.8)["f1"],1)
