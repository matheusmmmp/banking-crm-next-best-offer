import unittest
import pandas as pd
from nbo.contracts import to_candidates, rank_candidates
from nbo.metrics import apk, mapk

class RankingTests(unittest.TestCase):
    def test_ap(self):
        self.assertAlmostEqual(apk(["A", "C"], ["A", "B", "C"]), (1 + 2/3)/2)
    def test_empty(self):
        self.assertEqual(apk([], ["A"]), 0)
        self.assertEqual(mapk({"a":["P"], "b":[]}, {"a":["P"]}), .5)
    def test_duplicate(self):
        with self.assertRaises(ValueError):
            apk(["A"], ["A", "A"])
    def test_unknown_query(self):
        with self.assertRaises(ValueError):
            mapk({"a":[]}, {"b":["A"]})
    def test_invalid_k(self):
        with self.assertRaises(ValueError):
            apk(["A"], ["A"], 0)
    def test_tie_and_cap(self):
        c = pd.DataFrame({"customer_id":[1]*3,"month":["2015-01"]*3,
                          "product":["C","B","A"],"score":[.5,.7,.5]})
        self.assertEqual(rank_candidates(c, 2)["product"].tolist(), ["B","A"])

class TemporalTests(unittest.TestCase):
    def test_labels(self):
        s = pd.DataFrame([
            [1,"2015-01",1,0,0],
            [1,"2015-02",1,1,0],
            [2,"2015-01",0,0,None],
            [2,"2015-03",1,0,1],
            [3,"2015-01",1,1,1]],
            columns=["customer_id","month","card","insurance","saving"])
        c = to_candidates(s, ["card","insurance","saving"])
        t = c[c.month.eq(pd.Period("2015-01"))]
        self.assertEqual(t[t.customer_id.eq(1)]["product"].tolist(), ["insurance","saving"])
        self.assertEqual(t[t.customer_id.eq(1)].label.tolist(), [1,0])
        self.assertFalse(t[t.customer_id.eq(2)].observed.any())
        self.assertFalse((t.customer_id == 3).any())
        # Future records can change labels but not candidate membership at earlier t.
        later = pd.concat([s, pd.DataFrame([[1,"2015-04",1,1,1]],columns=s.columns)])
        a = to_candidates(later, ["card","insurance","saving"])
        a = a[a.month.eq(pd.Period("2015-01"))]
        self.assertEqual(set(zip(t.customer_id,t["product"])), set(zip(a.customer_id,a["product"])))
    def test_duplicate_snapshot(self):
        s = pd.DataFrame([[1,"2015-01",0],[1,"2015-01",1]], columns=["customer_id","month","p"])
        with self.assertRaises(ValueError):
            to_candidates(s, ["p"])

if __name__ == "__main__":
    unittest.main()
