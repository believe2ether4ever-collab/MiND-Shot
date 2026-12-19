import unittest
from mind_shot_15m import position, exit_on_bar, pnl, derivative_gate, closed, stats

class TestPaper(unittest.TestCase):
    def test_risk(self):
        for d in (1,-1):
            t=position({"side":d,"atr":10},1000,1000,900)
            self.assertLessEqual(t["risk"],10.000001)
            self.assertAlmostEqual(pnl(t,t["sl"]),-t["risk"])
            self.assertGreater(pnl(t,t["tp"]),0)
    def test_ambiguous_bar(self):
        t=position({"side":1,"atr":10},1000,1000,900)
        self.assertEqual(exit_on_bar(t,(900,1000,1040,960,1000,1))[0],"SL")
    def test_crowding(self):
        self.assertFalse(derivative_gate({"side":1},{"fund":.0005,"oi":0,"ratio":1}))
        self.assertFalse(derivative_gate({"side":-1},{"fund":0,"oi":.01,"ratio":.5}))
        self.assertTrue(derivative_gate({"side":1},{"fund":0,"oi":0,"ratio":1}))
    def test_closed(self):
        self.assertEqual(len(closed([(0,),(900,)],900,1000)),1)
        self.assertIn("unavailable",stats([]))
