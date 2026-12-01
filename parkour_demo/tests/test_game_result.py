import unittest
from parkour_demo.backend.game_result import game_result


class GameResultTests(unittest.TestCase):
    def setUp(self):
        self.result = dict(outcome='won', coins=50, coin_goal=50, score=7000,
                           distance=200.5, elapsed_seconds=30.25)

    def test_winning_and_manual_stop_statistics(self):
        self.assertEqual(game_result(self.result), self.result)
        self.result.update(outcome='stopped', coins=2)
        self.assertEqual(game_result(self.result)['outcome'], 'stopped')
        self.assertIsNone(game_result(None))

    def test_inconsistent_or_invalid_results_are_rejected(self):
        for change in [dict(coins=49), dict(coin_goal=0), dict(coin_goal=1.5),
                       dict(coins=True), dict(score=-1), dict(distance=float('nan')),
                       dict(elapsed_seconds=float('inf')), dict(outcome='unexpected')]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                game_result({**self.result, **change})
        for value in ([], 'won', {}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                game_result(value)
