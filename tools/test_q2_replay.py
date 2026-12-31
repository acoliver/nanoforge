import unittest
import numpy as np
from q2_replay_validation import check_ids, error, require_limit


class Gates(unittest.TestCase):
    def test_order_and_leakage(self):
        c, e = list(range(1024)), list(range(1024, 1536))
        check_ids(c, e, c, e)
        for rows in (e[::-1], e[:-1], c[:512], [1024]*512):
            with self.assertRaises(ValueError):
                check_ids(c, rows, c, e)
        with self.assertRaises(ValueError):
            check_ids(c, c[:512], c, c[:512])

    def test_error(self):
        a = np.zeros(2)
        require_limit({'a': error(a, a)}, 0)
        for b in (np.zeros(1), np.ones(2), np.full(2, np.nan)):
            with self.assertRaises(ValueError):
                require_limit({'a': error(a, b)}, 2e-6)


if __name__ == '__main__':
    unittest.main()
