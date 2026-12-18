import contextlib
import io
import unittest

import demo


class TestDemo(unittest.TestCase):
    def test_formula(self):
        self.assertEqual(demo.kv_cache_bytes(32, 32, 128, 4096, 2), 2 * 2**30)

    def test_output(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            demo.main()
        self.assertIn("2,147,483,648    2.000", out.getvalue())


if __name__ == "__main__":
    unittest.main()
