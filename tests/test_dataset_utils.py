import tempfile
import unittest
from pathlib import Path

from dataset_utils import load_user_sequences


class MovieLensSequenceTests(unittest.TestCase):
    def test_low_ratings_do_not_become_positive_interactions(self):
        with tempfile.TemporaryDirectory() as directory:
            ratings_path = Path(directory) / "ratings.dat"
            ratings_path.write_text(
                "1::10::5::3\n"
                "1::20::1::1\n"
                "1::30::4::2\n"
                "2::40::3::1\n"
                "2::50::5::2\n",
                encoding="latin-1",
            )
            sequences = load_user_sequences(ratings_path, min_seq_len=2)
        self.assertEqual(sequences, {1: [30, 10]})


if __name__ == "__main__":
    unittest.main()
