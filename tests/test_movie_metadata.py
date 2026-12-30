import csv
import tempfile
import unittest
from pathlib import Path

import experiment
from recommender import MovieCatalog


class MovieMetadataTests(unittest.TestCase):
    def test_poster_requires_own_id_and_full_title(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "movies.dat").write_text(
                "900::An American in Paris (1951)::Musical\n"
                "3813::Interiors (1978)::Drama\n"
                "3814::Love and Death (1975)::Comedy\n"
                "3054::Pokémon: The First Movie (1998)::Animation\n", encoding="latin-1"
            )
            (root / "movies_details_clean.csv").write_text(
                "Id,Title,Release Date,Overview,Vote Count,Poster Path\n"
                "900,An American in Paris,1951,A,5,900_An American Werewolf in Paris.jpg\n"
                "3813,Interiors,1978,B,6,3814_Love and Death.jpg\n"
                "3814,Love and Death,1975,C,7,\n"
                "3054,Pokémon: The First Movie,1998,D,8,3054_Pokémon  The First Movie.jpg\n"
            )
            posters = root / "posters"
            posters.mkdir()
            for name in ("900_An American Werewolf in Paris.jpg", "3814_Love and Death.jpg",
                         "3054_Poke\u0301mon  The First Movie.jpg"):
                (posters / name).write_bytes(b"example")
            catalog = MovieCatalog("ml1m", directory)
            self.assertEqual(set(catalog.movie_ids), {"3814", "3054"})
            self.assertIsNone(catalog.poster_path("900"))
            self.assertIsNone(catalog.poster_path("3813"))
            self.assertEqual(catalog.poster_path("3814").name, "3814_Love and Death.jpg")
            self.assertIsNone(catalog.poster_path("*"))

    def test_exact_alias_in_same_year_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "movies.dat").write_text(
                "47::Seven (Se7en) (1995)::Crime|Thriller\n"
                "97::Hate (Haine, La) (1995)::Drama\n"
                "98::Film (Another film) (1995)::Drama\n"
                "99::Film (Another film) (1995)::Drama\n",
                encoding="latin-1",
            )
            (root / "movies_details_clean.csv").write_text(
                "Id,Title,Release Date\n47,Se7en,1995\n97,La Haine,1995\n"
                "98,Another film,2003\n99,Another,1995\n"
            )
            movies = experiment.metadata_index(root)
            self.assertEqual({k for k, row in movies.items() if row[2]}, {"47", "97"})
            card = experiment.canonical({"id": "47"}, root)
            self.assertEqual(card["genres"], ["Crime", "Thriller"])
            self.assertEqual(card["title"], "Seven (Se7en) (1995)")

    def test_trailing_articles_match_but_wrong_year_is_excluded(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "movies.dat").write_text(
                "511::Program, The (1993)::Action|Drama\n"
                "1610::Hunt for Red October, The (1990)::Action|Thriller\n"
                "1672::Rainmaker, The (1997)::Drama\n"
                "2599::Election (1999)::Comedy\n",
                encoding="latin-1",
            )
            posters = root / "posters"
            posters.mkdir()
            with (root / "movies_details_clean.csv").open(
                "w", encoding="utf-8", newline=""
            ) as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=[
                        "Id", "Title", "Overview", "Genres", "Rating",
                        "Vote Count", "Release Date", "Poster Path",
                    ],
                )
                writer.writeheader()
                for movie_id, title, year in [
                    ("511", "The Program", "2015"),
                    ("1610", "The Hunt for Red October", "1990"),
                    ("1672", "The Rainmaker", "1997"),
                    ("2599", "Election", "1999"),
                ]:
                    poster = f"{movie_id}_{title}.jpg"
                    (posters / poster).write_bytes(b"poster")
                    writer.writerow(
                        {
                            "Id": movie_id,
                            "Title": title,
                            "Overview": "Description",
                            "Genres": "Drama",
                            "Rating": 7,
                            "Vote Count": 100,
                            "Release Date": f"{year}-01-01",
                            "Poster Path": poster,
                        }
                    )

            matches = experiment.movies(str(root))
            self.assertTrue(matches["1610"][2])
            self.assertTrue(matches["1672"][2])
            self.assertFalse(matches["511"][2])

            catalog = MovieCatalog("ml1m", str(root))
            self.assertEqual(set(catalog.movie_ids), {"1610", "1672", "2599"})
            for movie_id in catalog.movie_ids:
                self.assertTrue(catalog.poster_path(movie_id).is_file())


if __name__ == "__main__":
    unittest.main()
