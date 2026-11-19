"""Pass protection: build drill/game metrics and test links A/B/C.

    uv run python attempts/01_oline/scripts/build_pulls.py      # sides (not required here, but keeps data fresh)
    uv run python attempts/01_oline/scripts/analyze_passpro.py  # ~1 min

Writes to data/processed/passpro/: combine_reps, game_snaps, players, links (.parquet).
"""

import polars as pl

from bdb27.oline import passpro, passpro_models

OUT = passpro_models.PASSPRO


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    passpro.combine_reps().write_parquet(OUT / "combine_reps.parquet")
    passpro.game_snaps().write_parquet(OUT / "game_snaps.parquet")
    pt = passpro_models.player_table()
    pt.write_parquet(OUT / "players.parquet")
    links = passpro_models.links(pt)
    links.write_parquet(OUT / "links.parquet")
    pl.Config.set_tbl_rows(40)
    print(links.with_columns(pl.col("r", "lo", "hi").round(2),
                             ci_excludes_0=(pl.col("lo") > 0) | (pl.col("hi") < 0)).sort("link", "r"))


if __name__ == "__main__":
    main()
