"""Quick inspection: what code prefixes exist in MEDS shards?"""
import polars as pl
from pathlib import Path

MEDS_DIR = Path("/path/to/workspace/mimicIV/mimiciv22output/data")
shards = sorted(MEDS_DIR.glob("data_*.parquet"))
shards = [s for s in shards if int(s.stem.split("_")[1]) < 5]  # only 5 for sample
meds = pl.concat([pl.read_parquet(p) for p in shards], how="vertical_relaxed")
meds = meds.filter(pl.col("code").is_not_null())
print(f"sample n events: {meds.height}")

# Extract prefix = part before the first '/'
prefixes = meds.with_columns(
    pl.col("code").str.split("/").list.first().alias("prefix")
).group_by("prefix").len().sort("len", descending=True).to_dicts()
for row in prefixes:
    print(f"  {row['prefix']:35s}: {row['len']:>12}")
