"""Makes the small files in data/ from the public ones. You only need this to rebuild them.

python prepare.py <folder>    the folder holds LCA_FY2026_Q3.xlsx and LCA_FY2026_Q4.xlsx from
                              https://www.dol.gov/agencies/eta/foreign-labor/performance
Needs: pip install polars fastexcel
"""
import sys
import urllib.request
from pathlib import Path

import polars as pl

from common import DATA, group

FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id="
COLUMNS = ["DECISION_DATE", "VISA_CLASS", "JOB_TITLE", "SOC_CODE"]


def filings(path):
    if path.suffix == ".parquet":
        table = pl.read_parquet(path, columns=COLUMNS)
    else:
        table = pl.read_excel(path, columns=COLUMNS, infer_schema_length=0)
    return table.filter(pl.col("VISA_CLASS") == "H-1B").select(
        pl.col("JOB_TITLE").str.to_lowercase().str.replace_all(r"\s+", " ").str.strip_chars().alias("title"),
        pl.col("SOC_CODE").map_elements(group, return_dtype=pl.String).alias("kind"))


def main(folder):
    find = lambda q: next(p for p in sorted(folder.iterdir()) if q in p.name.upper() and p.suffix in (".xlsx", ".parquet"))
    old, new = filings(find("Q3")), filings(find("Q4"))
    print(old.height, "filings to learn from,", new.height, "later ones")
    old.group_by("title", "kind").len("filings").sort("filings", "title", "kind", descending=[True, False, False]).write_csv(DATA / "train.csv")
    test = new.sample(4000, seed=26)
    seen = set(old["title"])
    test.with_columns(pl.Series("seen", [t in seen for t in test["title"]])).write_csv(DATA / "test.csv")
    (DATA / "retail.csv").write_bytes(urllib.request.urlopen(FRED + "RSAFSNA", timeout=60).read())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
