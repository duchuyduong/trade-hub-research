"""Out-of-core causal split/dividend wealth for every validated legacy track."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from trade_hub.research.provenance import experiment_record

from .recovery import digest_file
from .recovery_audit import local_connection

WEALTH_QUERY = """
WITH prior AS (
 SELECT b.*, c.ordinal,
 lag(c.ordinal) OVER w AS prior_ordinal,
 lag(CAST(close AS DOUBLE)) OVER w AS prior_close
 FROM bars b JOIN calendar c ON b.fiscal_date_ending=c.date
 WINDOW w AS (PARTITION BY symbol ORDER BY fiscal_date_ending)
), returns AS (
 SELECT *, ordinal-prior_ordinal AS session_distance,
 CASE WHEN ordinal-prior_ordinal=1 THEN CAST(split_coefficient AS DOUBLE)*CAST(close AS DOUBLE)/prior_close END AS split_gross_return,
 CASE WHEN ordinal-prior_ordinal=1 THEN CAST(split_coefficient AS DOUBLE)*(CAST(close AS DOUBLE)+CAST(dividend_amount AS DOUBLE))/prior_close END AS total_gross_return,
 sum(CASE WHEN prior_ordinal IS NULL OR ordinal-prior_ordinal<>1 THEN 1 ELSE 0 END) OVER (PARTITION BY symbol ORDER BY fiscal_date_ending ROWS UNBOUNDED PRECEDING) AS segment
 FROM prior
)
SELECT * EXCLUDE(prior_close,prior_ordinal,ordinal),
 100*exp(sum(ln(coalesce(split_gross_return,1))) OVER w) AS split_index,
 100*exp(sum(ln(coalesce(total_gross_return,1))) OVER w) AS total_return_index
FROM returns
WINDOW w AS (PARTITION BY symbol,segment ORDER BY fiscal_date_ending ROWS UNBOUNDED PRECEDING)
"""


def reconstruct_dataset(audit: Path, output: Path) -> None:
    """Stream segmented derived values; unknown intervening sessions remain unknown."""
    if json.loads((audit / "manifest.json").read_text())["status"] != "complete":
        raise ValueError("completed source audit required")
    plan = {
        "scope": "source-convention forward wealth, no verified issuer identity or terminal-payoff claim",
        "canonical_sha256": digest_file(audit / "canonical-daily.parquet"),
        "calendar_sha256": digest_file(audit / "calendar.parquet"),
        "dividend_basis": "cash per post-split share, reinvested at ex-date close",
        "split_policy": "exact stored values; no rational rounding",
        "gap_policy": "gross return NULL, new segment/base 100; never join segments",
    }
    with experiment_record(output, plan):
        output.chmod(0o700)
        connection = local_connection(output)
        try:
            connection.read_parquet(str(audit / "canonical-daily.parquet")).create_view(
                "bars"
            )
            connection.read_parquet(str(audit / "calendar.parquet")).create_view(
                "calendar"
            )
            connection.sql(WEALTH_QUERY).write_parquet(
                str(output / "segmented-wealth.parquet"), compression="zstd"
            )
            connection.read_parquet(
                str(output / "segmented-wealth.parquet")
            ).create_view("wealth")
            cursor = connection.execute(
                "SELECT count(*) AS rows,count(distinct symbol) AS tracks,count(*) FILTER(WHERE total_gross_return IS NULL) AS segment_starts,count(*) FILTER(WHERE NOT isfinite(total_return_index) OR total_return_index<=0) AS unusable_wealth_rows FROM wealth"
            )
            summary = dict(zip([x[0] for x in cursor.description], cursor.fetchone()))
            expected = connection.execute("SELECT count(*) FROM bars").fetchone()[0]
            if summary["rows"] != expected or summary["unusable_wealth_rows"]:
                raise ValueError(
                    "unmapped calendar sessions or invalid reconstructed wealth"
                )
            (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            (output / "output-hashes.json").write_text(
                json.dumps(
                    {
                        "segmented-wealth.parquet": digest_file(
                            output / "segmented-wealth.parquet"
                        )
                    },
                    indent=2,
                )
                + "\n"
            )
        finally:
            connection.close()


def main() -> None:
    """Reconstruct segmented wealth from a completed local audit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reconstruct_dataset(args.audit, args.output)


if __name__ == "__main__":
    main()
