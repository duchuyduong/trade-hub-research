"""Out-of-core diagnostics of an exact recovery export; never opens MariaDB."""

from __future__ import annotations

import argparse
import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb
import exchange_calendars as xcals
import pandas as pd
import pyarrow.parquet as pq

from trade_hub.research.provenance import experiment_record

from .recovery import TABLES, digest_file, serial
from .recovery import quoted as mysql_quoted

PRICE_FIELDS = (
    "open",
    "high",
    "low",
    "close",
    "volume",
    "dividend_amount",
    "split_coefficient",
)
VALID_PRICE = "coalesce((symbol IS NOT NULL AND fiscal_date_ending IS NOT NULL AND open>0 AND high>0 AND low>0 AND close>0 AND low<=least(open,close) AND high>=greatest(open,close) AND volume>=0 AND volume=floor(volume) AND dividend_amount>=0 AND split_coefficient>0),false)"


def quoted(identifier: str) -> str:
    """DuckDB uses standard double-quoted identifiers, unlike MariaDB."""
    mysql_quoted(identifier)  # shared identifier validation, no SQL execution
    return '"' + identifier + '"'


def local_connection(output: Path) -> Any:
    """Bound local analytical memory; spill only into the private result directory."""
    connection = duckdb.connect()
    connection.execute("SET memory_limit='512MB'")
    connection.execute("SET threads=2")
    connection.execute("SET preserve_insertion_order=false")
    temporary = output / "spill"
    temporary.mkdir(exist_ok=True)
    connection.execute("SET temp_directory=?", (str(temporary),))
    return connection


def session_calendar(first: str, last: str) -> pd.DataFrame:
    """Number XNYS sessions inclusively so ordinal gaps identify missing bars."""
    calendar = xcals.get_calendar(
        "XNYS",
        start=pd.Timestamp(first) - pd.Timedelta(days=14),
        end=pd.Timestamp(last) + pd.Timedelta(days=14),
    )
    dates = calendar.sessions_in_range(first, last).tz_localize(None)
    return pd.DataFrame({"date": dates.date, "ordinal": range(len(dates))})


def audit_snapshot(snapshot: Path, output: Path) -> None:
    """Hash every source part, reconcile every exact numeric control and audit rows."""
    manifest = json.loads((snapshot / "manifest.json").read_text())
    if manifest["status"] != "complete":
        raise ValueError("source export is not complete")
    tables = json.loads((snapshot / "tables.json").read_text())
    if set(tables) != set(TABLES):
        raise ValueError("complete allowlisted table manifest required")
    with experiment_record(
        output,
        {
            "scope": "full recovered-data validation; source selection/availability uncertified",
            "source_manifest_sha256": digest_file(snapshot / "manifest.json"),
            "tables_sha256": digest_file(snapshot / "tables.json"),
        },
    ) as _:
        output.chmod(0o700)
        connection = local_connection(output)
        try:
            reports = {}
            for table, metadata in tables.items():
                if metadata["rows"] != metadata["control_totals"]["row_count"]:
                    raise ValueError("inconsistent table count metadata")
                parts = []
                for part in metadata["parts"]:
                    path = (snapshot / part["path"]).resolve()
                    if (
                        not path.is_relative_to(snapshot.resolve())
                        or digest_file(path) != part["sha256"]
                        or pq.read_metadata(path).num_rows != part["rows"]
                    ):
                        raise ValueError("source part path/hash verification failed")
                    parts.append(str(path))
                if not parts:
                    if metadata["rows"] != 0 or any(
                        value is not None
                        for key, value in metadata["control_totals"].items()
                        if key != "row_count"
                    ):
                        raise ValueError("empty table has nonempty source controls")
                    reports[table] = {
                        "rows": 0,
                        "controls_match": metadata["rows"] == 0,
                    }
                    continue
                connection.read_parquet(parts).create_view("raw", replace=True)
                columns = metadata["columns"]
                expressions = ["count(*) AS row_count"]
                expressions.extend(
                    f"SUM({quoted(c[4:])}) AS {quoted(c)}"
                    for c in metadata["control_totals"]
                    if c.startswith("sum_")
                )
                if "first_date" in metadata["control_totals"]:
                    expressions.extend(
                        [
                            "min(fiscal_date_ending) AS first_date",
                            "max(fiscal_date_ending) AS last_date",
                        ]
                    )
                cursor = connection.execute(
                    # SQL review: constant SQL grammar and validated identifiers only.
                    "SELECT " + ",".join(expressions) + " FROM raw"  # nosec B608
                )
                controls = dict(
                    zip([item[0] for item in cursor.description], cursor.fetchone())
                )
                for name, expected in metadata["control_totals"].items():
                    actual = controls[name]
                    if name.startswith("sum_") and expected is not None:
                        expected = Decimal(expected)
                        actual = Decimal(actual) if actual is not None else None
                    elif hasattr(actual, "isoformat"):
                        expected = (
                            actual.__class__.fromisoformat(expected)
                            if expected
                            else None
                        )
                    if actual != expected:
                        raise ValueError(
                            f"exact source controls disagree: {table}/{name}"
                        )
                checks = []
                for column in columns:
                    name = quoted(column["name"])
                    checks.append(
                        f"count(*) FILTER(WHERE {name} IS NULL) AS {quoted('null_' + column['name'])}"
                    )
                    if column["sql_type"].startswith(("decimal", "int")):
                        checks.extend(
                            [
                                f"count(*) FILTER(WHERE {name}=0) AS {quoted('zero_' + column['name'])}",
                                f"count(*) FILTER(WHERE {name}<0) AS {quoted('negative_' + column['name'])}",
                                f"min({name}) AS {quoted('minimum_' + column['name'])}",
                                f"max({name}) AS {quoted('maximum_' + column['name'])}",
                            ]
                        )
                # SQL review: constant SQL grammar and validated identifiers only.
                cursor = connection.execute("SELECT " + ",".join(checks) + " FROM raw")  # nosec B608
                outcomes = dict(
                    zip([item[0] for item in cursor.description], cursor.fetchone())
                )
                report = {
                    "rows": metadata["rows"],
                    "controls_match": True,
                    "field_diagnostics": outcomes,
                }
                if table != "StocksList":
                    duplicates = connection.sql(
                        "SELECT symbol,fiscal_date_ending,count(*) AS copies FROM raw GROUP BY symbol,fiscal_date_ending HAVING count(*)>1"
                    )
                    duplicate_path = output / f"{table}-duplicates.parquet"
                    duplicates.write_parquet(str(duplicate_path), compression="zstd")
                    report["duplicate_natural_keys"] = (
                        connection.read_parquet(str(duplicate_path))
                        .count("*")
                        .fetchone()[0]
                    )
                    if (
                        table != "DailyAdjustedData"
                        and report["duplicate_natural_keys"]
                    ):
                        connection.read_parquet(str(duplicate_path)).create_view(
                            "duplicate_keys", replace=True
                        )
                        payload_fields = [
                            quoted(c["name"]) for c in columns if c["key"] != "PRI"
                        ]
                        payload = (
                            "row("
                            + ",".join("r." + name for name in payload_fields)
                            + ")"
                        )
                        conflicts = connection.sql(
                            # SQL review: constant SQL grammar and validated identifiers only.
                            f"SELECT r.symbol,r.fiscal_date_ending,count(*) AS copies,min({payload}) IS DISTINCT FROM max({payload}) AS conflicting_payload FROM raw r JOIN duplicate_keys d USING(symbol,fiscal_date_ending) GROUP BY r.symbol,r.fiscal_date_ending"  # nosec B608
                        )
                        conflicts.write_parquet(
                            str(output / f"{table}-duplicate-conflicts.parquet")
                        )
                if table == "StocksList":
                    report.update(
                        ipo_dates=connection.execute(
                            "SELECT count(distinct ipo_date),min(ipo_date),max(ipo_date),count(distinct sector) FROM raw"
                        ).fetchone()
                    )
                    connection.sql(
                        "SELECT lower(trim(symbol)) AS folded_symbol,count(*) AS copies FROM raw GROUP BY folded_symbol HAVING count(*)>1"
                    ).write_parquet(str(output / "symbol-alias-collisions.parquet"))
                if table == "DailyAdjustedData":
                    report.update(
                        audit_prices(
                            connection,
                            output,
                            known_duplicate_keys=report["duplicate_natural_keys"],
                        )
                    )
                reports[table] = report
                (output / "audit.json").write_text(
                    json.dumps(reports, indent=2, default=serial, allow_nan=False)
                    + "\n"
                )
                print(
                    f"{table}: all {metadata['rows']} rows audited and controls reconciled",
                    flush=True,
                )
            daily_glob = str(snapshot / "DailyAdjustedData" / "*.parquet")
            listing_glob = str(snapshot / "StocksList" / "*.parquet")
            connection.read_parquet(daily_glob).create_view("prices", replace=True)
            connection.read_parquet(listing_glob).create_view("listings", replace=True)
            orphan = connection.execute(
                "SELECT count(distinct p.symbol) FROM prices p ANTI JOIN listings l USING(symbol)"
            ).fetchone()[0]
            reports["cross_table"] = {
                "price_symbols_without_metadata": orphan,
                "fundamental_availability": "No verified original public timestamp columns; ineligible for empirical PIT accounting signals",
            }
            (output / "audit.json").write_text(
                json.dumps(reports, indent=2, default=serial, allow_nan=False) + "\n"
            )
        finally:
            connection.close()


def audit_prices(
    connection: Any, output: Path, *, known_duplicate_keys: int | None = None
) -> dict[str, Any]:
    """Retain conflicts/rejections; deduplicate only explicitly identical payloads."""
    payload = "row(" + ",".join(quoted(name) for name in PRICE_FIELDS) + ")"
    # MIN/MAX of exact tuples avoids a second high-cardinality DISTINCT hash set.
    if known_duplicate_keys == 0:
        # The same snapshot's complete natural-key audit has already proved
        # uniqueness. Do not aggregate all seven decimal payload fields again.
        keys = connection.sql(
            "SELECT symbol,fiscal_date_ending,DailyAdjustedID AS keep_id,1 AS copies,false AS conflict FROM raw"
        )
    else:
        keys = connection.sql(
            # SQL review: constant SQL grammar and validated identifiers only.
            f"SELECT symbol,fiscal_date_ending,min(DailyAdjustedID) AS keep_id,count(*) AS copies,min({payload}) IS DISTINCT FROM max({payload}) AS conflict FROM raw GROUP BY symbol,fiscal_date_ending"  # nosec B608
        )
    keys.write_parquet(str(output / "daily-keys.parquet"), compression="zstd")
    connection.read_parquet(str(output / "daily-keys.parquet")).create_view(
        "keys", replace=True
    )
    rejected_query = (
        # SQL review: constant SQL grammar and validated identifiers only.
        f"SELECT raw.*,1 AS copies,false AS conflict,true AS invalid_values FROM raw WHERE NOT ({VALID_PRICE})"  # nosec B608
        if known_duplicate_keys == 0
        # SQL review: constant SQL grammar and validated identifiers only.
        else f"SELECT raw.*,keys.copies,keys.conflict FROM (SELECT *,NOT ({VALID_PRICE}) AS invalid_values FROM raw) raw JOIN keys ON raw.symbol IS NOT DISTINCT FROM keys.symbol AND raw.fiscal_date_ending IS NOT DISTINCT FROM keys.fiscal_date_ending WHERE keys.conflict OR raw.invalid_values"  # nosec B608
    )
    connection.sql(rejected_query).write_parquet(
        str(output / "rejected-daily.parquet"), compression="zstd"
    )
    first, last = connection.execute(
        "SELECT min(fiscal_date_ending),max(fiscal_date_ending) FROM raw"
    ).fetchone()
    calendar = session_calendar(str(first), str(last))
    calendar.to_parquet(output / "calendar.parquet", index=False)
    connection.register("calendar", calendar)
    canonical_query = (
        # SQL review: constant SQL grammar and validated identifiers only.
        f"SELECT raw.* FROM raw WHERE {VALID_PRICE}"  # nosec B608
        if known_duplicate_keys == 0
        # SQL review: constant SQL grammar and validated identifiers only.
        else f"SELECT raw.* FROM (SELECT * FROM raw WHERE {VALID_PRICE}) raw JOIN keys ON raw.DailyAdjustedID=keys.keep_id AND NOT keys.conflict"  # nosec B608
    )
    connection.sql(canonical_query).write_parquet(
        str(output / "canonical-daily.parquet"), compression="zstd"
    )
    connection.read_parquet(str(output / "canonical-daily.parquet")).create_view(
        "canonical", replace=True
    )
    connection.sql(
        "SELECT symbol,min(fiscal_date_ending) AS first_date,max(fiscal_date_ending) AS last_date,count(*) AS valid_rows,count(*) FILTER(WHERE c.ordinal IS NULL) AS off_calendar,count(*) FILTER(WHERE volume=0) AS zero_volume,sum(CAST(close AS DOUBLE)*CAST(volume AS DOUBLE)) AS dollar_volume_sum FROM canonical p LEFT JOIN calendar c ON p.fiscal_date_ending=c.date GROUP BY symbol ORDER BY symbol"
    ).write_parquet(str(output / "coverage.parquet"), compression="zstd")
    connection.sql(
        "SELECT * FROM canonical WHERE split_coefficient<>1 OR dividend_amount<>0"
    ).write_parquet(str(output / "corporate-actions.parquet"), compression="zstd")
    connection.sql(
        "WITH changes AS (SELECT p.*,c.ordinal,lag(c.ordinal) OVER w AS prior_ordinal,lag(close) OVER w AS prior_close FROM canonical p LEFT JOIN calendar c ON p.fiscal_date_ending=c.date WINDOW w AS (PARTITION BY symbol ORDER BY fiscal_date_ending)) SELECT symbol,DailyAdjustedID,fiscal_date_ending,ordinal-prior_ordinal AS session_distance,split_coefficient*(close+dividend_amount)/prior_close AS gross_return FROM changes WHERE ordinal-prior_ordinal>1 OR (ordinal-prior_ordinal=1 AND (split_coefficient*(close+dividend_amount)/prior_close NOT BETWEEN .5 AND 1.5))"
    ).write_parquet(str(output / "gaps-and-return-flags.parquet"), compression="zstd")
    totals = connection.execute(
        "SELECT count(*),sum(copies-1),count(*) FILTER(WHERE conflict) FROM keys"
    ).fetchone()
    invalid = connection.execute(
        # SQL review: constant SQL grammar and validated identifiers only.
        f"SELECT count(*) FROM raw WHERE NOT ({VALID_PRICE})"  # nosec B608
    ).fetchone()[0]
    count = connection.execute("SELECT count(*) FROM canonical").fetchone()[0]
    return {
        "natural_keys": totals[0],
        "duplicate_extra_rows": totals[1],
        "conflicting_keys": totals[2],
        "invalid_raw_rows": invalid,
        "canonical_rows": count,
        "calendar_sessions": len(calendar),
        "rejection_policy": "all conflicts and invalid values retained separately; identical copies coalesced with minimum source PK",
        "identity_limitation": "symbol tracks only, no verified stable-ID history; no missing bar is classified as a halt/delisting",
    }


def main() -> None:
    """Audit a private snapshot without contacting the source database."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit_snapshot(args.snapshot, args.output)


if __name__ == "__main__":
    main()
