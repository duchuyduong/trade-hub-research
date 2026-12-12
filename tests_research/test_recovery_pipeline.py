"""Entire exact-decimal migration/audit pipeline against a bounded read-only double."""

from __future__ import annotations

import json
from datetime import date
from decimal import Decimal

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from trade_hub.data.recovery import (
    TABLES,
    RecoveryConfig,
    export_snapshot,
    serial,
    table_schema,
)
from trade_hub.data.recovery_audit import audit_snapshot


class RecoveryDouble:
    """Emulates metadata/SELECT semantics only; rejects any unexpected SQL verb."""

    def __init__(self, config):
        self.config = config
        self.db = duckdb.connect()
        self.calls = []
        self.limits = []
        self.closed = False
        self.rolled_back = False
        self.tables = {}
        for table in TABLES:
            if table == "StocksList":
                data = pa.table(
                    {
                        "StocksID": [1, 2],
                        "symbol": ["A", " A "],
                        "ipo_date": [date(2020, 1, 1)] * 2,
                        "sector": ["broad", "broad"],
                    }
                )
            elif table in (
                "DailyAdjustedData",
                "ModifiedDailyAdjustedData",
                "SPYDailyAdjustedData",
            ):
                n = 4 if table == "DailyAdjustedData" else 0
                schema = pa.schema(
                    [
                        ("DailyAdjustedID", pa.int64()),
                        ("fiscal_date_ending", pa.date32()),
                        ("symbol", pa.string()),
                        *[
                            (name, pa.decimal128(24, 10))
                            for name in (
                                "open",
                                "high",
                                "low",
                                "close",
                                "volume",
                                "dividend_amount",
                                "split_coefficient",
                            )
                        ],
                    ]
                )
                rows = [
                    {
                        "DailyAdjustedID": i + 1,
                        "fiscal_date_ending": date(2020, 1, i + 2),
                        "symbol": "A",
                        "open": Decimal("100.1234567890"),
                        "high": Decimal("102"),
                        "low": Decimal("99"),
                        "close": Decimal("101"),
                        "volume": None if i == 3 else Decimal("100"),
                        "dividend_amount": Decimal("0.1"),
                        "split_coefficient": Decimal(1),
                    }
                    for i in range(n)
                ]
                # Two valid exchange sessions, one off-calendar, one NULL volume.
                data = pa.Table.from_pylist(rows, schema=schema)
            else:
                data = pa.table(
                    {
                        "StatementID": [1, 2],
                        "fiscal_date_ending": [date(2019, 12, 31)] * 2,
                        "symbol": ["A", "A"],
                        "value": pa.array(
                            [Decimal("1.0000000001"), Decimal("2.0000000002")],
                            type=pa.decimal128(24, 10),
                        ),
                    }
                )
            self.tables[table] = data
            self.db.register(table, data)

    def cursor(self):
        return DoubleCursor(self)

    def rollback(self):
        self.rolled_back = True

    def close(self):
        self.closed = True
        self.db.close()


class DoubleCursor:
    def __init__(self, parent):
        self.parent = parent
        self.rows = []
        self.description = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def execute(self, sql, args=None):
        self.parent.calls.append(sql)
        if sql.startswith(("SET SESSION", "START TRANSACTION")):
            return
        assert sql.startswith("SELECT"), "unexpected source mutation"
        if "SELECT @@version" in sql:
            self.rows = [
                (
                    "10.4.28-MariaDB",
                    str(self.parent.config.expected_datadir),
                    str(self.parent.config.socket),
                    1,
                    "REPEATABLE-READ",
                    1,
                    "stocks_data",
                )
            ]
        elif "SELECT @@session" in sql:
            self.rows = [(1, 1)]
        elif "information_schema.TABLES" in sql:
            self.rows = [("InnoDB",)]
        elif "information_schema.COLUMNS" in sql:
            schema = self.parent.tables[args[1]].schema
            self.rows = []
            for i, field in enumerate(schema):
                if pa.types.is_decimal(field.type):
                    kind, precision, scale, sql_type = (
                        "decimal",
                        24,
                        10,
                        "decimal(24,10)",
                    )
                elif pa.types.is_integer(field.type):
                    kind, precision, scale, sql_type = "int", 10, 0, "int(11)"
                elif pa.types.is_date(field.type):
                    kind, precision, scale, sql_type = "date", None, None, "date"
                else:
                    kind, precision, scale, sql_type = (
                        "varchar",
                        None,
                        None,
                        "varchar(30)",
                    )
                self.rows.append(
                    (
                        field.name,
                        kind,
                        precision,
                        scale,
                        "YES",
                        "PRI" if i == 0 else "",
                        sql_type,
                    )
                )
        else:
            if "LIMIT" in sql:
                self.parent.limits.append(args[-1])
            cursor = self.parent.db.execute(
                sql.replace("`", '"').replace("%s", "?"), args or ()
            )
            self.description = cursor.description
            self.rows = cursor.fetchall()

    def fetchall(self):
        return self.rows

    def fetchone(self):
        return self.rows[0] if self.rows else None


def test_entire_bounded_export_exact_values_audit_controls_and_tamper(tmp_path):
    config = RecoveryConfig(
        tmp_path / "recovery.sock", tmp_path / "recovery", batch_rows=2
    )
    source = RecoveryDouble(config)
    output = tmp_path / "snapshot"
    export_snapshot(config, output, connect=lambda **kwargs: source)
    assert source.closed and source.rolled_back
    assert source.limits and set(source.limits) == {2}
    assert all(
        sql.startswith(("SELECT", "SET SESSION", "START TRANSACTION"))
        for sql in source.calls
    )
    receipt = json.loads((output / "tables.json").read_text())
    assert len(receipt) == 10
    assert len(receipt["DailyAdjustedData"]["parts"]) == 2
    part = output / "DailyAdjustedData" / "part-00000.parquet"
    first = pq.read_table(part).to_pylist()[0]
    assert first["open"] == Decimal("100.1234567890")
    audited = tmp_path / "audit"
    audit_snapshot(output, audited)
    reports = json.loads((audited / "audit.json").read_text())
    assert all(
        r["controls_match"] for name, r in reports.items() if name != "cross_table"
    )
    assert reports["DailyAdjustedData"]["invalid_raw_rows"] == 1
    assert reports["DailyAdjustedData"]["field_diagnostics"]["null_volume"] == 1
    assert reports["BalanceSheetYearly"]["duplicate_natural_keys"] == 1
    assert pd.read_parquet(
        audited / "BalanceSheetYearly-duplicate-conflicts.parquet"
    ).conflicting_payload.all()
    assert len(pd.read_parquet(audited / "symbol-alias-collisions.parquet")) == 1
    # Changed bytes must fail before any value is trusted, not merely fail a count.
    with part.open("ab") as stream:
        stream.write(b"altered")
    with pytest.raises(ValueError, match="hash"):
        audit_snapshot(output, tmp_path / "tampered")
    assert (
        json.loads((tmp_path / "tampered" / "manifest.json").read_text())["status"]
        == "failed"
    )
    with pytest.raises(FileExistsError):
        export_snapshot(
            config, output, connect=lambda **kwargs: pytest.fail("must not reconnect")
        )


def test_schema_and_configuration_fail_closed(tmp_path):
    with pytest.raises(ValueError):
        RecoveryConfig(tmp_path / "sock", tmp_path / "data", batch_rows=100001)
    with pytest.raises(ValueError):
        RecoveryConfig(tmp_path / "sock", tmp_path / "data", database="bad; sql")
    with pytest.raises(ValueError):
        RecoveryConfig(type(tmp_path)("relative"), tmp_path / "data")
    source = RecoveryDouble(RecoveryConfig(tmp_path / "sock", tmp_path / "data"))
    try:
        with pytest.raises(ValueError, match="allowlist"):
            table_schema(source, "stocks_data", "not_a_source_table")
        with pytest.raises(TypeError):
            serial(object())
    finally:
        source.close()
