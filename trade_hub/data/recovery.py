"""Read-only, identity-guarded MariaDB snapshots into exact-decimal Parquet.

No source mutation operation is exposed. Keyset batches bound client memory;
all tables share a REPEATABLE READ / READ ONLY consistent snapshot. A broken
connection fails the export rather than silently resuming a different vintage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import date, datetime
from decimal import Decimal
from importlib.metadata import version
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pymysql

from trade_hub.research.provenance import experiment_record

TABLES = (
    "StocksList",
    "DailyAdjustedData",
    "BalanceSheetQuarterly",
    "BalanceSheetYearly",
    "CashFlowStatementQuarterly",
    "CashFlowStatementYearly",
    "IncomeStatementQuarterly",
    "IncomeStatementYearly",
    "ModifiedDailyAdjustedData",
    "SPYDailyAdjustedData",
)
IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass(frozen=True)
class RecoveryConfig:
    """Explicit local recovery identity; credentials are read only from environment."""

    socket: Path
    expected_datadir: Path
    database: str = "stocks_data"
    user: str = "root"
    password_env: str = "TRADEHUB_RECOVERY_PASSWORD"
    batch_rows: int = 50_000

    def __post_init__(self) -> None:
        if (
            not IDENTIFIER.fullmatch(self.database)
            or type(self.batch_rows) is not int
            or not 1 <= self.batch_rows <= 100_000
        ):
            raise ValueError("invalid database identifier or bounded batch size")
        if not self.socket.is_absolute() or not self.expected_datadir.is_absolute():
            raise ValueError(
                "explicit absolute socket and expected data directory required"
            )


def quoted(identifier: str) -> str:
    """Validate SQL identifiers separately from bound scalar query parameters."""
    if not IDENTIFIER.fullmatch(identifier):
        raise ValueError("unsafe SQL identifier")
    return f"`{identifier}`"


def serial(value: Any) -> Any:
    """Lossless JSON representation of decimal/date control metadata."""
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, date | datetime):
        return value.isoformat()
    raise TypeError("unsupported metadata value")


def digest_file(path: Path) -> str:
    """Stream file bytes into SHA-256 and return the hexadecimal digest."""
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@contextmanager
def readonly_recovery(
    config: RecoveryConfig, *, connect: Callable[..., Any] = pymysql.connect
) -> Iterator[tuple[Any, dict[str, object]]]:
    """Verify the server's real data directory before reading any application table."""
    connection = connect(
        unix_socket=str(config.socket),
        user=config.user,
        password=os.environ.get(config.password_env, ""),
        database=config.database,
        charset="utf8mb4",
        autocommit=False,
        connect_timeout=5,
        read_timeout=300,
    )
    try:
        with connection.cursor() as cursor:
            cursor.execute("SET SESSION TRANSACTION ISOLATION LEVEL REPEATABLE READ")
            cursor.execute("SET SESSION TRANSACTION READ ONLY")
            cursor.execute("START TRANSACTION WITH CONSISTENT SNAPSHOT, READ ONLY")
            cursor.execute(
                "SELECT @@version, @@datadir, @@socket, @@session.tx_read_only, @@session.tx_isolation, @@in_transaction, DATABASE()"
            )
            server, datadir, socket, readonly, isolation, active, database = (
                cursor.fetchone()
            )
            if (
                Path(datadir).resolve() != config.expected_datadir.resolve()
                or Path(socket).resolve() != config.socket.resolve()
                or readonly != 1
                or active != 1
                or isolation != "REPEATABLE-READ"
                or database != config.database
                or "MariaDB" not in server
            ):
                raise ValueError(
                    "recovery identity/read-only snapshot verification failed"
                )
        yield (
            connection,
            {
                "version": server,
                "datadir": str(Path(datadir).resolve()),
                "socket": str(Path(socket).resolve()),
                "database": database,
                "transaction_read_only": True,
                "isolation": isolation,
            },
        )
    finally:
        try:
            connection.rollback()
        finally:
            connection.close()


def table_schema(
    connection: Any, database: str, table: str
) -> tuple[pa.Schema, list[dict[str, Any]], str]:
    """Return Arrow schema, SQL metadata and the single streaming key for InnoDB."""
    if table not in TABLES:
        raise ValueError("table is outside the recovery allowlist")
    with connection.cursor() as cursor:
        cursor.execute(
            "SELECT ENGINE FROM information_schema.TABLES WHERE TABLE_SCHEMA=%s AND TABLE_NAME=%s",
            (database, table),
        )
        result = cursor.fetchone()
        if not result or result[0] != "InnoDB":
            raise ValueError("consistent export requires an existing InnoDB table")
        cursor.execute(
            "SELECT COLUMN_NAME,DATA_TYPE,NUMERIC_PRECISION,NUMERIC_SCALE,IS_NULLABLE,COLUMN_KEY,COLUMN_TYPE FROM information_schema.COLUMNS WHERE TABLE_SCHEMA=%s AND TABLE_NAME=%s ORDER BY ORDINAL_POSITION",
            (database, table),
        )
        metadata = []
        fields = []
        keys = []
        for name, kind, precision, scale, nullable, key, sql_type in cursor.fetchall():
            if kind == "decimal":
                arrow_type = pa.decimal128(int(precision), int(scale))
            elif kind in {"int", "bigint", "smallint", "tinyint"}:
                arrow_type = pa.int64()
            elif kind == "date":
                arrow_type = pa.date32()
            elif kind in {"varchar", "char", "text"}:
                arrow_type = pa.string()
            else:
                raise ValueError(f"unsupported source type: {kind}")
            fields.append(pa.field(name, arrow_type, nullable=nullable == "YES"))
            metadata.append(
                {
                    "name": name,
                    "sql_type": sql_type,
                    "nullable": nullable == "YES",
                    "key": key,
                }
            )
            if key == "PRI":
                keys.append(name)
    if len(keys) != 1:
        raise ValueError("one unambiguous primary key required for bounded streaming")
    return pa.schema(fields), metadata, keys[0]


def control_totals(connection: Any, table: str, schema: pa.Schema) -> dict[str, Any]:
    """Independent server aggregates, compared with Parquet during local audit."""
    expressions = ["COUNT(*) AS row_count"]
    for field in schema:
        name = quoted(field.name)
        if pa.types.is_integer(field.type) or pa.types.is_decimal(field.type):
            expressions.append(f"SUM({name}) AS {quoted('sum_' + field.name)}")
        if field.name == "fiscal_date_ending":
            expressions.extend(
                [f"MIN({name}) AS first_date", f"MAX({name}) AS last_date"]
            )
    with connection.cursor() as cursor:
        # SQL review: identifiers validated by quoted(), no scalar interpolation.
        cursor.execute(f"SELECT {','.join(expressions)} FROM {quoted(table)}")  # nosec B608
        return dict(zip((item[0] for item in cursor.description), cursor.fetchone()))


def export_snapshot(
    config: RecoveryConfig,
    output: Path,
    *,
    connect: Callable[..., Any] = pymysql.connect,
) -> None:
    """Export all allowlisted tables without floats, offsets, source writes or retries."""
    source = Path(__file__).read_bytes()
    plan = {
        "scope": "private exact raw recovery snapshot; not point-in-time research data",
        "export_source_sha256": hashlib.sha256(source).hexdigest(),
        "config": {
            **asdict(config),
            "socket": str(config.socket),
            "expected_datadir": str(config.expected_datadir),
            "password_env": config.password_env,
        },
        "versions": {name: version(name) for name in ("PyMySQL", "pyarrow")},
        "tables": list(TABLES),
    }
    with experiment_record(output, plan):
        output.chmod(0o700)
        (output / "export_source.py").write_bytes(source)
        with readonly_recovery(config, connect=connect) as (connection, identity):
            (output / "identity.json").write_text(json.dumps(identity, indent=2) + "\n")
            reports = {}
            for table in TABLES:
                schema, columns, key = table_schema(connection, config.database, table)
                controls = control_totals(connection, table, schema)
                directory = output / table
                directory.mkdir(mode=0o700)
                count = 0
                last = None
                parts: list[dict[str, Any]] = []
                while True:
                    where = "" if last is None else f" WHERE {quoted(key)} > %s"
                    parameters = (
                        (config.batch_rows,)
                        if last is None
                        else (last, config.batch_rows)
                    )
                    with connection.cursor() as cursor:
                        cursor.execute(
                            # SQL review: allowlisted table, validated key, bound scalars.
                            f"SELECT * FROM {quoted(table)}{where} ORDER BY {quoted(key)} LIMIT %s",  # nosec B608
                            parameters,
                        )
                        rows = cursor.fetchall()  # SQL LIMIT enforces bounded memory.
                    if not rows:
                        break
                    batch = pa.Table.from_arrays(
                        [
                            pa.array(values, type=field.type)
                            for values, field in zip(zip(*rows), schema)
                        ],
                        schema=schema,
                    )
                    part = directory / f"part-{len(parts):05d}.parquet"
                    pq.write_table(
                        batch,
                        part,
                        compression="zstd",
                        row_group_size=min(config.batch_rows, 25_000),
                    )
                    part.chmod(0o600)
                    last = rows[-1][schema.get_field_index(key)]
                    parts.append(
                        {
                            "path": str(part.relative_to(output)),
                            "rows": len(rows),
                            "sha256": digest_file(part),
                            "first_key": rows[0][schema.get_field_index(key)],
                            "last_key": last,
                        }
                    )
                    count += len(rows)
                    print(f"{table}: {count} rows exported", flush=True)
                if count != controls["row_count"]:
                    raise ValueError("source/export row counts differ")
                reports[table] = {
                    "rows": count,
                    "primary_key": key,
                    "columns": columns,
                    "control_totals": controls,
                    "parts": parts,
                }
                (output / "tables.json").write_text(
                    json.dumps(reports, indent=2, default=serial, allow_nan=False)
                    + "\n"
                )
            with connection.cursor() as cursor:
                cursor.execute("SELECT @@session.tx_read_only,@@in_transaction")
                if cursor.fetchone() != (1, 1):
                    raise ValueError("read-only snapshot was not preserved")


def main() -> None:
    """Export a read-only snapshot after verifying the supplied recovery identity."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--expected-datadir", type=Path, required=True)
    parser.add_argument("--database", default="stocks_data")
    parser.add_argument("--user", default="root")
    parser.add_argument("--batch-rows", type=int, default=50_000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export_snapshot(
        RecoveryConfig(
            args.socket,
            args.expected_datadir,
            args.database,
            args.user,
            batch_rows=args.batch_rows,
        ),
        args.output,
    )


if __name__ == "__main__":
    main()
