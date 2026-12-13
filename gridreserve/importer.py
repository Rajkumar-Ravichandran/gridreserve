"""Validate and pair local CAISO SLD_FCST ZIP exports on UTC hour starts."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import tempfile
import zipfile
from dataclasses import asdict, dataclass
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

PACIFIC = ZoneInfo("America/Los_Angeles")
UTC = timezone.utc
Role = Literal["DAM", "ACTUAL"]
DATA_ITEMS: dict[str, str] = {
    "DAM": "SYS_FCST_DA_MW",
    "ACTUAL": "SYS_FCST_ACT_MW",
}
TAC_AREA = "CA ISO-TAC"
REQUIRED_COLUMNS = frozenset({
    "INTERVALSTARTTIME_GMT",
    "INTERVALENDTIME_GMT",
    "OPR_DT",
    "MARKET_RUN_ID",
    "TAC_AREA_NAME",
    "XML_DATA_ITEM",
    "MW",
})
MAX_ARCHIVE_BYTES = 64 * 1024 * 1024
MAX_CSV_BYTES = 256 * 1024 * 1024


class ImportValidationError(ValueError):
    """Raised when an input archive does not satisfy the import contract."""


@dataclass(frozen=True)
class SourceDigest:
    role: Role
    filename: str
    zip_sha256: str
    csv_member: str
    csv_sha256: str
    row_count: int


@dataclass(frozen=True)
class SeriesData:
    role: Role
    start_date: date
    end_date: date
    values: dict[datetime, Decimal]
    source: SourceDigest


@dataclass(frozen=True)
class PairedHour:
    interval_start_utc: datetime
    forecast_mw: Decimal
    actual_mw: Decimal

    @property
    def error_mw(self) -> Decimal:
        return self.actual_mw - self.forecast_mw


def _operating_date(value: str | date, field: str) -> date:
    if isinstance(value, datetime):
        raise ImportValidationError(f"{field} must be an operating date, not a datetime")
    if isinstance(value, date):
        return value
    try:
        parsed = date.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise ImportValidationError(f"{field} must use YYYY-MM-DD") from exc
    if parsed.isoformat() != value:
        raise ImportValidationError(f"{field} must use YYYY-MM-DD")
    return parsed


def expected_utc_hours(start_date: str | date, end_date: str | date) -> tuple[datetime, ...]:
    """Return the complete UTC-hour grid for inclusive Pacific operating dates."""
    start = _operating_date(start_date, "start_date")
    end = _operating_date(end_date, "end_date")
    if start > end:
        raise ImportValidationError("start_date must be on or before end_date")

    hours: list[datetime] = []
    operating_day = start
    while operating_day <= end:
        local_start = datetime.combine(operating_day, time.min, tzinfo=PACIFIC)
        local_end = datetime.combine(operating_day + timedelta(days=1), time.min, tzinfo=PACIFIC)
        current = local_start.astimezone(UTC)
        stop = local_end.astimezone(UTC)
        while current < stop:
            hours.append(current)
            current += timedelta(hours=1)
        operating_day += timedelta(days=1)
    return tuple(hours)


def _parse_utc_timestamp(value: str, *, row_number: int, column: str) -> datetime:
    raw = value.strip()
    if not raw:
        raise ImportValidationError(f"row {row_number}: {column} is missing")
    normalized = raw[:-1] + "+00:00" if raw.endswith(("Z", "z")) else raw
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ImportValidationError(
            f"row {row_number}: {column} is not an ISO-8601 timestamp"
        ) from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        raise ImportValidationError(f"row {row_number}: {column} must be explicitly UTC")
    if parsed.minute or parsed.second or parsed.microsecond:
        raise ImportValidationError(f"row {row_number}: {column} must align to a UTC hour")
    return parsed.astimezone(UTC)


def _read_archive(path: str | Path) -> tuple[bytes, str, bytes]:
    archive_path = Path(path)
    try:
        archive_bytes = archive_path.read_bytes()
    except OSError as exc:
        raise ImportValidationError(f"cannot read ZIP input {archive_path}: {exc}") from exc
    if not archive_bytes:
        raise ImportValidationError(f"ZIP input is empty: {archive_path}")
    if len(archive_bytes) > MAX_ARCHIVE_BYTES:
        raise ImportValidationError("ZIP input exceeds the 64 MiB limit")

    try:
        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
            csv_members = [
                member for member in archive.infolist()
                if not member.is_dir() and member.filename.lower().endswith(".csv")
            ]
            if len(csv_members) != 1:
                raise ImportValidationError(
                    f"{archive_path.name} must contain exactly one CSV member; found {len(csv_members)}"
                )
            member = csv_members[0]
            if member.flag_bits & 0x1:
                raise ImportValidationError("encrypted ZIP members are not supported")
            if member.file_size > MAX_CSV_BYTES:
                raise ImportValidationError("CSV member exceeds the 256 MiB limit")
            csv_bytes = archive.read(member)
    except zipfile.BadZipFile as exc:
        raise ImportValidationError(f"input is not a valid ZIP archive: {archive_path}") from exc
    except RuntimeError as exc:
        raise ImportValidationError(f"cannot read CSV member in {archive_path}: {exc}") from exc
    return archive_bytes, member.filename, csv_bytes


def _parse_series_csv(
    csv_bytes: bytes,
    *,
    role: Role,
    expected_hours: tuple[datetime, ...],
) -> tuple[dict[datetime, Decimal], int]:
    try:
        text = csv_bytes.decode("utf-8-sig", errors="strict")
    except UnicodeDecodeError as exc:
        raise ImportValidationError("CSV member must be UTF-8 encoded") from exc

    reader = csv.DictReader(io.StringIO(text, newline=""))
    if reader.fieldnames is None:
        raise ImportValidationError("CSV member is missing its header row")
    columns = [name.strip().upper() if name is not None else "" for name in reader.fieldnames]
    if len(columns) != len(set(columns)):
        raise ImportValidationError("CSV header contains duplicate column names")
    missing_columns = REQUIRED_COLUMNS - set(columns)
    if missing_columns:
        raise ImportValidationError(
            "CSV is missing required column(s): " + ", ".join(sorted(missing_columns))
        )
    reader.fieldnames = columns

    values: dict[datetime, Decimal] = {}
    for row_number, row in enumerate(reader, start=2):
        if None in row:
            raise ImportValidationError(f"row {row_number}: has more values than the CSV header")
        if any(value is None for value in row.values()):
            raise ImportValidationError(f"row {row_number}: is missing a CSV field")

        # OASIS ZIPs can include many TAC areas. Only the explicitly selected
        # CA ISO-TAC series contributes to this system-level replay.
        if row["TAC_AREA_NAME"].strip() != TAC_AREA:
            continue
        if row["XML_DATA_ITEM"].strip().upper() != DATA_ITEMS[role]:
            continue
        if row["MARKET_RUN_ID"].strip().upper() != role:
            raise ImportValidationError(f"row {row_number}: expected MARKET_RUN_ID={role}")

        interval_start = _parse_utc_timestamp(
            row["INTERVALSTARTTIME_GMT"],
            row_number=row_number,
            column="INTERVALSTARTTIME_GMT",
        )
        interval_end = _parse_utc_timestamp(
            row["INTERVALENDTIME_GMT"],
            row_number=row_number,
            column="INTERVALENDTIME_GMT",
        )
        if interval_end != interval_start + timedelta(hours=1):
            raise ImportValidationError(f"row {row_number}: interval must be exactly one UTC hour")

        opr_dt = row["OPR_DT"].strip()
        try:
            operating_day = date.fromisoformat(opr_dt)
        except ValueError as exc:
            raise ImportValidationError(f"row {row_number}: OPR_DT must use YYYY-MM-DD") from exc
        if operating_day.isoformat() != opr_dt:
            raise ImportValidationError(f"row {row_number}: OPR_DT must use YYYY-MM-DD")
        if operating_day != interval_start.astimezone(PACIFIC).date():
            raise ImportValidationError(
                f"row {row_number}: OPR_DT does not match the Pacific date of the UTC interval"
            )

        try:
            mw = Decimal(row["MW"].strip())
        except (InvalidOperation, AttributeError) as exc:
            raise ImportValidationError(f"row {row_number}: MW must be numeric") from exc
        if not mw.is_finite() or mw <= 0:
            raise ImportValidationError(f"row {row_number}: MW must be finite and positive")
        if interval_start in values:
            raise ImportValidationError(
                f"row {row_number}: duplicate UTC interval start {interval_start.isoformat()}"
            )
        values[interval_start] = mw

    if not values:
        raise ImportValidationError(f"{role} CSV has no CA ISO-TAC data rows")
    expected = set(expected_hours)
    present = set(values)
    unexpected = sorted(present - expected)
    missing = sorted(expected - present)
    if unexpected:
        raise ImportValidationError(
            f"{role} CSV contains interval outside requested range: {unexpected[0].isoformat()}"
        )
    if missing:
        raise ImportValidationError(
            f"{role} CSV is missing {len(missing)} expected UTC hour(s); "
            f"first missing: {missing[0].isoformat()}"
        )
    return values, len(values)


def read_series_zip(
    path: str | Path,
    role: Role,
    start_date: str | date,
    end_date: str | date,
) -> SeriesData:
    """Read one local CAISO SLD_FCST ZIP for inclusive Pacific operating dates."""
    if role not in DATA_ITEMS:
        raise ImportValidationError("role must be 'DAM' or 'ACTUAL'")
    start = _operating_date(start_date, "start_date")
    end = _operating_date(end_date, "end_date")
    expected = expected_utc_hours(start, end)
    archive_bytes, member_name, csv_bytes = _read_archive(path)
    values, row_count = _parse_series_csv(csv_bytes, role=role, expected_hours=expected)
    source = SourceDigest(
        role=role,
        filename=Path(path).name,
        zip_sha256=hashlib.sha256(archive_bytes).hexdigest(),
        csv_member=member_name,
        csv_sha256=hashlib.sha256(csv_bytes).hexdigest(),
        row_count=row_count,
    )
    return SeriesData(role, start, end, values, source)


def pair_series(forecast: SeriesData, actual: SeriesData) -> list[PairedHour]:
    """Pair DAM and ACTUAL records on their UTC hour-start instants."""
    if forecast.role != "DAM" or actual.role != "ACTUAL":
        raise ImportValidationError("pair_series requires a DAM forecast and ACTUAL series")
    if (forecast.start_date, forecast.end_date) != (actual.start_date, actual.end_date):
        raise ImportValidationError("forecast and actual date ranges do not match")
    if set(forecast.values) != set(actual.values):
        raise ImportValidationError("forecast and actual UTC intervals do not match")
    expected = set(expected_utc_hours(forecast.start_date, forecast.end_date))
    present = set(forecast.values)
    unexpected = sorted(present - expected)
    missing = sorted(expected - present)
    if unexpected:
        raise ImportValidationError(
            f"paired series contains interval outside requested range: {unexpected[0].isoformat()}"
        )
    if missing:
        raise ImportValidationError(
            f"paired series is incomplete: missing {len(missing)} expected UTC hour(s); "
            f"first missing: {missing[0].isoformat()}"
        )
    return [
        PairedHour(hour, forecast.values[hour], actual.values[hour])
        for hour in sorted(forecast.values)
    ]


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as output:
            temporary = output.name
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    except OSError:
        if temporary is not None:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
        raise


def write_pair(
    paired: list[PairedHour],
    forecast: SeriesData,
    actual: SeriesData,
    output_path: str | Path,
    manifest_path: str | Path | None = None,
) -> Path:
    """Write paired CSV plus a JSON sidecar containing SHA-256 source hashes."""
    output = Path(output_path)
    manifest = Path(manifest_path) if manifest_path else output.with_suffix(output.suffix + ".manifest.json")
    if output.resolve() == manifest.resolve():
        raise ImportValidationError("CSV output and manifest paths must be different")
    if not paired:
        raise ImportValidationError("cannot write an empty paired dataset")

    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["interval_start_utc", "forecast_mw", "actual_mw", "error_mw"])
    for row in paired:
        writer.writerow([
            row.interval_start_utc.astimezone(UTC).isoformat().replace("+00:00", "Z"),
            format(row.forecast_mw, "f"),
            format(row.actual_mw, "f"),
            format(row.error_mw, "f"),
        ])
    csv_payload = stream.getvalue().encode("utf-8")
    manifest_data = {
        "schema_version": 1,
        "pairing_key": "interval_start_utc",
        "tac_area_name": TAC_AREA,
        "operating_timezone": "America/Los_Angeles",
        "start_date": forecast.start_date.isoformat(),
        "end_date": forecast.end_date.isoformat(),
        "paired_row_count": len(paired),
        "paired_csv_sha256": hashlib.sha256(csv_payload).hexdigest(),
        "sources": {
            "forecast": asdict(forecast.source),
            "actual": asdict(actual.source),
        },
    }
    manifest_payload = (json.dumps(manifest_data, indent=2, sort_keys=True) + "\n").encode("utf-8")
    try:
        _atomic_write(output, csv_payload)
        _atomic_write(manifest, manifest_payload)
    except OSError as exc:
        raise ImportValidationError(f"cannot write output: {exc}") from exc
    return manifest
