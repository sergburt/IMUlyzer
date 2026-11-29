"""Correction-mode-neutral chronology for saved tracking choices."""

from datetime import UTC, datetime


def revision_time(value):
    try:
        stamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return stamp.replace(tzinfo=UTC) if stamp.tzinfo is None else stamp.astimezone(UTC)
    except (ValueError, TypeError):
        return datetime.min.replace(tzinfo=UTC)


def revision_sort_key(row):
    return revision_time(row.get("created_utc") or row.get("indexed_utc")), row.get("dataset_sha256", "")


def revision_date_label(row):
    value = row.get("created_utc")
    stamp = revision_time(value or row.get("indexed_utc"))
    if stamp == datetime.min.replace(tzinfo=UTC):
        return "Date unknown"
    return stamp.strftime("%Y-%m-%d %H:%M:%S UTC") + (" (indexed)" if not value else "")
