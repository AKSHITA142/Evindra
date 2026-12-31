"""Checks that an uploaded file is a readable CSV. It never changes the file.

Looking for problems in the data itself is the pipeline's job, not this module's.
"""

import codecs
import csv
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import islice
from pathlib import Path


class BadCsv(Exception):
    """The message is shown to the user."""


@dataclass(frozen=True)
class CsvInfo:
    encoding: str
    delimiter: str
    columns: list[str]
    row_count: int


def inspect_csv(path: Path, max_rows: int) -> CsvInfo:
    encoding = find_encoding(path)
    delimiter = find_delimiter(path, encoding)
    try:
        rows = read_rows(path, encoding, delimiter)
        header = next(rows, None)
        if header is None:
            raise BadCsv("This file is empty.")
        if len(header) < 2:
            raise BadCsv("This file has only one column. At least two are needed.")

        count = 0
        for count, row in enumerate(rows, start=1):
            if len(row) != len(header):
                raise BadCsv(
                    f"Data row {count:,} has {len(row)} values, but there are "
                    f"{len(header)} column names. Fix that row and upload the file again."
                )
            if count > max_rows:
                raise BadCsv(f"This file has more than {max_rows:,} rows, which is the limit.")
    except csv.Error:
        raise BadCsv("This file can't be read as a CSV. Save it as CSV again and retry.") from None

    if count == 0:
        raise BadCsv("This file has column names but no rows of data.")
    if count == 1:
        raise BadCsv("This file has only one row of data. At least two are needed.")
    return CsvInfo(encoding, delimiter, name_columns(header), count)


def read_preview(path: Path, encoding: str, delimiter: str, limit: int) -> list[list[str]]:
    return list(islice(read_rows(path, encoding, delimiter), 1, limit + 1))


def read_rows(path: Path, encoding: str, delimiter: str) -> Iterator[list[str]]:
    with path.open(encoding=encoding, newline="") as file:
        # Blank lines come back as empty lists.
        yield from (row for row in csv.reader(file, delimiter=delimiter, strict=True) if row)


def find_encoding(path: Path) -> str:
    with path.open("rb") as file:
        start = file.read(4096)
    if start.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        candidates = ["utf-16"]
    elif b"\0" in start:  # Excel files, images and other files that aren't text
        raise BadCsv("This isn't a CSV file. If it is an Excel file, save it as CSV first.")
    else:
        # Every byte is valid in latin-1, so the search always ends there.
        candidates = ["utf-8-sig", "cp1252", "latin-1"]

    for encoding in candidates:
        try:
            with path.open(encoding=encoding, newline="") as file:
                while file.read(1 << 20):
                    pass
            return encoding
        except UnicodeError:
            continue
    raise BadCsv("The text in this file can't be read. Save it as CSV UTF-8 and retry.")


def find_delimiter(path: Path, encoding: str) -> str:
    """The separator that gives the header the most columns."""

    def width(delimiter: str) -> int:
        try:
            return len(next(read_rows(path, encoding, delimiter), []))
        except csv.Error:
            return 0

    return max([",", ";", "\t", "|"], key=width)


def name_columns(header: list[str]) -> list[str]:
    """Every column gets a name of its own, without spaces around it. Blank and repeated ones like in pandas."""
    header = ["".join(c if c.isprintable() else " " for c in name).strip() for name in header]
    names: list[str] = []
    taken = set(header)
    for index, name in enumerate(header):
        base = name or f"Unnamed: {index}"
        unique, copy = base, 0
        while unique in names or (copy and unique in taken):
            copy += 1
            unique = f"{base}.{copy}"
        names.append(unique)
    return names
