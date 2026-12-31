"""Read one CSV and keep its original record numbers."""

import csv
import hashlib
import re
import tempfile
from pathlib import Path

import pandas as pd

from . import settings
from .prompts import ask


def detect_encoding(raw):
    """Return the encoding and, when it is an assumption, a few words to check by eye."""
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return "utf-16", []
    try:
        raw.decode("utf-8-sig")
        return "utf-8-sig", []
    except UnicodeDecodeError:
        text = raw.decode("utf-8", errors="replace")
    broken = text.count("\ufffd")
    if sum(ord(c) > 127 for c in text) - broken > broken:
        raise ValueError("The file is UTF-8 with damaged characters. Export it again as CSV UTF-8.")
    # Older Excel exports use the Windows encoding.
    for name in ("cp1252", "latin-1"):
        try:
            text = raw.decode(name)
            break
        except UnicodeDecodeError:
            continue
    words = re.findall(r"[^\s,;|\"]*[^\x00-\x7f][^\s,;|\"]*", text)
    return name, list(dict.fromkeys(words))[:5]


def read_csv(path, encoding=None, separator=None, missing_tokens=None):
    path = Path(path).expanduser()
    if not path.is_file() or path.suffix.lower() != ".csv":
        raise ValueError("Choose a readable .csv file with a header.")
    raw = path.read_bytes()
    file_hash = hashlib.sha256(raw).hexdigest()
    encoding = encoding or settings.CSV_ENCODING
    check_words = []
    if not encoding:
        encoding, check_words = detect_encoding(raw)
    del raw
    sep = separator or settings.CSV_SEPARATOR
    markers = settings.MISSING_TOKENS if missing_tokens is None else missing_tokens
    missing = ({markers} if isinstance(markers, str) else set(markers)) | {"", *settings.DEFAULT_MISSING}
    if not all(isinstance(v, str) for v in missing):
        raise ValueError("Set missing-value markers as text.")
    missing = {v.strip().casefold() for v in missing}
    marked = {}
    with path.open("r", encoding=encoding, newline="") as stream:
        sample = stream.read(65536)
        if not sample.strip() or "\x00" in sample:
            raise ValueError("Empty file or incompatible encoding. Check CSV_ENCODING in settings.py.")
        if not sep:
            try:
                sep = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
            except csv.Error:
                # A header can still be clear when the last sampled record is incomplete.
                header = next((x for x in sample.splitlines() if x.strip()), "")
                sep = max(",;\t|", key=lambda x: len(next(csv.reader([header], delimiter=x))))
        stream.seek(0)
        if len(sep) != 1:
            raise ValueError("CSV_SEPARATOR must contain a single character.")
        reader = csv.reader(stream, delimiter=sep, strict=True)
        header = next((row for row in reader if row), [])
        names = [x.strip() for x in header]
        if len(names) < 2:
            raise ValueError("At least two columns are required. Verify CSV_SEPARATOR in settings.py.")
        if any(not x or not x.isprintable() for x in names) or len(names) != len(set(names)):
            raise ValueError("Every heading must be printable, unique and nonblank after trimming.")
        rows = []
        for row in reader:
            if not row:
                continue
            if len(rows) >= settings.MAX_ROWS:
                raise ValueError(f"File exceeds the {settings.MAX_ROWS:,} data-row limit.")
            if len(row) != len(names) or any("\x00" in s for s in row):
                raise ValueError(
                    f"Invalid CSV record ending at line {reader.line_num}. Check separator, quotes or field count."
                )
            values = [x.strip() for x in row]
            for i, x in enumerate(values):
                if x.casefold() in missing:
                    if x:
                        seen = marked.setdefault(names[i], {})
                        seen[x] = seen.get(x, 0) + 1
                    values[i] = None
            rows.append(values)
    if len(rows) < 2:
        raise ValueError("At least two data rows are required.")
    frame = pd.DataFrame(rows, columns=names, dtype="string")
    frame.index.name = None
    frame.attrs["source"] = {
        "file": path.name,
        "rows": len(frame),
        "columns": len(names),
        "sha256": file_hash,
        "encoding": encoding,
        "encoding_check": check_words,
        "separator": sep,
        "missing_tokens": sorted(missing),
        "markers_read_as_missing": marked,
        "day_first": settings.DAY_FIRST,
        "record_index": "Zero-based input records excluding header and blank lines",
    }
    return frame


def colab_upload():
    try:
        from google.colab import files
    except ImportError as exc:
        raise ValueError(
            "Outside Colab, enter the path of your CSV in the current Python environment."
        ) from exc
    uploaded = files.upload()
    if len(uploaded) != 1:
        raise ValueError("Select exactly one CSV or type :q to cancel.")
    name, contents = next(iter(uploaded.items()))
    if not name.lower().endswith(".csv"):
        raise ValueError("Select a CSV file.")
    # Read the selected bytes even if an older upload has the same filename.
    with tempfile.TemporaryDirectory() as tmp:
        selected = Path(tmp) / Path(name).name
        selected.write_bytes(contents)
        return read_csv(selected)


def load_user_data():
    while True:
        path = ask("CSV path • press Enter for the Colab file picker")
        try:
            data = read_csv(path.strip('"')) if path else colab_upload()
            print(
                f"Loaded {data.attrs['source']['file']} • {len(data):,} rows × {len(data.columns)} columns"
            )
            if data.attrs["source"]["encoding_check"]:
                print("  Not saved as UTF-8, so read as", data.attrs["source"]["encoding"], "• check these words",
                      data.attrs["source"]["encoding_check"], "• if they look wrong, set CSV_ENCODING in settings.py")
            for name, seen in data.attrs["source"]["markers_read_as_missing"].items():
                print("  Read as missing in", name, seen)
            return data
        except (ValueError, OSError, csv.Error, LookupError) as exc:
            print("CSV could not be loaded.", exc, "Retry or type :q.")
