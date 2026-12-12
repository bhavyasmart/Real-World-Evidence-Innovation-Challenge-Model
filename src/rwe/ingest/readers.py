"""Read (almost) any file into DataFrames. Everything is read as text; typing happens in validate."""
from __future__ import annotations
import csv, gzip, json, re, sqlite3, tempfile, zipfile, logging
from pathlib import Path
import pandas as pd

log = logging.getLogger(__name__)
NA_TOKENS = ["", "NA", "N/A", "n/a", "NULL", "null", "None", "none", "nan", "NaN", "."]
FORMATS = {
    ".csv": "delimited", ".tsv": "delimited", ".txt": "delimited", ".tab": "delimited", ".psv": "delimited",
    ".parquet": "parquet", ".pq": "parquet", ".feather": "feather",
    ".json": "json", ".jsonl": "jsonl", ".ndjson": "jsonl",
    ".xlsx": "excel", ".xlsm": "excel", ".xls": "excel",
    ".sqlite": "sqlite", ".sqlite3": "sqlite", ".db": "sqlite",
    ".zip": "zip", ".sas7bdat": "sas", ".xpt": "sas", ".dta": "stata",
}


def _clean_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [re.sub(r"\s+", "_", str(c).strip().lower()) for c in df.columns]
    return df


def _ext(p: Path) -> str:
    suf = [s.lower() for s in p.suffixes]
    if suf and suf[-1] == ".gz":
        suf = suf[:-1]
    return suf[-1] if suf else ""


def detect_format(path) -> str:
    p = Path(path)
    if p.is_dir():
        return "directory"
    fmt = FORMATS.get(_ext(p))
    if fmt:
        return fmt
    head = p.open("rb").read(16)
    if head.startswith(b"PAR1"):
        return "parquet"
    if head.startswith(b"PK"):
        return "zip"
    if head.startswith(b"SQLite format 3"):
        return "sqlite"
    return "delimited"


def _table_name(p: Path) -> str:
    name = p.name.lower()
    for s in sorted(p.suffixes, key=len, reverse=True):
        name = name.replace(s.lower(), "")
    name = re.sub(r"[\s\-]+", "_", name)
    return re.sub(r"(_|-)?(part)?[_-]?\d{2,}$", "", name)   # measurement_0001 -> measurement


def _read_delimited(p: Path) -> pd.DataFrame:
    opener = gzip.open if p.suffix.lower() == ".gz" else open
    with opener(p, "rt", encoding="utf-8-sig", errors="replace") as f:
        sample = f.read(65536)
    try:
        delim = csv.Sniffer().sniff(sample.split("\n", 30)[0] + "\n" + "\n".join(sample.split("\n")[1:30]),
                                    delimiters=",;\t|").delimiter
    except csv.Error:
        delim = "\t" if _ext(p) in (".tsv", ".tab") else ","
    return pd.read_csv(p, sep=delim, dtype=str, na_values=NA_TOKENS, keep_default_na=False,
                       low_memory=False, encoding="utf-8-sig", encoding_errors="replace")


def _fhir_frames(resources: list[dict]) -> dict[str, pd.DataFrame]:
    by_type: dict[str, list] = {}
    for r in resources:
        if isinstance(r, dict) and "resourceType" in r:
            if r["resourceType"] == "Bundle":
                inner = [e.get("resource") for e in r.get("entry", []) if e.get("resource")]
                for k, v in _fhir_frames(inner).items():
                    by_type.setdefault(k, []).extend(v["resource"].tolist())
            else:
                by_type.setdefault("fhir:" + r["resourceType"], []).append(r)
    return {k: pd.DataFrame({"resource": v}) for k, v in by_type.items()}


def _read_json(p: Path) -> dict[str, pd.DataFrame]:
    opener = gzip.open if p.suffix.lower() == ".gz" else open
    with opener(p, "rt", encoding="utf-8-sig") as f:
        obj = json.load(f)
    if isinstance(obj, dict) and "resourceType" in obj:
        return _fhir_frames([obj])
    if isinstance(obj, list) and obj and isinstance(obj[0], dict) and "resourceType" in obj[0]:
        return _fhir_frames(obj)
    if isinstance(obj, dict) and obj and all(isinstance(v, list) for v in obj.values()):
        return {k.lower(): pd.json_normalize(v) if v else pd.DataFrame()
                for k, v in obj.items()}                    # {"person": [...], "measurement": [...]}
    return {_table_name(p): pd.json_normalize(obj if isinstance(obj, list) else [obj])}


def _read_jsonl(p: Path) -> dict[str, pd.DataFrame]:
    opener = gzip.open if p.suffix.lower() == ".gz" else open
    rows = []
    with opener(p, "rt", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if rows and isinstance(rows[0], dict) and "resourceType" in rows[0]:
        return _fhir_frames(rows)
    return {_table_name(p): pd.json_normalize(rows)}


def _read_sqlite(p: Path) -> dict[str, pd.DataFrame]:
    con = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
    try:
        names = [r[0] for r in con.execute("select name from sqlite_master where type in ('table','view')")]
        return {n.lower(): pd.read_sql_query(f'select * from "{n}"', con).astype(object) for n in names}
    finally:
        con.close()


def _read_zip(p: Path) -> dict[str, pd.DataFrame]:
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(p) as z:
        root = Path(tmp).resolve()
        for m in z.namelist():                                  # guard against path traversal
            if not (root / m).resolve().is_relative_to(root):
                raise ValueError(f"Unsafe path in zip: {m}")
        z.extractall(tmp)
        return _read_dir(Path(tmp))


def read_file(p: Path) -> dict[str, pd.DataFrame]:
    fmt = detect_format(p)
    if fmt == "delimited":
        return {_table_name(p): _read_delimited(p)}
    if fmt == "parquet":
        return {_table_name(p): pd.read_parquet(p)}
    if fmt == "feather":
        return {_table_name(p): pd.read_feather(p)}
    if fmt == "json":
        return _read_json(p)
    if fmt == "jsonl":
        return _read_jsonl(p)
    if fmt == "excel":
        sheets = pd.read_excel(p, sheet_name=None, dtype=str, na_values=NA_TOKENS, keep_default_na=False)
        return {re.sub(r"\s+", "_", k.strip().lower()): v for k, v in sheets.items()}
    if fmt == "sqlite":
        return _read_sqlite(p)
    if fmt == "zip":
        return _read_zip(p)
    if fmt == "sas":
        return {_table_name(p): pd.read_sas(p)}
    if fmt == "stata":
        return {_table_name(p): pd.read_stata(p)}
    raise ValueError(f"Unsupported format: {p}")


def _read_dir(d: Path) -> dict[str, pd.DataFrame]:
    out: dict[str, list[pd.DataFrame]] = {}
    for f in sorted(d.rglob("*")):
        if not f.is_file() or f.name.startswith((".", "~$")) or "__MACOSX" in f.parts:
            continue
        try:
            for name, df in read_file(f).items():
                out.setdefault(name, []).append(df)
        except Exception as e:                                   # one bad file should not sink the site
            log.warning("Skipping %s: %s", f, e)
    return {k: pd.concat(v, ignore_index=True) if len(v) > 1 else v[0] for k, v in out.items()}


def read_any(path) -> dict[str, pd.DataFrame]:
    """Return {logical_table_name: DataFrame}; FHIR resources come back as 'fhir:<ResourceType>'."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    frames = _read_dir(p) if p.is_dir() else read_file(p)
    return {k: (_clean_cols(v) if not k.startswith("fhir:") else v) for k, v in frames.items()}


def formats_inside(path) -> list[str]:
    """Formats of the files in a source (a folder reports its members, not just 'directory')."""
    p = Path(path)
    if not p.is_dir():
        return [detect_format(p)]
    return sorted({detect_format(f) for f in p.rglob("*") if f.is_file() and not f.name.startswith(".")})
