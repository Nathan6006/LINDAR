"""Value extractor for the headline registry (registry.py).  Pure function of an output directory.

SPEC GRAMMAR (one string = ONE number or string read from a result file):
    csv:FILE|FILTER|COLUMN[:AGG]   (FILTER may itself contain |: FILE is up to the first |, COLUMN after the last)
    json:FILE|dotted.path.with.keys.or.list.indices
  FILE    path relative to the results directory (csv, csv.gz, json)
  FILTER  '&'-separated terms  col=val | col!=val | col>=num | col<=num | col~substr ; '-' = no filter
          numbers compare numerically (|a-b|<1e-9), everything else as stripped strings
  COLUMN  column to read (suffix @num: parse the leading float of a formatted string like '+0.231 [+0.07,+0.38]');  AGG (optional) in {first, mean, median, min, max, sum, count, absmax}; default: the
          filter must select EXACTLY ONE row (an error is raised otherwise, so a filter that silently matches
          several rows cannot give a number that looks fine)
Missing file / no row / several rows -> raises ExtractError (reported as 'missing', never as a value).
"""
import os, re, json, math
import numpy as np, pandas as pd


class ExtractError(Exception):
    pass


_cache = {}


def _csv(path):
    if path not in _cache:
        if not os.path.exists(path):
            raise ExtractError(f"missing file {os.path.basename(path)}")
        _cache[path] = pd.read_csv(path, low_memory=False)
    return _cache[path]


def clear_cache():
    _cache.clear()


def _num(s):
    try:
        return float(s)
    except Exception:
        return None


def _apply(df, filt):
    if filt in ("", "-"):
        return df
    m = np.ones(len(df), bool)
    for term in filt.split("&"):
        mm = re.match(r"^([^<>=!~]+)(>=|<=|!=|~|=)(.*)$", term)
        if not mm:
            raise ExtractError(f"bad filter term {term!r}")
        col, op, val = mm.group(1), mm.group(2), mm.group(3)
        col = col.strip(); val = val.strip()
        if col not in df.columns:
            raise ExtractError(f"no column {col!r}")
        s = df[col]
        v = _num(val)
        if op in (">=", "<="):
            x = pd.to_numeric(s, errors="coerce")
            m &= (x >= v) if op == ">=" else (x <= v)
        elif op == "~":
            m &= s.astype(str).str.contains(val, regex=False, na=False)
        else:
            if v is not None and pd.api.types.is_numeric_dtype(s):
                eq = np.isclose(pd.to_numeric(s, errors="coerce"), v, rtol=0, atol=1e-9)
            else:
                eq = s.astype(str).str.strip().values == val
            m &= (~eq if op == "!=" else eq)
    return df[m]


def extract(spec, rdir):
    kind, rest = spec.split(":", 1)
    if kind == "json":
        f, path = rest.split("|", 1)
        p = os.path.join(rdir, f)
        if not os.path.exists(p):
            raise ExtractError(f"missing file {f}")
        o = json.load(open(p))
        for k in path.split("."):
            try:
                o = o[int(k)] if isinstance(o, list) else o[k]
            except (KeyError, IndexError, ValueError):
                raise ExtractError(f"json path {path!r} fails at {k!r} in {f}")
        return o
    if kind == "csv":
        f, rest2 = rest.split("|", 1)
        filt, col = rest2.rsplit("|", 1)
        agg = None; cast = None
        if col.endswith("@num"):
            col, cast = col[:-4], "num"
        if ":" in col and col.rsplit(":", 1)[1] in ("first", "mean", "median", "min", "max", "sum", "count", "absmax"):
            col, agg = col.rsplit(":", 1)
        df = _apply(_csv(os.path.join(rdir, f)), filt)
        if col not in df.columns:
            raise ExtractError(f"no column {col!r} in {f}")
        if agg is None:
            if len(df) != 1:
                raise ExtractError(f"filter {filt!r} selects {len(df)} rows in {f}")
            v = df[col].iloc[0]
        else:
            if len(df) == 0:
                raise ExtractError(f"filter {filt!r} selects 0 rows in {f}")
            x = df[col]
            if agg == "count":
                v = len(df)
            elif agg == "first":
                v = x.iloc[0]
            else:
                xn = pd.to_numeric(x, errors="coerce").dropna()
                v = {"mean": xn.mean, "median": xn.median, "min": xn.min, "max": xn.max, "sum": xn.sum,
                     "absmax": lambda: xn.abs().max()}[agg]()
        if cast == "num":
            import re
            mm = re.match(r"\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", str(v))
            if not mm:
                raise ExtractError(f"cannot parse a number from {v!r}")
            v = float(mm.group(1))
        if isinstance(v, (np.integer,)):
            v = int(v)
        if isinstance(v, (np.floating,)):
            v = float(v)
        return v
    raise ExtractError(f"unknown spec kind {kind!r}")


def extract_all(keys, rdir):
    """keys: dict label -> spec.  Returns dict label -> value | None, and dict label -> error text."""
    vals, errs = {}, {}
    for k, s in keys.items():
        try:
            vals[k] = extract(s, rdir)
        except ExtractError as e:
            vals[k] = None; errs[k] = str(e)
    return vals, errs
