"""
shm_loader.py - dataset loaders for the SHM EDA pipeline
=========================================================

The EDA notebook never reads raw files itself. It asks a *loader* for data, and the loader
hands back the **standard data contract** below. To support a new dataset you write (or
configure) a loader; the notebook is not edited.

STANDARD DATA CONTRACT (what every loader must return)
------------------------------------------------------
Per zone (= one sensor / one measurement location), keyed by zone name:aaa

    data[zone]  pandas.DataFrame with exactly these columns
        t_ms   int64    UTC epoch milliseconds, strictly increasing, unique
        x      float32  axis 1, physical units (see unit_label)
        y      float32  axis 2
        z      float32  axis 3 (vertical)
        t_s    float64  t_ms / 1000.0 (UTC epoch seconds)
      - no NaN / inf, sorted by time, duplicates removed
      - real gaps stay gaps (nothing is interpolated or stitched)
    meta[zone]  dict with the keys listed in META_KEYS (QC bookkeeping + fs_nominal)

Dataset-level attributes, available on the loader and on the LoadResult:
    zones (ordered bottom -> top), axes, unit_label, local_tz

Everything dataset-specific (file layout, dataset paths, time format, calibration, zone
naming) lives in the loader. The standardisation (sorting, de-duplication, calibration,
window crop, dtype, validation) is done once in BaseLoader, so every loader produces
identical output and the pipeline can rely on it.

Python 3.9 compatible.
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

STANDARD_AXES = ("x", "y", "z")
STANDARD_COLUMNS = ["t_ms", "x", "y", "z", "t_s"]

# keys every meta[zone] dict contains (the QC section reads these)
META_KEYS = [
    "rows_raw", "rows_nan_dropped", "rows_outside_window", "dup_timestamps_removed",
    "non_monotonic_steps", "ts_unit_fix", "ts_unique_ratio", "clock_source", "clock_rebuilt",
    "ts_vs_iso_bad_frac", "seq_missing", "seq_resets", "nodes", "fs_nominal", "n_sources",
    "unit_label",
]

_TIME_FACTORS = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9}


# ----------------------------------------------------------------------------------------
# generic helpers
# ----------------------------------------------------------------------------------------
def natural_key(name: str):
    """Sort 'SF08' < 'SF20' < 'SF30' by the number in the name; names without digits go last."""
    m = re.search(r"\d+", str(name))
    return (0, int(m.group()), str(name)) if m else (1, 0, str(name))


def _h5():
    try:
        import h5py
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "H5Loader needs h5py. Install it first, e.g.:\n"
            "    pip install h5py\n(or conda install h5py), then restart the kernel."
        ) from e
    return h5py


def _py(v):
    """h5py attribute / scalar -> plain python (bytes -> str, numpy scalar -> float/int)."""
    if isinstance(v, (bytes, bytearray)):
        return bytes(v).decode("utf-8", errors="replace")
    if isinstance(v, np.ndarray):
        if v.size == 1:
            return _py(v.reshape(-1)[0])
        return v
    if isinstance(v, np.generic):
        return _py(v.item())
    return v


def _as_str_array(raw) -> np.ndarray:
    a = np.asarray(raw).reshape(-1)
    out = np.empty(len(a), dtype=object)
    for i, v in enumerate(a):
        out[i] = v.decode("utf-8", errors="replace") if isinstance(v, (bytes, bytearray)) else str(v)
    return out


# ----------------------------------------------------------------------------------------
# contract objects
# ----------------------------------------------------------------------------------------
@dataclass
class RawZone:
    """What a loader's read_zone() returns - before standardisation.

    t_s     float64 UTC epoch seconds (any order, may contain duplicates / NaN)
    values  {axis: 1-D array of raw sample values} (same length as t_s)
    scale   {axis: factor} multiplied onto the raw values (raw units -> physical units)
    """
    t_s: np.ndarray
    values: Dict[str, np.ndarray]
    fs_nominal: float
    scale: Dict[str, float] = field(default_factory=dict)
    clock_source: str = "unknown"
    clock_rebuilt: bool = False       # True if timestamps were reconstructed (e.g. from start + fs)
    ts_unit_fix: str = "none"
    n_sources: int = 1
    nodes: List[str] = field(default_factory=list)
    notes: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LoadResult:
    data: Dict[str, pd.DataFrame]
    meta: Dict[str, dict]
    chosen: Dict[str, str]
    load_log: pd.DataFrame
    files: pd.DataFrame
    zones: List[str]
    axes: List[str]
    unit_label: str
    local_tz: str


def validate_standard(df: pd.DataFrame, axes: Sequence[str] = STANDARD_AXES, min_rows: int = 100) -> List[str]:
    """Check a frame against the standard data contract. Returns a list of problems (empty = OK)."""
    problems: List[str] = []
    required = ["t_ms", *axes, "t_s"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        return [f"missing columns {missing}"]
    if len(df) < min_rows:
        problems.append(f"only {len(df)} rows (< {min_rows})")
        return problems
    if df["t_ms"].dtype != np.int64:
        problems.append(f"t_ms dtype is {df['t_ms'].dtype}, expected int64")
    for a in list(axes):
        if not np.issubdtype(df[a].dtype, np.floating):
            problems.append(f"{a} dtype is {df[a].dtype}, expected float")
    if df[["t_ms", "t_s", *axes]].isna().any().any():
        problems.append("NaN values present")
    elif not np.isfinite(df[list(axes)].to_numpy(dtype=float)).all():
        problems.append("non-finite sample values present")
    t = df["t_ms"].to_numpy()
    if (np.diff(t) <= 0).any():
        problems.append("t_ms is not strictly increasing")
    if not np.allclose(df["t_s"].to_numpy(), t / 1000.0, rtol=0, atol=1e-6):
        problems.append("t_s != t_ms / 1000")
    if not (1.0e11 < t[0] < 4.2e12):
        problems.append(
            f"t_ms starts at {t[0]} which is not a plausible UTC epoch in ms (looks like relative time). "
            "Give the loader an absolute start time (start_time_utc / start_attr) or fix time_unit."
        )
    return problems


# ----------------------------------------------------------------------------------------
# base loader: everything shared; subclasses only implement discover() and read_zone()
# ----------------------------------------------------------------------------------------
class BaseLoader:
    """Subclass and implement:

        discover()        -> DataFrame describing what was found; must fill self._sources
        read_zone(zone, window_epoch) -> RawZone   (window_epoch = (t0, t1) UTC seconds or None)

    The base class does the rest (standardisation, validation, logging)."""

    name = "base"

    def __init__(self, *, unit_label: str = "counts", local_tz: str = "UTC",
                 analysis_window_local: Optional[Tuple[str, str]] = None,
                 zone_order: Optional[Sequence[str]] = None,
                 axes: Sequence[str] = STANDARD_AXES,
                 max_samples_per_zone: int = 60_000_000, min_rows: int = 100):
        self.unit_label = unit_label
        self.local_tz = local_tz
        self.analysis_window_local = analysis_window_local
        self._zone_order_arg = list(zone_order) if zone_order else None
        self.axes = list(axes)
        self.max_samples_per_zone = int(max_samples_per_zone)
        self.min_rows = int(min_rows)
        self._sources: Optional[Dict[str, list]] = None
        self.files: Optional[pd.DataFrame] = None

    # ---- to implement ----
    def discover(self) -> pd.DataFrame:  # pragma: no cover
        raise NotImplementedError

    def read_zone(self, zone: str, window: Optional[Tuple[float, float]]) -> RawZone:  # pragma: no cover
        raise NotImplementedError

    # ---- shared ----
    @property
    def zone_order(self) -> List[str]:
        if self._sources is None:
            self.discover()
        if self._zone_order_arg:
            return list(self._zone_order_arg)
        return sorted(self._sources.keys(), key=natural_key)

    def window_epoch(self) -> Optional[Tuple[float, float]]:
        if not self.analysis_window_local:
            return None
        w0 = pd.Timestamp(self.analysis_window_local[0], tz=self.local_tz).timestamp()
        w1 = pd.Timestamp(self.analysis_window_local[1], tz=self.local_tz).timestamp()
        return (w0, w1)

    def _standardize(self, zone: str, raw: RawZone, window) -> Tuple[pd.DataFrame, dict]:
        t = np.asarray(raw.t_s, dtype=np.float64).reshape(-1)
        vals = {}
        for a in self.axes:
            if a not in raw.values:
                raise ValueError(f"loader returned no data for axis '{a}'")
            v = np.asarray(raw.values[a]).reshape(-1)
            if v.shape != t.shape:
                raise ValueError(f"axis '{a}' has {len(v)} samples but the time vector has {len(t)}")
            vals[a] = v
        rows_raw = len(t)

        ok = np.isfinite(t)
        for a in self.axes:
            ok &= np.isfinite(vals[a])
        n_bad = int((~ok).sum())
        if n_bad:
            t = t[ok]
            vals = {a: v[ok] for a, v in vals.items()}

        non_mono = int((np.diff(t) < 0).sum()) if len(t) > 1 else 0

        n_out = 0
        if window is not None:       # second line of defence: loaders may already have cropped
            m = (t >= window[0]) & (t <= window[1])
            n_out = int((~m).sum())
            if n_out:
                t = t[m]
                vals = {a: v[m] for a, v in vals.items()}

        if len(t) == 0:
            raise ValueError("no samples left after cleaning" + (" (check analysis_window_local)" if window else ""))
        if len(t) > self.max_samples_per_zone:
            raise MemoryError(
                f"{len(t):,} samples (> max_samples_per_zone = {self.max_samples_per_zone:,}). "
                "Narrow analysis_window_local or raise max_samples_per_zone if you have the RAM."
            )

        order = np.argsort(t, kind="stable")
        if non_mono:
            t = t[order]
            vals = {a: v[order] for a, v in vals.items()}
        t_ms = np.round(t * 1000.0).astype(np.int64)
        keep = np.ones(len(t_ms), dtype=bool)
        keep[1:] = np.diff(t_ms) > 0
        n_dup = int((~keep).sum())
        if n_dup:
            t_ms = t_ms[keep]
            vals = {a: v[keep] for a, v in vals.items()}

        cols = {"t_ms": t_ms}
        for a in self.axes:
            v = vals[a].astype(np.float32)
            s = float(raw.scale.get(a, 1.0))
            if s != 1.0:
                v = (v * np.float32(s)).astype(np.float32)
            cols[a] = v
        cols["t_s"] = t_ms / 1000.0
        df = pd.DataFrame(cols)[["t_ms", *self.axes, "t_s"]]

        meta = dict(
            rows_raw=rows_raw, rows_nan_dropped=n_bad, rows_outside_window=n_out,
            dup_timestamps_removed=n_dup, non_monotonic_steps=non_mono,
            ts_unit_fix=raw.ts_unit_fix, ts_unique_ratio=1.0,
            clock_source=raw.clock_source, clock_rebuilt=bool(raw.clock_rebuilt),
            ts_vs_iso_bad_frac=np.nan, seq_missing=0, seq_resets=0,
            nodes=list(raw.nodes) if raw.nodes else [zone],
            fs_nominal=float(raw.fs_nominal), n_sources=int(raw.n_sources),
            unit_label=self.unit_label,
        )
        if raw.fs_nominal > 500:
            meta["warning"] = (f"fs about {raw.fs_nominal:.0f} Hz: the contract stores time in whole milliseconds, "
                               "so samples closer than 1 ms are merged as duplicates")
        meta.update({k: v for k, v in raw.notes.items() if k not in meta})
        return df, meta

    def load_all(self, verbose: bool = True) -> LoadResult:
        if self._sources is None:
            self.discover()
        window = self.window_epoch()
        data, meta, chosen, log = {}, {}, {}, []
        for zone in self.zone_order:
            if zone not in self._sources or not self._sources[zone]:
                log.append(dict(zone=zone, file="-", status="NO FILE FOUND", detail="loader found no source for this zone"))
                continue
            try:
                raw = self.read_zone(zone, window)
                df, m = self._standardize(zone, raw, window)
                problems = validate_standard(df, self.axes, self.min_rows)
                if problems:
                    raise ValueError("; ".join(problems))
                data[zone], meta[zone] = df, m
                chosen[zone] = self.describe_zone(zone)
                log.append(dict(zone=zone, file=chosen[zone], status="OK",
                                detail=f"{len(df):,} rows, fs={m['fs_nominal']:.2f} Hz, clock={m['clock_source']}"))
            except Exception as e:  # noqa: BLE001 - reported in the load log, never silently swallowed
                log.append(dict(zone=zone, file="-", status="FAILED", detail=f"{type(e).__name__}: {e}"))
        zones = [z for z in self.zone_order if z in data]
        res = LoadResult(data=data, meta=meta, chosen=chosen, load_log=pd.DataFrame(log),
                         files=self.files if self.files is not None else pd.DataFrame(),
                         zones=zones, axes=list(self.axes), unit_label=self.unit_label, local_tz=self.local_tz)
        if verbose:
            print(f"[{self.name}] loaded {len(zones)} zone(s): {zones}")
        return res

    def describe_zone(self, zone: str) -> str:
        return f"{len(self._sources.get(zone, []))} source(s)"


# ----------------------------------------------------------------------------------------
# HDF5 loader
# ----------------------------------------------------------------------------------------
class H5Loader(BaseLoader):
    """Configurable HDF5 loader.

    Pick the options that describe how YOUR file(s) are laid out. Use inspect_h5(path) to look
    at the structure and suggest_h5_config(path) for a first guess.

    Where do zones come from?  (zone_from)
        "file"    one .h5 file per zone, zone name = file stem (several files with the same
                  name stem are treated as time-split parts of one zone)
        "folder"  zone = the first sub-folder under `path` (SF08/..../anything.h5)
        "group"   one (or more) files; each child group under `group_root` is a zone
        "single"  everything is one zone, called `single_zone_name`
      `zone_regex` filters / extracts the name (group 1 if it has one); non-matching names are skipped.

    Where are the samples?  (axes_layout)
        "separate"  one 1-D dataset per axis:   axis_paths={"x": "x", "y": "y", "z": "z"}
                    a value may be a list of candidate names; the first that exists is used
        "stacked"   one 2-D dataset:            data_path="acc", axis_index={"x": 0, "y": 1, "z": 2}
                    shape (N, 3) or (3, N) is detected automatically (orientation="auto")
      Paths are relative to the zone node (the file root, or the group), '/' allowed.

    How is time stored?
        time_path=None            no time dataset: t = start + i / fs   (needs start + fs)
        time_path="time"          a dataset (or time_index=k: column k of the stacked array)
        time_unit:  "s" | "ms" | "us" | "ns"        absolute UTC epoch
                    "iso"                           ISO-8601 strings (naive strings are read in `time_tz`)
                    "relative_s" | "relative_ms"    offset from a start time (needs start)
      start: start_time_utc="2015-05-30 00:00:00" (constant) or start_attr="start_time" (an attribute
             on the dataset, the zone node or the file root; number in `start_unit` or an ISO string)
      fs:    fs=100.0 or fs_attr="sampling_rate"

    Units: `scale` (float, or {axis: float}) or `scale_attr` multiplies raw values into physical units;
    `unit_label` is only used for labels.
    """

    name = "h5"

    def __init__(self, path, *, zone_from: str = "file", zone_regex: str = r"(.+)", zone_case: Optional[str] = "upper",
                 group_root: str = "/", single_zone_name: str = "ZONE1",
                 file_globs: Sequence[str] = ("*.h5", "*.hdf5", "*.hdf", "*.he5"), recursive: bool = True,
                 axes_layout: str = "separate", axis_paths: Optional[Dict[str, Any]] = None,
                 data_path: Optional[str] = None, axis_index: Optional[Dict[str, int]] = None,
                 orientation: str = "auto",
                 time_path: Optional[str] = None, time_index: Optional[int] = None,
                 time_unit: str = "s", time_tz: str = "UTC",
                 start_attr: Optional[str] = None, start_time_utc: Optional[str] = None, start_unit: str = "s",
                 fs: Optional[float] = None, fs_attr: Optional[str] = None,
                 scale: Any = 1.0, scale_attr: Optional[str] = None, **common):
        super().__init__(**common)
        self.path = Path(path)
        if zone_from not in ("file", "folder", "group", "single"):
            raise ValueError("zone_from must be 'file', 'folder', 'group' or 'single'")
        if axes_layout not in ("separate", "stacked"):
            raise ValueError("axes_layout must be 'separate' or 'stacked'")
        if time_unit not in ("s", "ms", "us", "ns", "iso", "relative_s", "relative_ms"):
            raise ValueError("time_unit must be s, ms, us, ns, iso, relative_s or relative_ms")
        if orientation not in ("auto", "cols", "rows"):
            raise ValueError("orientation must be 'auto', 'cols' (N,3) or 'rows' (3,N)")
        self.zone_from, self.zone_regex, self.zone_case = zone_from, zone_regex, zone_case
        self.group_root, self.single_zone_name = group_root, single_zone_name
        self.file_globs, self.recursive = tuple(file_globs), recursive
        self.axes_layout = axes_layout
        if axes_layout == "separate":
            axis_paths = axis_paths or {a: a for a in self.axes}
            self.axis_paths = {a: ([p] if isinstance(p, str) else list(p)) for a, p in axis_paths.items()}
            missing = [a for a in self.axes if a not in self.axis_paths]
            if missing:
                raise ValueError(f"axis_paths has no entry for {missing}")
        else:
            self.axis_paths = {}
        self.data_path = data_path or "data"
        self.axis_index = axis_index or {a: i for i, a in enumerate(self.axes)}
        self.orientation = orientation
        self.time_path, self.time_index = time_path, time_index
        self.time_unit, self.time_tz = time_unit, time_tz
        self.start_attr, self.start_time_utc, self.start_unit = start_attr, start_time_utc, start_unit
        self.fs, self.fs_attr = fs, fs_attr
        self.scale, self.scale_attr = scale, scale_attr

    # ---------------- discovery ----------------
    def _list_files(self) -> List[Path]:
        p = self.path
        if p.is_file():
            return [p]
        if not p.exists():
            raise FileNotFoundError(f"path does not exist: {p.resolve()}")
        found = set()
        for g in self.file_globs:
            found.update(x for x in (p.rglob(g) if self.recursive else p.glob(g)) if x.is_file())
        return sorted(found)

    def _zone_name(self, raw_name: str) -> Optional[str]:
        m = re.search(self.zone_regex, raw_name, flags=re.I)
        if m is None:
            return None
        name = m.group(1) if m.groups() else m.group(0)
        if self.zone_case == "upper":
            name = name.upper()
        elif self.zone_case == "lower":
            name = name.lower()
        return name

    def discover(self) -> pd.DataFrame:
        files = self._list_files()
        if not files:
            raise FileNotFoundError(f"no HDF5 files ({', '.join(self.file_globs)}) found under {self.path.resolve()}")
        sources: Dict[str, list] = defaultdict(list)
        root = self.path if self.path.is_dir() else self.path.parent
        for f in files:
            if self.zone_from == "group":
                h5py = _h5()
                with h5py.File(str(f), "r") as h:
                    base = h if self.group_root in ("", "/") else h[self.group_root]
                    for key in list(base.keys()):
                        try:
                            obj = base[key]
                        except Exception:  # broken soft/external link
                            continue
                        if not isinstance(obj, h5py.Group):
                            continue
                        zone = self._zone_name(key)
                        if zone is not None:
                            sources[zone].append((f, f"{self.group_root.rstrip('/')}/{key}"))
            else:
                if self.zone_from == "single":
                    zone = self.single_zone_name
                elif self.zone_from == "file":
                    zone = self._zone_name(f.stem)
                else:  # folder
                    rel = f.relative_to(root)
                    zone = self._zone_name(rel.parts[0]) if len(rel.parts) > 1 else None
                if zone is not None:
                    sources[zone].append((f, "/"))
        if not sources:
            raise FileNotFoundError(
                f"found {len(files)} HDF5 file(s) but no zone matched zone_from='{self.zone_from}', "
                f"zone_regex={self.zone_regex!r}. Check these two settings (inspect_h5() shows the structure)."
            )
        self._sources = {z: sorted(v, key=lambda s: (str(s[0]), s[1])) for z, v in sources.items()}
        rows = []
        for z in sorted(self._sources, key=natural_key):
            srcs = self._sources[z]
            fl = sorted({s[0] for s in srcs})
            rows.append(dict(
                zone=z, file=f"{len(fl)} file(s)" + (f", {len(srcs)} group(s)" if self.zone_from == "group" else ""),
                size_kb=round(sum(p.stat().st_size for p in fl) / 1024),
                modified=pd.Timestamp(max(p.stat().st_mtime for p in fl), unit="s"),
                path=fl[0].parent, reason="all files used (time-ordered)" if len(srcs) > 1 else "only candidate",
            ))
        self.files = pd.DataFrame(rows)
        return self.files

    def describe_zone(self, zone: str) -> str:
        srcs = self._sources.get(zone, [])
        return f"{len({s[0] for s in srcs})}f/{len(srcs)}src"

    # ---------------- reading ----------------
    @staticmethod
    def _find_dataset(node, candidates: Sequence[str], what: str):
        h5py = _h5()
        for c in candidates:
            try:
                obj = node[c]
            except KeyError:
                obj = None
            if obj is None and "/" not in c:        # case-insensitive fallback for single-level names
                for k in node.keys():
                    if k.lower() == c.lower():
                        obj = node[k]
                        break
            if obj is not None and isinstance(obj, h5py.Dataset):
                return obj
        raise KeyError(f"{what}: none of {list(candidates)} found as a dataset. Available here: {list(node.keys())}")

    @staticmethod
    def _attr(name: str, *objs):
        for o in objs:
            if o is not None and name in o.attrs:
                return _py(o.attrs[name])
        raise KeyError(f"attribute '{name}' not found on the dataset, the zone node or the file root")

    def _parse_start(self, v) -> float:
        if isinstance(v, str):
            ts = pd.Timestamp(v)
            if ts.tzinfo is None:
                ts = ts.tz_localize(self.time_tz)
            return float(ts.timestamp())
        return float(v) * _TIME_FACTORS[self.start_unit]

    def _resolve_start(self, *objs) -> float:
        if self.start_time_utc is not None:
            return self._parse_start(str(self.start_time_utc))
        if self.start_attr is not None:
            return self._parse_start(self._attr(self.start_attr, *objs))
        raise ValueError(
            "this time_unit/layout needs an absolute start time: set start_time_utc='YYYY-MM-DD HH:MM:SS' "
            "or start_attr='<attribute name>'"
        )

    def _resolve_fs(self, *objs) -> Optional[float]:
        if self.fs is not None:
            return float(self.fs)
        if self.fs_attr is not None:
            return float(self._attr(self.fs_attr, *objs))
        return None

    def _epoch_from_raw(self, raw, n: int, objs) -> Tuple[np.ndarray, str, bool, str]:
        """Returns (t_epoch_s float64, clock_source, clock_rebuilt, ts_unit_fix)."""
        unit = self.time_unit
        if raw is None:      # no time dataset -> uniform grid from start + fs
            fs = self._resolve_fs(*objs)
            if not fs or fs <= 0:
                raise ValueError("no time dataset and no sampling rate: set fs=... or fs_attr='...'")
            t0 = self._resolve_start(*objs)
            return t0 + np.arange(n, dtype=np.float64) / fs, f"h5 start+fs ({fs:g} Hz)", True, "none"
        if unit == "iso":
            s = _as_str_array(raw)
            idx = pd.DatetimeIndex(pd.to_datetime(pd.Series(s)))
            if idx.tz is None:
                idx = idx.tz_localize(self.time_tz, ambiguous="NaT", nonexistent="NaT")
            idx = idx.tz_convert("UTC")
            t = np.asarray((idx - pd.Timestamp("1970-01-01", tz="UTC")).total_seconds(), dtype=np.float64)
            return t, "h5 iso timestamps", False, "none"
        arr = np.asarray(raw).astype(np.float64).reshape(-1)
        if unit.startswith("relative"):
            fac = 1.0 if unit.endswith("_s") else 1e-3
            return self._resolve_start(*objs) + arr * fac, f"h5 {unit} + start", False, "none"
        t = arr * _TIME_FACTORS[unit]
        fix, med = "none", float(np.nanmedian(t)) if len(t) else 0.0
        steps = 0
        while med > 4.2e9 and steps < 3:        # declared unit is too small a unit: 1e9 s is 2001, 4.2e9 s is 2103
            t, med, steps = t / 1000.0, med / 1000.0, steps + 1
            fix = f"{unit} declared, values look {steps * 3} orders larger -> rescaled"
        return t, f"h5 epoch ({unit})", False, fix

    def _scale_for(self, ds_any, node, root) -> Dict[str, float]:
        if self.scale_attr:
            s = float(self._attr(self.scale_attr, ds_any, node, root))
            return {a: s for a in self.axes}
        if isinstance(self.scale, dict):
            return {a: float(self.scale.get(a, 1.0)) for a in self.axes}
        return {a: float(self.scale) for a in self.axes}

    def _read_source(self, f: Path, node_path: str, window):
        h5py = _h5()
        with h5py.File(str(f), "r") as h:
            node = h if node_path in ("", "/") else h[node_path]
            where = f"{f.name}:{node_path}"
            time_ds = None
            if self.axes_layout == "separate":
                dsets = {a: self._find_dataset(node, self.axis_paths[a], f"{where} axis '{a}'") for a in self.axes}
                n_by = {a: int(np.prod(d.shape)) for a, d in dsets.items()}
                if len(set(n_by.values())) != 1:
                    raise ValueError(f"{where}: axis datasets have different lengths {n_by}; "
                                     "separate per-axis clocks are not supported by H5Loader")
                n = next(iter(n_by.values()))
                first = dsets[self.axes[0]]
                if self.time_path is not None:
                    time_ds = self._find_dataset(node, [self.time_path], f"{where} time")
                    if int(np.prod(time_ds.shape)) != n:
                        raise ValueError(f"{where}: time dataset has {int(np.prod(time_ds.shape))} samples, axes have {n}")
                objs = (time_ds, first, node, h)
                raw_t = time_ds[...] if time_ds is not None else None
            else:
                ds = self._find_dataset(node, [self.data_path], f"{where} data")
                if ds.ndim != 2:
                    raise ValueError(f"{where}: stacked dataset '{self.data_path}' must be 2-D, shape is {ds.shape}")
                orient = self.orientation
                if orient == "auto":
                    need = max(list(self.axis_index.values()) + ([self.time_index] if self.time_index is not None else [])) + 1
                    if ds.shape[1] >= need and ds.shape[1] <= ds.shape[0]:
                        orient = "cols"
                    elif ds.shape[0] >= need and ds.shape[0] <= ds.shape[1]:
                        orient = "rows"
                    else:
                        orient = "cols" if ds.shape[1] < ds.shape[0] else "rows"
                n = ds.shape[0] if orient == "cols" else ds.shape[1]
                dsets, first = None, ds
                objs = (ds, node, h)
                if self.time_index is not None:
                    raw_t = ds[:, self.time_index] if orient == "cols" else ds[self.time_index, :]
                elif self.time_path is not None:
                    time_ds = self._find_dataset(node, [self.time_path], f"{where} time")
                    raw_t = time_ds[...]
                    objs = (time_ds, ds, node, h)
                else:
                    raw_t = None
            t, clock_src, rebuilt, fix = self._epoch_from_raw(raw_t, n, objs)
            scale = self._scale_for(first, node, h)
            fs_attr = self._resolve_fs(*objs) if (self.fs is not None or self.fs_attr) else None

            # crop to the analysis window while reading only the needed slice
            i0, i1 = 0, n
            sel = None
            if window is not None:
                if len(t) < 2 or np.all(np.diff(t) >= 0):
                    i0, i1 = int(np.searchsorted(t, window[0], "left")), int(np.searchsorted(t, window[1], "right"))
                else:
                    sel = np.where((t >= window[0]) & (t <= window[1]))[0]
                    i0, i1 = (int(sel.min()), int(sel.max()) + 1) if len(sel) else (0, 0)
            if i1 <= i0:
                return None
            tt = t[i0:i1]
            vals = {}
            for a in self.axes:
                if self.axes_layout == "separate":
                    vals[a] = np.asarray(dsets[a][...]).reshape(-1)[i0:i1]
                else:
                    k = self.axis_index[a]
                    vals[a] = np.asarray(first[i0:i1, k] if orient == "cols" else first[k, i0:i1]).reshape(-1)
            if sel is not None:
                m = (tt >= window[0]) & (tt <= window[1])
                tt, vals = tt[m], {a: v[m] for a, v in vals.items()}
            return dict(t=tt, vals=vals, scale=scale, clock=clock_src, rebuilt=rebuilt, fix=fix, fs_attr=fs_attr, node=where)

    def read_zone(self, zone: str, window) -> RawZone:
        parts = []
        for f, node_path in self._sources[zone]:
            r = self._read_source(f, node_path, window)
            if r is not None and len(r["t"]):
                parts.append(r)
        if not parts:
            raise ValueError("no usable samples found" + (" within analysis_window_local" if window else ""))
        total = sum(len(p["t"]) for p in parts)
        if total > self.max_samples_per_zone:
            raise MemoryError(
                f"{total:,} samples found for this zone (> max_samples_per_zone = {self.max_samples_per_zone:,}). "
                "Narrow analysis_window_local (it is applied while reading) or raise max_samples_per_zone."
            )
        order = sorted(range(len(parts)), key=lambda i: parts[i]["t"][0])
        parts = [parts[i] for i in order]
        t = np.concatenate([p["t"] for p in parts])
        vals = {a: np.concatenate([p["vals"][a] for p in parts]) for a in self.axes}
        fs_list = []
        for p in parts:
            d = np.diff(p["t"])
            d = d[d > 0]
            if len(d):
                fs_list.append(1.0 / float(np.median(d)))
            elif p["fs_attr"]:
                fs_list.append(float(p["fs_attr"]))
        if not fs_list:
            raise ValueError("could not determine a sampling rate (too few samples and no fs / fs_attr)")
        fs_nom = float(np.median(fs_list))
        fixes = sorted({p["fix"] for p in parts if p["fix"] != "none"})
        return RawZone(
            t_s=t, values=vals, fs_nominal=fs_nom, scale=parts[0]["scale"],
            clock_source=parts[0]["clock"] + (f" x{len(parts)}" if len(parts) > 1 else ""),
            clock_rebuilt=any(p["rebuilt"] for p in parts), ts_unit_fix="; ".join(fixes) if fixes else "none",
            n_sources=len(parts), nodes=[zone],
        )


# ----------------------------------------------------------------------------------------
# helpers for working out the layout of an unfamiliar HDF5 file
# ----------------------------------------------------------------------------------------
def _first_h5_file(path) -> Tuple[Path, int]:
    p = Path(path)
    if p.is_file():
        return p, 1
    found = sorted({x for g in ("*.h5", "*.hdf5", "*.hdf", "*.he5") for x in p.rglob(g) if x.is_file()})
    if not found:
        raise FileNotFoundError(f"no HDF5 files under {p.resolve()}")
    return found[0], len(found)


def inspect_h5(path, max_children: int = 30, show_attrs: bool = True) -> None:
    """Print the group/dataset tree (names, shapes, dtypes, attributes) of one HDF5 file.
    If `path` is a folder, the first file found is shown."""
    h5py = _h5()
    f, n_files = _first_h5_file(path)
    print(f"{f}   ({n_files} HDF5 file(s) under {path})")

    def show_attrs_of(obj, indent):
        if show_attrs:
            for k in list(obj.attrs.keys())[:20]:
                v = _py(obj.attrs[k])
                v = v if not isinstance(v, np.ndarray) else f"array{v.shape}"
                print(f"{indent}  @{k} = {str(v)[:80]}")

    def walk(g, indent=""):
        keys = list(g.keys())
        for k in keys[:max_children]:
            try:
                o = g[k]
            except Exception:
                print(f"{indent}{k}  <unreadable link>")
                continue
            if isinstance(o, h5py.Dataset):
                print(f"{indent}{k}  dataset shape={o.shape} dtype={o.dtype}")
                show_attrs_of(o, indent + "  ")
            else:
                print(f"{indent}{k}/  group ({len(list(o.keys()))} children)")
                show_attrs_of(o, indent + "  ")
                walk(o, indent + "    ")
        if len(keys) > max_children:
            print(f"{indent}... {len(keys) - max_children} more")

    with h5py.File(str(f), "r") as h:
        show_attrs_of(h, "")
        walk(h)


_RE_TIME = re.compile(r"^(time|times|timestamp|timestamps|t|ts|datetime|epoch|t_ms|time_ms|time_s)$", re.I)
_RE_AX = {
    "x": re.compile(r"(^x$|_x$|^x_|acc.*x|vel.*x|hhe|^e$|east|^ew$|^ch0$|^ch1$)", re.I),
    "y": re.compile(r"(^y$|_y$|^y_|acc.*y|vel.*y|hhn|^n$|north|^ns$|^ch2$)", re.I),
    "z": re.compile(r"(^z$|_z$|^z_|acc.*z|vel.*z|hhz|vert|^up$|^ch3$)", re.I),
}


def suggest_h5_config(path, verbose: bool = True) -> Dict[str, Any]:
    """Inspect the first HDF5 file and return a best-guess dict of H5Loader keyword arguments.
    It is a starting point: read the printed reasoning and check it against inspect_h5()."""
    h5py = _h5()
    f, _ = _first_h5_file(path)
    ds_list: List[Tuple[str, Any]] = []
    with h5py.File(str(f), "r") as h:
        def visit(g, prefix):
            for k in g.keys():
                try:
                    o = g[k]
                except Exception:
                    continue
                p = f"{prefix}/{k}" if prefix else k
                if isinstance(o, h5py.Dataset):
                    ds_list.append((p, dict(shape=o.shape, kind=o.dtype.kind, ndim=o.ndim,
                                            head=np.asarray(o[: min(5, o.shape[0])]) if o.shape and o.shape[0] else None)))
                else:
                    visit(o, p)
        visit(h, "")
    cfg: Dict[str, Any] = {}
    notes: List[str] = []
    by_parent: Dict[str, List[Tuple[str, str, dict]]] = defaultdict(list)
    for p, info in ds_list:
        parent, _, leaf = p.rpartition("/")
        by_parent[parent].append((p, leaf, info))

    best_parent, best = None, None
    for parent, items in by_parent.items():
        one_d = {leaf: (p, info) for p, leaf, info in items if info["ndim"] == 1 and info["kind"] in "fiu"}
        found = {}
        for a, rx in _RE_AX.items():
            for leaf in one_d:
                if rx.search(leaf):
                    found[a] = leaf
                    break
        if len(found) == 3 and len({one_d[l][1]["shape"] for l in found.values()}) == 1:
            best_parent, best = parent, ("separate", found)
            break
    if best is None:
        for p, info in ds_list:
            if info["ndim"] == 2 and 3 in info["shape"] and info["kind"] in "fiu":
                best_parent = p.rpartition("/")[0]
                best = ("stacked", p.rpartition("/")[2], info)
                break
    if best is None:
        notes.append("could not find three 1-D axis datasets or a 2-D dataset with a dimension of 3; "
                     "use inspect_h5() and fill in axis_paths / data_path by hand")
        if verbose:
            print("suggest_h5_config:", notes[-1])
        return {"_notes": notes}

    depth = 0 if best_parent in ("", None) else best_parent.count("/") + 1
    if depth == 0:
        cfg["zone_from"] = "file"
        notes.append("data sits at the file root -> one zone per file (zone_from='file'; use 'folder' if zones are sub-folders)")
    else:
        cfg["zone_from"] = "group"
        cfg["group_root"] = "/" + best_parent.rpartition("/")[0] if "/" in best_parent else "/"
        notes.append(f"data sits in group '{best_parent}' -> zones taken from the child groups of '{cfg['group_root']}'")
    if best[0] == "separate":
        cfg["axes_layout"] = "separate"
        cfg["axis_paths"] = dict(best[1])
        notes.append(f"axis datasets matched by name: {dict(best[1])}")
    else:
        cfg["axes_layout"] = "stacked"
        cfg["data_path"] = best[1]
        cfg["axis_index"] = {"x": 0, "y": 1, "z": 2}
        notes.append(f"stacked dataset '{best[1]}' shape {best[2]['shape']}; assuming columns are x, y, z in that order - verify")
    siblings = by_parent.get(best_parent, [])
    tcands = [(p, leaf, info) for p, leaf, info in siblings if _RE_TIME.match(leaf) and info["ndim"] == 1]
    if tcands:
        p, leaf, info = tcands[0]
        cfg["time_path"] = leaf
        if info["kind"] in "SOU":
            cfg["time_unit"] = "iso"
            notes.append(f"time dataset '{leaf}' holds strings -> time_unit='iso'")
        else:
            med = float(np.nanmedian(np.asarray(info["head"], dtype=float))) if info["head"] is not None else 0.0
            unit = "ns" if med > 1e17 else "us" if med > 1e14 else "ms" if med > 1e11 else "s" if med > 1e8 else None
            if unit:
                cfg["time_unit"] = unit
                notes.append(f"time dataset '{leaf}' first values ~{med:.3g} -> absolute epoch, time_unit='{unit}'")
            else:
                cfg["time_unit"] = "relative_s"
                notes.append(f"time dataset '{leaf}' values look relative (~{med:.3g}); set time_unit and start_attr/start_time_utc")
    else:
        notes.append("no time dataset found -> time is rebuilt from a start time and fs: set start_attr/start_time_utc and fs/fs_attr")
    notes.append("scale / unit_label are not guessable: set them from the dataset documentation")
    if verbose:
        print(f"suggest_h5_config for {f.name}:")
        for n in notes:
            print("  -", n)
        print("  suggested kwargs:", {k: v for k, v in cfg.items()})
    cfg["_notes"] = notes
    return cfg


if __name__ == "__main__":  # python shm_loader.py <path>  -> print the HDF5 structure
    import sys
    if len(sys.argv) < 2:
        print("usage: python shm_loader.py <h5 file or folder>")
    else:
        inspect_h5(sys.argv[1])
        print()
        suggest_h5_config(sys.argv[1])


# ----------------------------------------------------------------------------------------
# CSV loader: one CSV per zone (e.g. lower / middle / upper). The zone name comes from the
# file name or, failing that, from the name of the folder that holds the file.
# ----------------------------------------------------------------------------------------
class CSVLoader(BaseLoader):
    """Load one or more CSV files per zone.

    path        a .csv file, or a folder searched recursively for .csv files
    zone_regex  regex whose group 1 is the zone name, e.g. r"(lower|middle|upper)"
    zone_case   "lower" | "upper" | None  (applied to the zone name)
    time_col    timestamp column; None = first column whose name contains "time" or "stamp"
    axis_cols   {axis: column name}; None = X/Y/Z matched case-insensitively
    time_unit   "s" | "ms" | "us" | "ns" (UTC epoch); None = detected from the magnitude
    scale       multiplies the raw values (raw -> physical units)
    csv_kwargs  extra keyword arguments for pandas.read_csv (e.g. sep=";", decimal=",")
    """
    name = "csv"

    def __init__(self, path, *, zone_regex: str = r"(.+)", zone_case: Optional[str] = None,
                 time_col: Optional[str] = None, axis_cols: Optional[Dict[str, str]] = None,
                 time_unit: Optional[str] = None, scale: float = 1.0,
                 csv_kwargs: Optional[Dict[str, Any]] = None, **common):
        super().__init__(**common)
        self.path = Path(path)
        self.zone_regex = zone_regex
        self.zone_case = zone_case
        self.time_col = time_col
        self.axis_cols = dict(axis_cols) if axis_cols else {a: a.upper() for a in self.axes}
        self.time_unit = time_unit
        self.scale = float(scale)
        self.csv_kwargs = dict(csv_kwargs or {})

    def _zone_name(self, raw: str) -> Optional[str]:
        m = re.search(self.zone_regex, raw, flags=re.IGNORECASE)
        if not m:
            return None
        z = m.group(1)
        if self.zone_case == "lower":
            z = z.lower()
        elif self.zone_case == "upper":
            z = z.upper()
        return z

    def discover(self) -> pd.DataFrame:
        if not self.path.exists():
            raise FileNotFoundError(f"CSV path not found: {self.path}")
        files = [self.path] if self.path.is_file() else sorted(self.path.rglob("*.csv"), key=lambda p: natural_key(str(p)))
        if not files:
            raise FileNotFoundError(f"no .csv files found under {self.path.resolve()}")
        sources, skipped = defaultdict(list), []
        for f in files:
            z = self._zone_name(f.stem) or self._zone_name(f.parent.name)   # file name first, then folder name
            if z is None:
                skipped.append(f.name)
                continue
            sources[z].append((f, None))
        if not sources:
            raise FileNotFoundError(f"found {len(files)} CSV file(s) but no zone matched zone_regex={self.zone_regex!r}. "
                                    f"Files seen: {[f.name for f in files][:10]}")
        if skipped:
            print(f"[csv] {len(skipped)} file(s) matched no zone and were ignored: {skipped[:10]}")
        self._sources = {z: sorted(v, key=lambda s: str(s[0])) for z, v in sources.items()}
        rows = []
        for z in sorted(self._sources, key=natural_key):
            fl = [f for f, _ in self._sources[z]]
            rows.append(dict(zone=z, file=f"{len(fl)} file(s)", size_kb=round(sum(p.stat().st_size for p in fl) / 1024),
                             modified=pd.Timestamp(max(p.stat().st_mtime for p in fl), unit="s"), path=fl[0].parent,
                             reason="all files used (time-ordered)" if len(fl) > 1 else "only candidate"))
        self.files = pd.DataFrame(rows)
        return self.files

    def describe_zone(self, zone: str) -> str:
        return ", ".join(f.name for f, _ in self._sources[zone])

    def _read_one(self, f: Path):
        df = pd.read_csv(f, **self.csv_kwargs)
        cols = {str(c).strip().lower(): c for c in df.columns}
        if self.time_col is not None:
            tcol = cols.get(self.time_col.strip().lower())
        else:
            tcol = next((cols[k] for k in cols if "time" in k or "stamp" in k), None)
        if tcol is None:
            raise ValueError(f"{f.name}: no timestamp column. Columns found: {list(df.columns)}")
        t = pd.to_numeric(df[tcol], errors="coerce").to_numpy(dtype=float)
        if self.time_unit:
            unit = self.time_unit
        else:
            med = float(np.nanmedian(t)) if len(t) else 0.0
            unit = "us" if med > 1e14 else "ms" if med > 1e11 else "s"
        t = t / {"s": 1.0, "ms": 1e3, "us": 1e6, "ns": 1e9}[unit]
        vals = {}
        for a in self.axes:
            want = self.axis_cols.get(a, a.upper()).strip().lower()
            col = cols.get(want)
            if col is None:
                raise ValueError(f"{f.name}: no column for axis {a!r} (wanted {want!r}). "
                                 f"Columns found: {list(df.columns)}")
            vals[a] = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
        return t, vals, unit

    def read_zone(self, zone: str, window) -> RawZone:
        ts, vs, units = [], {a: [] for a in self.axes}, set()
        for f, _ in self._sources[zone]:
            t, vals, unit = self._read_one(f)
            ts.append(t)
            units.add(unit)
            for a in self.axes:
                vs[a].append(vals[a])
        t = np.concatenate(ts)
        vals = {a: np.concatenate(vs[a]) for a in self.axes}
        ok = np.isfinite(t) & np.all([np.isfinite(vals[a]) for a in self.axes], axis=0)
        t = t[ok]
        vals = {a: vals[a][ok] for a in self.axes}
        order = np.argsort(t, kind="stable")
        t = t[order]
        vals = {a: v[order] for a, v in vals.items()}
        if window is not None:
            m = (t >= window[0]) & (t <= window[1])
            t = t[m]
            vals = {a: v[m] for a, v in vals.items()}
        if len(t) > self.max_samples_per_zone:
            raise MemoryError(f"{len(t):,} samples for {zone} (> max_samples_per_zone = {self.max_samples_per_zone:,}). "
                              "Narrow analysis_window_local or raise max_samples_per_zone.")
        if len(t) < 2:
            raise ValueError("no usable samples" + (" within analysis_window_local" if window is not None else ""))
        d = np.diff(t)
        d = d[d > 0]
        if not len(d):
            raise ValueError("timestamps do not increase; cannot determine a sampling rate")
        return RawZone(t_s=t, values=vals, fs_nominal=1.0 / float(np.median(d)),
                       scale={a: self.scale for a in self.axes},
                       clock_source="csv timestamp (" + "/".join(sorted(units)) + ")",
                       clock_rebuilt=False, n_sources=len(self._sources[zone]), nodes=[zone])
