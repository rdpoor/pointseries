# pointseries

pointseries fetches time series for named points on the ground, cleans them,
caches them and hands them to a model as a regular hourly UTC table. Every
column it hands over can say which raw file it came from, which licence
covers it and what was done to each value on the way.

It is domain-free. The core knows sites, variables, units, time conventions,
caching and provenance. Knowledge of a particular source (Open-Meteo, a
utility's CSV export) lives in its adapter. Knowledge of a particular project
(which sites, which years) lives in the project that calls it.

> **Status:** docstrings and unit tests are written; the code is not. The
> tests fail by design until each module is implemented. See
> [Development method](#development-method).

## What it does

```
source API or file
      │  fetch()            rate-limited, retried, secrets kept out of keys
      ▼
raw cache                   bytes exactly as received, write-once, SHA-256 on record
      │  parse()            units → canonical, timestamps → UTC interval start
      ▼
clean store                 Parquet per series and year, flags but no fills,
      │                     one manifest per series
      │  frame()            fill short gaps, resample by kind, line up columns
      ▼
model-ready frame  +  completeness report  +  provenance table
```

Scope: one value per time step, per site, per variable. Gridded sources such
as ERA5 enter only as values extracted at named sites. No gridded storage, no
database, no dashboard.

---

## For consumers

You want data for an analysis. You write a site list, call three methods,
and get a frame you can trace back to its sources.

### Install

```bash
uv add git+https://github.com/rdpoor/pointseries
uv add 'pointseries[excel] @ git+https://github.com/rdpoor/pointseries'  # to read .xlsx files
```

Python 3.12 or later.

### Quick start

`sites.yaml`, kept in your project:

```yaml
- name: gelephu
  latitude: 26.87
  longitude: 90.49
  elevation_m: 230
  timezone: Asia/Thimphu
  tags: [bhutan]
```

In a notebook or script:

```python
from pointseries import PointSeries, SiteRegistry

ps = PointSeries("data/", SiteRegistry.from_yaml("sites.yaml"))

report = ps.fetch("open_meteo_archive", "gelephu",
                  ["ghi", "temp_2m", "wind_speed_100m"],
                  "2015-01-01", "2025-01-01")
print(report.fetched, "requests sent;", report.from_cache, "served from cache")

h = ps.frame(
    [("open_meteo_archive", "gelephu", v) for v in ("ghi", "temp_2m", "wind_speed_100m")],
    "2015-01-01", "2025-01-01",
)
h.frame          # hourly UTC values, one column per series
h.completeness   # fraction ok / suspect / filled / climatology / missing, per column
h.provenance()   # one row per column: source, licence, raw files, steps
h.attributions() # text to put under a figure
```

Running the same `fetch` again sends nothing: the store already holds the
data.

### Concepts

- **Site.** A named point: latitude, longitude, elevation, IANA zone, tags.
  Your project owns the list; the package ships none.
- **Variable.** A canonical name (`ghi`, `temp_2m`), one canonical unit and a
  kind: `instantaneous`, `mean` or `sum`. The kind decides resampling: sums
  add, means take the duration-weighted average, instantaneous values
  interpolate. Adapters declare the variables they produce.
- **Dataset.** What one adapter produces. Its name is the `dataset_id`, such
  as `open_meteo_archive`. A file you load by hand becomes a dataset with a
  name you choose.
- **Time.** Stored timestamps are UTC. For means and sums a timestamp marks
  the start of its interval: the `ghi` value at 10:00 covers 10:00 to 11:00.
  Times you pass in must carry a zone, or be plain dates (read as midnight
  UTC). A naive `datetime` raises an error rather than being guessed.
- **Quality.** Every value carries one flag, best to worst: `ok`,
  `suspect_range`, `suspect_step`, `filled`, `climatology`, `missing`.
  Suspect values keep their numbers. Nothing is deleted.
- **Provenance.** Each series has a manifest: adapter and version, licence,
  each raw file by SHA-256, each processing step with its parameters and the
  number of values it changed. A derived series lists its parents.

### Stored data versus handed-off data

`fetch` stores what the source said, on a regular grid, with suspect values
flagged. It never fills gaps. `frame` fills and resamples for one use and
records those steps in the manifests it returns. Two analyses can fill the
same stored series differently without either one changing the store.

### Filling gaps

Each adapter declares the longest gap interpolation may fill in its data
(three hours for Open-Meteo). Override it per call with
`frame(..., max_gap=timedelta(hours=6))`. Gaps longer than that stay
`missing` unless you ask for `climatology=True`, which fills them from the
average of the same month and hour in other years and flags them
`climatology`.

### Licences and commercial work

Every adapter declares its licence and whether it allows commercial use.
Open-Meteo's free API, for one, is non-commercial only, under CC BY 4.0. Open
the session with `PointSeries(..., commercial=True)` for paid work: `frame`
then issues a `LicenceWarning` for every column whose licence forbids that,
lists the warnings in `Handoff.warnings`, and writes each one into that
column's manifest. It warns; it does not stop you.

### Notebooks

Notebooks call the package and hold no fetching or cleaning logic of their
own. Use [marimo](https://marimo.io) for exploration, because its notebooks
are plain `.py` files that diff cleanly and re-run dependent cells
automatically, and [Quarto](https://quarto.org) for finished reports. Put
`h.provenance()` and `h.attributions()` under any published result.

### Data sources

| Dataset | Source | Variables | Licence | Commercial use |
|---|---|---|---|---|
| `open_meteo_archive` | Open-Meteo historical weather (ERA5-based) | `temp_2m`, `ghi`, `dni`, `dhi`, `wind_speed_10m`, `wind_speed_100m`, `wind_direction_100m`, `precipitation`, `cloud_cover` | CC BY 4.0 | No (free tier) |
| a name you choose | `FileAdapter`: a CSV or Excel file you supply | as you map them | as you declare | as you declare |

Planned: NASA POWER hourly, GEOGloWS river flow.

### Credentials

Adapters that need a key read it from an environment variable they name
(`Adapter.credential_env`). Keep keys in a git-ignored `.env` file that your
project loads. Keys never appear in cache keys, file names, manifests, logs
or error messages.

### What's on disk

```
data/
  raw/<dataset>/<ab>/<key>.bin      response bytes, unchanged
  raw/<dataset>/<ab>/<key>.json     sidecar: request, fetch time, SHA-256
  clean/<dataset>/<site>/<variable>/<year>.parquet
  clean/<dataset>/<site>/<variable>/manifest.json
  ratelimit/<dataset>.json          call log, so daily limits survive restarts
```

Deleting `clean/` loses nothing: `raw/` rebuilds it without a single
download.

---

## For maintainers

You are changing pointseries itself: fixing a bug, adding an adapter,
extending the core.

### Layout

```
src/pointseries/
  __init__.py        public names
  api.py             PointSeries session: fetch, series, frame
  sites.py           Site, SiteRegistry
  variables.py       Kind, Variable, VariableCatalogue
  units.py           fixed unit table and convert()
  timeconv.py        TimeConvention, parse_utc, iso_duration
  schema.py          canonical columns, Quality, validate
  ratelimit.py       multi-window RateLimiter with a persisted call log
  retry.py           RetryPolicy: what to retry, how long to wait
  http.py            HttpClient: sync httpx, limiter + retry + timeout
  cache.py           RawCache: write-once, atomic, keyed by request
  store.py           CleanStore: Parquet per series and year
  provenance.py      Licence, Manifest, check_licences, provenance_table
  clean.py           regularize, checks, gap fills, resample
  adapters/
    __init__.py      registry: register, create, available
    base.py          Adapter, FetchRequest, AdapterError
    open_meteo.py    OpenMeteoArchive
    files.py         FileAdapter
tests/
  helpers.py         builders for frames, manifests and sites used by the tests
  adapters/dummy.py  a tiny adapter that serves synthetic data over faked HTTP
  fixtures/          sample responses, one folder per adapter
  test_*.py          one test file per module
```

### Development method

Test-driven, one source file at a time, in this order:

1. **Docstrings first, no code.** Write the module docstring, every public
   class and function signature, and a docstring saying exactly what each
   does, what it returns and what it raises. Bodies are
   `raise NotImplementedError`. A dataclass's `__post_init__` gets a
   docstring and no body, so the class can be built while its validation
   is still unwritten.
2. **Then the unit tests.** Write tests from the docstrings alone. If a test
   exposes a docstring that is vague, contradicts another, or cannot be
   tested, fix the docstring before going on.
3. **Then the code.** Implement until the module's tests pass. If the code
   needs behaviour the docstring does not describe, update the docstring and
   add a test first.

A change in behaviour changes the docstring and the tests in the same
commit.

### Running the tests

```bash
uv sync --all-extras
uv run pytest                    # everything except live-network tests
uv run pytest tests/test_units.py
uv run pytest -m network         # live calls to real services; slow, uses quota
```

No default test touches the network. HTTP is faked with
[respx](https://lundberg.github.io/respx/), clocks and sleeps are injected,
and adapter parsers run against sample responses in `tests/fixtures/`.
The Open-Meteo samples are hand-made in the API's format for now; its
fixture folder says how to swap in a recorded response.
Property tests use [Hypothesis](https://hypothesis.readthedocs.io).

### Design rules

The docstrings enforce these. Keep them when changing code.

- **Raw bytes are never changed.** Stored as received, never overwritten,
  checked against their SHA-256 on every read.
- **Writes are atomic.** Temporary file in the same directory, verify, then
  rename. A sidecar or manifest is written after the data it describes.
- **Keys describe requests, not dates.** Only provisional data carries a
  vintage date in its key.
- **Flag, never delete.** Checks only make quality worse; fills touch only
  `missing` rows.
- **Stored data is unfilled.** Fills and resampling happen at hand-off and
  are recorded there.
- **One manifest per series.** Never share or borrow provenance across a
  batch.
- **Secrets stay out.** Keys go in `secret_params`; they never reach a cache
  key, file, manifest, log or exception.
- **Certificate checks are always on.** There is no option to disable them.
- **Every window counts.** A rate limiter honours per-minute, hourly and
  daily limits together, and refuses to sleep for hours.
- **Synchronous.** One `httpx.Client` and a small thread pool. No asyncio.

### Adding an adapter

1. Read the source's terms. Note the licence, whether commercial use is
   allowed, rate limits, how it counts calls, and how it labels time.
2. Create `src/pointseries/adapters/<name>.py` with a subclass of `Adapter`.
   Fill in the class attributes and write the docstrings for
   `request_description`, `fetch` and `parse`, plus `plan` and `cost` if
   the defaults do not fit.
3. Record two or three small real responses into `tests/fixtures/<name>/`,
   including an error response.
4. Write `tests/adapters/test_<name>.py` against the fixtures: the request
   description, the cost, timestamps landing on interval starts, units,
   nulls becoming `missing`, and the error response raising
   `AdapterError`.
5. Implement until the tests pass, then add the adapter to the built-in
   list in `adapters/__init__.py` and to the data sources table above.
6. Optionally add one `@pytest.mark.network` test that makes a single small
   live request.

### Versioning

Bump an adapter's `version` whenever its `parse` output could change, so
manifests show which parser produced a series. Until 1.0, minor versions
may break the API.
