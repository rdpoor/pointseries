# pointseries

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24721718.svg)](https://doi.org/10.5281/zenodo.24721718)

pointseries fetches time series for named points on the ground, cleans them,
caches them and hands them to a model as a regular table at whatever
interval the model needs: 15-minute load, hourly weather, daily rainfall.
Every column it hands over can say which raw file it came from, which
licence covers it and what was done to each value on the way.

It is domain-free. The core knows sites, variables, units, time conventions,
caching and provenance. Knowledge of a particular source (Open-Meteo, a
utility's CSV export) lives in its adapter. Knowledge of a particular project
(which sites, which years) lives in the project that calls it.

> **Status:** version 0.1.0, released and archived on Zenodo. It is
> designed to meet a peer-reviewed journal's data and code requirements;
> see [Publishing results](#publishing-results) for how.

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
from datetime import timedelta

from pointseries import PointSeries, SiteRegistry

ps = PointSeries("data/", SiteRegistry.from_yaml("sites.yaml"))

report = ps.fetch("open_meteo_archive", "gelephu",
                  ["ghi", "temp_2m", "wind_speed_100m"],
                  "2015-01-01", "2025-01-01")
print(report.fetched, "requests sent;", report.from_cache, "served from cache")

columns = [("open_meteo_archive", "gelephu", v) for v in ("ghi", "temp_2m", "wind_speed_100m")]
h = ps.frame(columns, "2015-01-01", "2025-01-01")
h.frame          # hourly values (Open-Meteo's interval), one column per series
h.completeness   # fraction ok / suspect / filled / climatology / missing, per column
h.provenance()   # one row per column: source, licence, raw files, steps
h.attributions() # text to put under a figure
h.citations()    # references to cite for the data
ps.export(h, "archive/")  # everything behind h, ready to deposit
```

Running the same `fetch` again sends nothing: the store already holds the
data. A response that can't be parsed, such as an error page sent with
status 200, is moved to `data/quarantine/` with the error beside it, and
listed in `report.failed`; the next `fetch` asks the source again.

The same stored data can be handed off at a coarser interval, here daily
values over Bhutan local days:

```python
d = ps.frame(columns, "2015-01-01", "2025-01-01",
             interval=timedelta(days=1), utc_offset=timedelta(hours=6))
```

### Concepts

- **Site.** A named point: latitude, longitude, elevation, IANA zone, tags.
  Your project owns the list; the package ships none.
- **Variable.** A canonical name (`ghi`, `temp_2m`), one canonical unit and a
  kind: `instantaneous`, `mean` or `sum`. The kind decides resampling: sums
  add, means take the duration-weighted average, instantaneous values
  interpolate. A variable says nothing about intervals, so a 15-minute and a
  daily source can share one. Adapters declare the variables they produce.
- **Dataset.** What one adapter produces. Its name is the `dataset_id`, such
  as `open_meteo_archive`. A file you load by hand becomes a dataset with a
  name you choose.
- **Time.** Stored timestamps are UTC. For means and sums a timestamp marks
  the start of its interval: an hourly `ghi` value at 10:00 covers 10:00 to
  11:00, and a daily rainfall total at 00:00 covers the whole day. Times you
  pass in must carry a zone, or be plain dates (read as midnight UTC, or
  midnight on the frame's clock in `frame`). A naive `datetime` raises an
  error rather than being guessed.
- **Interval and grid.** Each dataset has one fixed interval, which its
  adapter declares: 15 minutes, an hour, a day or any other fixed length.
  Its values sit on a grid of that interval, counted from midnight on the
  source's own clock. Hourly UTC data sits on the hour; daily totals for
  Bhutan local days sit at 18:00 UTC, because local midnight is 18:00 UTC
  the day before. An interval that does not divide a day, such as 105
  minutes, is also counted from midnight on 1 January 1970, so its readings
  must fall on that grid. Calendar months and years are not fixed lengths
  and are not supported yet.
- **Quality.** Every value carries one flag, best to worst: `ok`,
  `suspect_range`, `suspect_step`, `filled`, `climatology`, `missing`.
  Suspect values keep their numbers. Nothing is deleted.
- **Provenance.** Each series has a manifest: adapter and version, licence,
  each raw file by SHA-256, each processing step with its parameters and the
  number of values it changed. A derived series lists its parents.

### Stored data versus handed-off data

`fetch` stores what the source said, at the source's own interval, on a
regular grid, with suspect values flagged. It never fills gaps. `frame`
fills and resamples for one use and records those steps in the manifests it
returns. Two analyses can fill or resample the same stored series
differently without either one changing the store.

### Choosing the hand-off interval

`frame` hands off at the columns' own interval unless you pass `interval`.
Columns with different intervals need one, such as 15-minute load beside
hourly weather. A daily frame needs a clock: `utc_offset=timedelta(hours=6)`
gives Bhutan days, the default gives UTC days.

Sums and means follow one rule: every boundary of the frame's grid must
also be a boundary of the stored grid, so each frame interval holds whole
stored intervals and nothing is split. That means the frame's interval is
a whole multiple of the stored one, and the two grids line up. 15-minute
load can become hourly or daily (4 or 96 intervals). Hourly weather cannot
become 15-minute weather. Local days cannot become UTC days, because each
local day straddles two UTC days. A 105-minute series cannot become daily,
because 1,440 / 105 = 13.7 and on six days in seven one interval
straddles midnight; it can become weekly, because 7 × 1,440 / 105 = 96. `frame`
raises an error naming the column rather than split an interval and guess
how its total divides.

Instantaneous values are readings, so they interpolate onto any grid
instead, finer or coarser. They are sampled, not averaged: a daily frame
of temperature holds the reading at the start of each day.

### Filling gaps

Each adapter declares the longest gap interpolation may fill in its data
(three hours for Open-Meteo's hourly data; a daily file might allow two
days). Override it per call with `frame(..., max_gap=timedelta(hours=6))`.
Gaps longer than that stay `missing` unless you ask for `climatology=True`,
which fills them from the average of the same month and time of day in
other years and flags them `climatology`. For daily data that is the
average for the month.

### Your own files, at any interval

A spreadsheet of daily rainfall from a met station, or a utility's
15-minute load export, becomes a dataset with `FileAdapter`. You declare
its interval and its clock:

```python
from pointseries import Label, TimeConvention
from pointseries.adapters.files import FileAdapter
from pointseries.adapters.open_meteo import OpenMeteoArchive

sites = SiteRegistry.from_yaml("sites.yaml")
station = FileAdapter(
    "nchm_gelephu_rain", "gelephu_daily_rain.csv",
    site=sites.get("gelephu"),
    time_column="Date",
    columns={"Rainfall (mm)": ("precipitation", "mm")},
    variables=[OpenMeteoArchive().variable("precipitation")],  # share one definition
    time_convention=TimeConvention(utc_offset=timedelta(hours=6), label=Label.START),
    licence=station_terms,  # a Licence; commercial_use=False if shared for research only
    interval=timedelta(days=1),
    max_fill_gap=timedelta(days=2),
)
ps = PointSeries("data/", sites, adapters=[station])
ps.fetch("nchm_gelephu_rain", "gelephu", ["precipitation"], "2015-01-01", "2025-01-01")
rain = ps.frame([("nchm_gelephu_rain", "gelephu", "precipitation")],
                "2015-01-01", "2025-01-01", utc_offset=timedelta(hours=6))
```

`utc_offset` in the time convention says the dates are Bhutan local days,
so each is stored at 18:00 UTC the day before. Passing the same offset to
`frame` hands them off as Bhutan days. Hourly Open-Meteo rainfall can join
that frame as a second column if you also pass `interval=timedelta(days=1)`:
it is summed into the same local days.

### Licences and commercial work

Every adapter declares its licence and whether it allows commercial use.
Open-Meteo's free API, for one, is non-commercial only, under CC BY 4.0. Open
the session with `PointSeries(..., commercial=True)` for paid work: `frame`
then issues a `LicenceWarning` for every column whose licence forbids that,
lists the warnings in `Handoff.warnings`, and writes each one into that
column's manifest. It warns; it does not stop you.

### Publishing results

**pointseries is designed for results that go into a peer-reviewed paper.**
What journals' data and code policies ask about the data behind a
figure is recorded as the data is fetched and handed off, and `export`
writes it out as a folder ready for a data repository. The code itself is
public under the MIT licence and archived on Zenodo.

| A journal asks for | What pointseries gives you |
|---|---|
| The data deposited, with a data-availability statement | `ps.export(h, folder)` writes the hand-off, its quality flags, the unfilled rows it was built from, a manifest per column and the sites, as CSV, JSON, YAML and Markdown, with a SHA-256 for every file in `SHA256SUMS`. `sources.md` ends with a draft data-availability statement. |
| Each data source cited, on its terms | Each adapter's `Licence` carries the references its terms ask for. `h.citations()` lists them, and `sources.md` gives them per dataset with the licence, attribution, whether paid work may use it and when the raw responses were retrieved. Open-Meteo cites its own Zenodo DOI, ERA5 and ERA5-Land, and the Copernicus acknowledgement. For your own files, put the references in `Licence(citation=...)`. |
| Methods precise enough to repeat | `methods.md` describes each cleaning, filling and resampling step, then lists the steps applied to each column in order, with their parameters and the number of values each changed. Checks flag values and never delete them, and `series.csv` keeps the unfilled rows, so a reviewer can check every fill. |
| Results someone else can reproduce | The exported folder is a data root. `PointSeries(folder, ...).rebuild(request)` with its `request.json` returns the same table, value for value, without the original store or the network. With `include_raw=True` the folder also holds every raw response the manifests cite, each checked against its SHA-256 before it is copied. |
| The software and its versions | `environment.json` records the pointseries version and commit, Python, the platform and every installed package. Exporting the same hand-off twice gives identical files, apart from the export time that `environment.json` records. |
| The software cited | Each release is archived on Zenodo with its own DOI, and [10.5281/zenodo.24721718](https://doi.org/10.5281/zenodo.24721718) stands for all versions. `CITATION.cff` gives the citation. |

For a paper:

```python
h = ps.frame(columns, "2015-01-01", "2025-01-01",
             interval=timedelta(days=1), utc_offset=timedelta(hours=6))
ps.export(h, "paper_archive/", include_raw=True)
```

1. Install pointseries from a tagged release, not an editable checkout, so
   that `environment.json` names the exact commit:
   `uv add "pointseries @ git+https://github.com/rdpoor/pointseries@v0.1.0"`.
   Commit your own project's `uv.lock`.
2. Read `sources.md`. Leave out `include_raw` if any source's terms forbid
   passing on its raw responses; the archive then still lets a reader
   check and rebuild the result, and each manifest records the request
   that retrieves a response again.
3. Deposit the folder in a repository that issues a DOI, such as Zenodo.
   Edit the draft statement in `sources.md` into your data-availability
   statement, with that DOI. Cite pointseries, and every reference in
   `sources.md`.
4. Use `methods.md` as the basis of the data part of your methods section.
5. Cite pointseries by the DOI of the release you installed, so readers
   get the exact code: v0.1.0 is [10.5281/zenodo.24721719](https://doi.org/10.5281/zenodo.24721719).
   [10.5281/zenodo.24721718](https://doi.org/10.5281/zenodo.24721718) stands for all versions and
   always opens the latest; its Zenodo page lists every release with its
   DOI. `environment.json` records which release you used.

A reader repeats the result from the deposited folder:

```python
import json
from pathlib import Path

from pointseries import PointSeries, SiteRegistry

folder = Path("paper_archive")
with PointSeries(folder, SiteRegistry.from_yaml(folder / "sites.yaml")) as ps:
    h = ps.rebuild(json.loads((folder / "request.json").read_text()))
```

Then `sha256sum -c SHA256SUMS`, run in the folder, confirms that nothing in
it has changed since it was exported.

Limits to state in a paper, or to keep in mind:

- **Reproduce from the archive, not from the source.** Open-Meteo revises
  its most recent days (ERA5T, then ERA5) and can change which model
  serves a location, so fetching the same dates later may give different
  values. The archive holds the values that were used.
- **Re-running `fetch` on an archive's `raw/` is an audit, not the main
  route.** It is answered from the archive only for the same requests, so
  use the same sites, variables and dates. A response for data that was
  still provisional when fetched (the last few days) is keyed by the day it
  was fetched, so a later run asks the source for it again.
- **Results depend on library versions.** Resampling and interpolation run
  in pandas and NumPy, whose last digits can change between releases.
  `environment.json` records the versions used.
- **An editable install records no commit.** `environment.json` then names
  only the version, which does not pin the code.
- **`rebuild` needs the same adapters.** Built-in adapters are found by
  name. A `FileAdapter` is defined in your project's code, so deposit that
  code with the paper and pass the adapter to `PointSeries` as you did when
  fetching; the file itself is not read again.
- **Only the sources in the table below have built-in citations.** A
  `FileAdapter` cites whatever you declare.

The code is under the MIT licence (`LICENSE`), which journals' code
policies accept. `CITATION.cff` can also carry the author's ORCID iD
once there is one.

### Notebooks

Notebooks call the package and hold no fetching or cleaning logic of their
own. Use [marimo](https://marimo.io) for exploration, because its notebooks
are plain `.py` files that diff cleanly and re-run dependent cells
automatically, and [Quarto](https://quarto.org) for finished reports. Put
`h.provenance()` and `h.attributions()` under any published result, and
cite `h.citations()`.

### Data sources

| Dataset | Source | Variables | Licence | Commercial use |
|---|---|---|---|---|
| `open_meteo_archive` | Open-Meteo historical weather (ERA5-based), hourly | `temp_2m`, `ghi`, `dni`, `dhi`, `wind_speed_10m`, `wind_speed_100m`, `wind_direction_100m`, `precipitation`, `cloud_cover` | CC BY 4.0 | No (free tier) |
| a name you choose | `FileAdapter`: a CSV or Excel file you supply, at any interval | as you map them | as you declare | as you declare |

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
  quarantine/<dataset>/<key>-<time>.{bin,json}   responses that could not be parsed, with the error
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
  api.py             PointSeries session: fetch, series, frame, rebuild, export
  sites.py           Site, SiteRegistry
  variables.py       Kind, Variable, VariableCatalogue
  units.py           fixed unit table and convert()
  timeconv.py        TimeConvention, parse_utc, grid helpers, ISO durations and offsets
  schema.py          canonical columns, Quality, validate
  ratelimit.py       multi-window RateLimiter with a persisted call log
  retry.py           RetryPolicy: what to retry, how long to wait
  http.py            HttpClient: sync httpx, limiter + retry + timeout
  cache.py           RawCache: write-once, atomic, keyed by request; quarantine
  store.py           CleanStore: Parquet per series and year
  provenance.py      Licence, Manifest, citations, check_licences, provenance_table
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

---

## Licence

MIT. See [LICENSE](LICENSE).
