# KNMI live weather: the currently-correct way to fetch the latest 10-minute observations

Researched and tested live on 2026-11-16 (calls made at about 13:45 UTC with KNMI's published
anonymous key). Everything marked **[tested]** was run for real; **[docs]** is from KNMI's own
pages; **[unverified]** was not possible to confirm.

## TL;DR — the fix in two lines

1. The list call must ask for the newest file explicitly:
   `GET .../datasets/10-minute-in-situ-meteorological-observations/versions/1.0/files?maxKeys=2&orderBy=created&sorting=desc`.
   The current code (`algorithm.py` / `algorithm_service.py`, `get_live_weather_knmi`) sends
   `orderBy=created&begin=<today 00:00 UTC>&maxKeys=3` with the default ascending sort, which returns the
   **first three files of the day** (00:00, 00:10, 00:20 UTC) — so "live" weather is really the weather
   just after midnight UTC. **[tested: at 13:45 UTC the app's query returned `..._202611160000.nc`, `..._0010.nc`, `..._0020.nc`]**
2. Read every variable from the **nearest station that actually reports that variable** (in practice
   Schiphol `06240` for everything), selecting by station id — not "nearest station" by distance and not
   by array position. The nearest stations to most venues east/north of the centre (Muiden `06236`,
   Assendelft `06233`) report wind and visibility only, so temperature, rain and sunshine come back `NaN`. **[tested]**

Two more correctness bugs in the same function: `ss > 10` can never be true (`ss` is minutes of
sunshine in the 10-minute interval, range 0–10) and `R1H` is rainfall in the last **hour**, not the last 10 minutes.

## 1. Dataset

| Item | Value | Source |
|---|---|---|
| Dataset name | `10-minute-in-situ-meteorological-observations` | [dataset page](https://dataplatform.knmi.nl/dataset/10-minute-in-situ-meteorological-observations-1-0) |
| Version | `1.0` (published 2025-04-01, status onGoing) | same |
| Licence | CC BY 4.0 (attribute KNMI) | same |
| Format | NetCDF, one file per 10 minutes, `KMDS__OPER_P___10M_OBS_L2_YYYYMMDDHHMM.nc` (timestamp in UTC = **end** of the interval) | same + **[tested]** |
| Latency | file appears about 3–4 minutes after the interval ends (the 13:40 file was created 13:43:41 UTC) | **[tested]** |
| Archive | from 2012-01-01; not manually validated; missing observations may be back-filled for up to 7 days | dataset page |
| Predecessor | `Actuele10mindataKNMIstations` version 2 — deprecated 2025-07-01, no updates after 2025-09-29. KNMI says the migration is just the endpoint change to the new name + version `1.0`. | [deprecation notice](https://developer.dataplatform.knmi.nl/deprecation-Actuele10mindataKNMIstations-2) |

`tourist_flow/config.py` already has the right name/version/base URL. Note the URL shape is
`/datasets/{name}/versions/{version}/files` — the legacy code gets there by setting
`dataset_name = "<name>/versions"`, which works but is a trap.

## 2. Open Data API — the three calls

Base URL: `https://api.dataplatform.knmi.nl/open-data/v1` ([docs](https://developer.dataplatform.knmi.nl/open-data-api))

**Auth:** header `Authorization: <API_KEY>` — the key as-is, **no `Bearer` prefix**
([docs](https://developer.dataplatform.knmi.nl/open-data-api), [FAQ](https://developer.dataplatform.knmi.nl/faq)).
No header → HTTP 401 `{"error": "Authorization field missing"}` **[tested]**.

**Step 1 — list, newest first**

```
GET /datasets/10-minute-in-situ-meteorological-observations/versions/1.0/files
    ?maxKeys=2&orderBy=created&sorting=desc
```

| Param | Values | Notes |
|---|---|---|
| `maxKeys` | integer | number of files returned |
| `orderBy` | `filename` (default), `lastModified`, `created` | KNMI's own "latest file" example uses `created` |
| `sorting` | `asc` (default), `desc` | **must be `desc` to get the newest** |
| `begin` | filename or `+00:00` timestamp | "start listing after"; with ascending sort this gives the *oldest* matches |
| `nextPageToken` | token from the previous response | paging |

Response **[tested]**: `{"isTruncated": true, "resultCount": 2, "files": [{"filename": "KMDS__OPER_P___10M_OBS_L2_202611161340.nc", "size": 156247, "created": "2026-11-16T13:43:41+00:00", "lastModified": "2026-11-16T13:44:10+00:00"}, {...1330.nc, "size": 176052, ...}], "maxResults": 2, "nextPageToken": "..."}`

**Step 2 — get a temporary download URL**

```
GET /datasets/{name}/versions/{version}/files/{filename}/url
→ {"contentType": "application/x-netcdf", "size": "...", "lastModified": "...", "temporaryDownloadUrl": "https://knmi-kdp-datasets-eu-west-1.s3.eu-west-1.amazonaws.com/...signed..."}
```

**Step 3 — download** the pre-signed S3 URL with a plain GET (no auth header). The signature carries
`X-Amz-Expires=3600`, i.e. the URL is valid for one hour **[tested]**. Never log or commit this URL: it
embeds a temporary credential.

Response headers on the list call include `x-ratelimit-limit`, `x-ratelimit-remaining`,
`x-ratelimit-reset` (epoch seconds) **[tested]**, and `X-KNMI-Deprecation` when a dataset/feature is being
retired ([docs](https://developer.dataplatform.knmi.nl/open-data-api)) — worth logging as a warning.

## 3. Keys, limits, revocation

| Key | Rate limit | Quota | Lifetime |
|---|---|---|---|
| Registered (personal) | 200 requests/second | 1,000 requests/hour | "does not expire" |
| Anonymous (published on the docs page) | 50 requests/minute, **shared by all anonymous users** | 3,000 requests/hour, **shared** | about a year; the current one is "available till the 1st of August 2027" |
| Dataset bulk | 100 requests/second | number of files in the dataset | requested by e-mail, one-time download |

Sources: [Open Data API docs](https://developer.dataplatform.knmi.nl/open-data-api), [FAQ](https://developer.dataplatform.knmi.nl/faq).

- **Cost of one refresh = 3 requests** (list, url, download; only the first two count against the API quota). A
  10-minute cache therefore needs ≤ 12 API requests/hour per server process — far below either quota.
- **Anonymous key is unreliable for a public demo**: the quota is shared with every other anonymous user
  (while testing, `x-ratelimit-remaining` was 1,251 of 3,000 at one moment and 2,991 at another) and the
  key is replaced yearly, so an app that hard-codes it breaks every August. Use it only as a documented fallback.
- **Getting a personal key**: register on the [Developer Portal](https://developer.dataplatform.knmi.nl/), open the API
  Catalog, "Request an API key" for the *Open Data API*. The key is shown **once**; the Catalog afterwards
  only shows a short hash, which is not the key ([FAQ](https://developer.dataplatform.knmi.nl/faq)).
- **Keys are per API**: an Open Data key does not work on EDR and vice versa. A wrong/expired key gives
  HTTP 403 `{"error": "Access to this API has been disallowed"}` **[tested with the anonymous key on EDR]**.
- **Revocation / rotation**: there is no self-service rotate button. Per the FAQ, if a key is lost (or leaked)
  you contact KNMI (`opendata@knmi.nl`) to have it revoked, and you can request a new key only after the old
  one is revoked. So: if the personal key in this repo's history was ever committed, e-mail KNMI to revoke
  it, then request a new one — rewriting git history alone does not make the old key safe.
- **429**: back off and increase the wait on each further 429 ([FAQ](https://developer.dataplatform.knmi.nl/faq)).
- **Fair use**: KNMI states that "excessive polling of the Open Data API to check for new files" is abuse, and
  the FAQ says not to poll more often than the dataset updates (here: every 10 minutes). For push delivery there is
  an MQTT [Notification Service](https://developer.dataplatform.knmi.nl/notification-service)
  (`mqtt.dataplatform.knmi.nl:443` over WebSockets, topic
  `dataplatform/file/v1/10-minute-in-situ-meteorological-observations/1.0/created`, API key as the MQTT password) —
  overkill for a Streamlit demo; a 10-minute `st.cache_data(ttl=600)` is the right tool.
- **Never ship the key to a browser** ("Anything you ship to a browser or a device is public" — FAQ). Streamlit
  runs server-side, so `st.secrets["KNMI_API_KEY"]` / an environment variable is fine.

## 4. NetCDF contents (inspected from the real 13:30 and 13:40 UTC files of 2026-11-16)

Dimensions: `station` × `time` (time length 1). 99 variables. `station` is a **string** WMO id such as
`"06240"`; companion variables `stationname`, `lat`, `lon`, `height`, `wsi`. Missing values are `NaN`.
`time` = seconds since 1950-01-01, UTC, end of the interval.

| Need | Variable | Units | Long name in file | Notes |
|---|---|---|---|---|
| Temperature | `ta` | °C | Air Temperature 1 Min Mean | `tx`/`tn` are max/min, not a substitute |
| Rain intensity now | `rg` | mm/h | Precipitation Intensity (Rain Gauge) Mean | 10-minute amount = `rg / 6` |
| Rain intensity (alt.) | `pg` | mm/h | Precipitation Intensity (Present Weather Sensor) Mean | reported by more stations (42 vs 36) |
| Rain duration | `dr` / `pr` | s | Precipitation Duration (Rain Gauge) / (Present Weather Sensor) | 0–600 s per interval; good "is it raining" flag |
| Rain last hour | `R1H` | mm | Rainfall in last Hour | **hourly sum**, not 10-minute; also `R6H`, `R12H`, `R24H`, `D1H` (min) |
| Wind speed | `ff` | m/s | Wind Speed at 10 m Mean | ×3.6 for km/h |
| Wind gust | `gff` | m/s | Wind Gust at 10 m Maximum | 10-minute max gust; `fx` = "Maximum last Interval" (≥ `gff` in the samples, fewer stations: 50 vs 57–69) |
| Wind direction | `dd` | ° | Wind Direction Mean | |
| Sunshine | `ss` | **min** | Sunshine Duration | minutes of sun in the 10-minute interval, **0–10** (a station reported exactly 10.0). `ss > 10` is never true; use e.g. `ss >= 5` (`SUNNY_MIN_MINUTES` in `config.py`) and treat night as not sunny |
| Global radiation | `qg` | W/m² | Global Solar Radiation Mean | usable as a sunshine proxy where `ss` is missing |
| Visibility | `vv` | m | Horizontal Visibility Mean | metres, not a code table; clear-air values are large (82,800–99,900 m at Schiphol) |
| Cloud cover | `n` | okta | Total Cloud Cover | 8 = overcast (value 8 observed at Schiphol); coding of "sky obscured" not checked |
| Present weather | `ww` | code | WaWa Weather Code | WMO 4680 automatic-station code |
| Humidity / dew point / pressure | `rh`, `td`, `pp` | %, °C, hPa | | |

### Which Amsterdam-area stations report what **[tested]**

Distances are from Dam Square. "–" = `NaN` in both sample files.

| Station | id | km | `ta` | rain (`rg`,`R1H`,`dr`) | `pg`/`pr` | wind (`ff`,`gff`) | `ss` | `vv` | `n` |
|---|---|---|---|---|---|---|---|---|---|
| **Schiphol Airport** | `06240` | 9.4 | yes | yes | yes | yes | yes | yes | yes |
| Muiden | `06236` | 14.2 | – | – | `pg` only | yes | – | yes | – |
| Assendelft | `06233` | 16.6 | – | – | `pg` only | yes | – | yes | – |
| Nieuw-Vennep | `06237` | 21.2 | – | – | `pg` only | yes | – | yes | – |
| Wijk aan Zee | `06257` | 24.5 | yes | yes | – | – | yes | – | – |
| IJmuiden | `06225` | 24.9 | – | – | – | yes | – | – | – |
| Berkhout | `06249` | 30.6 | yes | yes | yes | yes | yes | – | – |
| De Bilt | `06260` | 36.2 | yes | yes | yes | yes | yes | – | yes |

Consequences for this project:

- **Schiphol `06240` is the only complete station near Amsterdam.** Hard-code it as the default and fall
  back to De Bilt `06260` or Berkhout `06249` per variable when a value is `NaN`.
- "Nearest station to the venue" is wrong for this network: for Muiderslot/Pampus the nearest is Muiden and
  for Zaanse Schans it is Assendelft — both wind/visibility only. And one city-wide reading is the honest
  resolution anyway: there is no KNMI station inside Amsterdam.
- **The station list changes between files.** The newest file had 58 stations and the previous one 70,
  because late-reporting stations are appended after creation (the 13:30 file was last modified at 13:43:38,
  ten minutes after it was created; sizes 156 KB vs 176 KB). Always select `station == "06240"`; if the
  station or a value is missing in the newest file, use the second-newest (that is why `maxKeys=2`).
- Do not write the download to a fixed `temp_weather.nc` in the working directory (current code): concurrent
  Streamlit sessions overwrite each other and Community Cloud's filesystem is ephemeral. Open from memory
  or a `tempfile`.

## 5. Minimal Python (matches the tested calls)

```python
"""Latest KNMI 10-minute observation for Amsterdam (Schiphol), with per-variable fallback."""
from __future__ import annotations
import math
import netCDF4
import requests
import xarray as xr

BASE = "https://api.dataplatform.knmi.nl/open-data/v1"
DATASET, VERSION = "10-minute-in-situ-meteorological-observations", "1.0"
STATIONS = ["06240", "06260", "06249"]          # Schiphol, then De Bilt, then Berkhout
TIMEOUT = 10


def _latest_files(key: str, n: int = 2) -> list[str]:
    r = requests.get(
        f"{BASE}/datasets/{DATASET}/versions/{VERSION}/files",
        headers={"Authorization": key},                      # no "Bearer"
        params={"maxKeys": n, "orderBy": "created", "sorting": "desc"},
        timeout=TIMEOUT,
    )
    r.raise_for_status()                                     # 401 no key, 403 wrong key, 429 slow down
    return [f["filename"] for f in r.json()["files"]]


def _open(key: str, filename: str) -> xr.Dataset:
    r = requests.get(
        f"{BASE}/datasets/{DATASET}/versions/{VERSION}/files/{filename}/url",
        headers={"Authorization": key}, timeout=TIMEOUT,
    )
    r.raise_for_status()
    blob = requests.get(r.json()["temporaryDownloadUrl"], timeout=TIMEOUT).content
    nc = netCDF4.Dataset("knmi-inmemory.nc", memory=blob)    # parse in memory: no temp file on disk
    return xr.open_dataset(xr.backends.NetCDF4DataStore(nc)).load()


def _value(datasets: list[xr.Dataset], var: str) -> float | None:
    for ds in datasets:                                      # newest file first
        ids = [str(s) for s in ds["station"].values]
        for st in STATIONS:
            if st in ids and var in ds:
                v = float(ds[var].isel(station=ids.index(st), time=-1))
                if not math.isnan(v):
                    return v
    return None


def latest_weather(key: str) -> dict:
    datasets = [_open(key, f) for f in _latest_files(key)]
    get = lambda v: _value(datasets, v)
    ff, gust, ss, rg = get("ff"), get("gff"), get("ss"), get("rg")
    return {
        "observed_utc": str(datasets[0]["time"].values[-1]),
        "temperature_c": get("ta"),
        "rain_mm_per_h": rg,                                  # 10-minute amount = rg / 6
        "rain_last_hour_mm": get("R1H"),
        "is_raining": (get("dr") or 0) > 0 or (rg or 0) > 0,
        "wind_kmh": None if ff is None else ff * 3.6,
        "gust_kmh": None if gust is None else gust * 3.6,
        "sunshine_min_of_10": ss,
        "is_sunny": ss is not None and ss >= 5,
        "visibility_m": get("vv"),
        "source": "KNMI 10-minute observations (CC BY 4.0)",
    }
```

In Streamlit wrap it as `@st.cache_data(ttl=600, show_spinner=False)` so all visitors share one fetch per
10 minutes, and catch exceptions to fall back to Open-Meteo (below) and then to a neutral default — always
showing the source and observation time in the UI.

What was actually run: the two HTTP calls with these exact parameters, and the parsing half
(`netCDF4.Dataset(memory=...)` → `xr.backends.NetCDF4DataStore` → `_value`) against the real 13:40 and
13:30 UTC files using the project's own `.venv` (xarray 2025.12.0, netCDF4 1.7.4). It returned
`ta=7.9, rg=0.0, R1H=0.023, dr=0.0, ff=7.92, gff=12.37, ss=0.0, vv=82800.0` for Schiphol. The function as
a whole (HTTP + parse in one go) was not run end to end, and it has no retry/back-off yet.

## 6. Is the EDR API simpler?

Conceptually yes; practically not for this project.

- EDR base: `https://api.dataplatform.knmi.nl/edr/v1/collections/10-minute-in-situ-meteorological-observations`
  ([docs](https://developer.dataplatform.knmi.nl/edr-api)). One request returns CoverageJSON for one station:
  `GET .../locations/0-20000-0-06240?datetime=<start>/<end>&parameter-name=ta,ff,gff,rg,ss,vv`
  (location ids are WIGOS ids: `0-20000-0-` + the 5-digit station id; `datetime` is an ISO-8601 instant or
  `start/end` interval). No NetCDF dependency, no three-step dance, ~1 kB instead of ~170 kB. **[docs; request not run — see next point]**
- It needs a **separate registered EDR key**. The published anonymous key is rejected with HTTP 403
  "Access to this API has been disallowed" **[tested]**. Registered EDR limits: 200 requests/second, 1,000 requests/hour **[docs]**.
- Recommendation: keep the Open Data file route as the primary path (works with both personal and
  anonymous keys, already implemented, one file covers every station), and treat EDR as an optional later
  simplification that would let the project drop `netcdf4`/`xarray` from the deployed app.

## 7. No-key fallback: Open-Meteo

Tested call (returned HTTP 200 without any key on 2026-11-16):

```
https://api.open-meteo.com/v1/forecast?latitude=52.37&longitude=4.89
  &current=temperature_2m,precipitation,rain,wind_speed_10m,wind_gusts_10m,weather_code,is_day,cloud_cover
  &minutely_15=sunshine_duration,visibility&forecast_minutely_15=4&past_minutely_15=1
  &models=knmi_seamless&timezone=Europe%2FAmsterdam
```

- `current` block **[tested]**: `temperature_2m` °C, `precipitation`/`rain` mm (sum over the 900 s interval),
  `wind_speed_10m` and `wind_gusts_10m` **km/h** (no conversion needed), `weather_code` (WMO), `is_day`, `cloud_cover` %.
  `minutely_15`: `sunshine_duration` in **seconds** per 15 minutes (0–900), `visibility` in m.
- `models=knmi_seamless` uses KNMI HARMONIE-AROME (2 km Netherlands, hourly runs) blended with ECMWF
  ([Open-Meteo KNMI docs](https://open-meteo.com/en/docs/knmi-api)). This is **model output, not a station
  observation** — label it "Open-Meteo (model)" in the UI, do not present it as measured.
- Terms ([open-meteo.com/en/terms](https://open-meteo.com/en/terms)): free tier is for **non-commercial** use,
  no API key, under 10,000 calls/day, 5,000/hour, 600/minute; data licensed CC BY 4.0 (attribute Open-Meteo, and
  KNMI as the model source). Non-commercial examples include private/non-profit sites without ads or
  subscriptions and educational content, so a portfolio demo fits. Limits are per IP *and* app, and the terms
  warn that shared-IP hosts hit limits sooner (they name Vercel, Netlify, Render; Streamlit Community Cloud is
  likewise shared egress) — so cache for 10–15 minutes here too.
- Suggested resolution order in the app: KNMI personal key → Open-Meteo (no key) → manual sliders / neutral
  default, with the source always displayed. That makes the public demo work with **zero secrets**.

## 8. Checklist for the code change

- [ ] `params={"maxKeys": 2, "orderBy": "created", "sorting": "desc"}`; drop `begin`.
- [ ] Select station by id (`"06240"`), per-variable fallback, `NaN` → next station / previous file.
- [ ] `is_sunny = ss >= SUNNY_MIN_MINUTES` (0–10 scale); rain from `rg`/`dr`, keep `R1H` only as "last hour".
- [ ] Gust from `gff` (fallback `fx`), convert m/s → km/h once.
- [ ] `timeout=` on every request; handle 401/403/429 distinctly in logs; never log the key or the signed URL.
- [ ] Cache 10 minutes; no fixed temp filename; report `observed_utc` and `source` to the UI.
- [ ] Key only from env / `st.secrets`; anonymous key not committed (it expires 2027-08-01 and is shared).
- [ ] Unit test with a small saved `.nc` fixture (synthetic or a real CC BY 4.0 KNMI file with attribution).
