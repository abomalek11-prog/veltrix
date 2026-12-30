# 16 — Operations dashboard

**Status:** Phase 9. One page shows the state of the simulated network hour by hour: map, alarms, forecasts, equipment and data quality. It replays stored model results, and when the API serves it, it also asks the live models.

![The dashboard during the pipe burst in zone Z2](assets/dashboard.jpg)

## 1. Run it

```powershell
start dashboard/index.html              # replay: no installation, no server

python -m veltrix.serving.bundle        # live: the API serves the page and answers it
$env:VELTRIX_MODEL_BUNDLE = "dist/model-bundle"
python -m veltrix.serving               # http://127.0.0.1:8000/dashboard/
```

`python dashboard/build_data.py` rebuilds the embedded data (needs the DVC data and a model bundle).

## 2. What is on the page

| Area | Shows | Source |
|------|-------|--------|
| Header row | Active leak alarms, network demand against the same hour last week, water in storage, pumps running, sensors trusted, forecast error of the last 24 h | Computed in the page from the series below |
| Network map | Source, four pumps, two tanks, four zones. Pipe width follows flow, tank fill follows level, a small mark per sensor | `configs/simulator.yaml` and validated telemetry |
| Time control and lanes | Ten days, one step per hour. Lanes mark alarm episodes and hours in which a sensor was not trusted | Leak detector, validation flags (docs/05) |
| Zone panel | Measured demand with both forecasts, leak score against its threshold, pressure range, flow distribution, the last 24 hours as a table | Production models |
| Equipment | Per pump: flow, power, vibration, temperature. Per tank: level, volume, outflow | Validated telemetry |

The window is the same as on the demo page: 4 to 13 April 2029 of the 6-year dataset, in the test year that no model or threshold was fitted on.

## 3. Decisions

| Decision | Why |
|----------|-----|
| One HTML file, no framework, no build step, no external request | It opens from disk and from any static host, and nothing can break by a dependency update. The cost: about 550 lines of plain HTML, CSS and JavaScript in one file that a larger product would split into components. |
| The data comes from `demo/build_data.py` | Two pages that show the same models must not compute them twice. A test compares the embedded results of both pages. |
| **It shows nothing it cannot measure** | The reference design had tiles for water quality and non-revenue water. The simulator has no quality sensors and no customer meters, so those tiles do not exist. The page says so at the bottom. |
| **No pump failure risk** | The model failed its quality gate (docs/09), so it has no production version. The pump cards show sensor readings only, and the page states the reason with the numbers. |
| A forecast is drawn only where it was already known | At hour *t* the 24 h line reaches *t* + 24, the 1 h line *t* + 1, and the measured line stops at *t*. The page never shows a value from its own future. |
| No forecast band | The models give point forecasts. Prediction intervals are an open item (docs/06); a drawn band would be invented. |
| An untrusted reading is not shown as a number | Where validation flagged a sensor, the card shows the flag (`stuck`, `missing`) instead of the value. |
| "What really happened" is a switch, off by default | The simulator's truth is not available to an operator. It is there to judge the alarms: with it on, the gradual leak in Z1 is seen to start five days before its alarm. |
| Status is never colour alone | Alarm, warning and normal each have their own shape and a word. The three series colours were checked for colour-vision deficiency on the dark surface. |

## 4. Live mode

When the API serves the page (`/dashboard/`, same origin), the page sends the selected zone and hour to `POST /v1/forecast/demand` and `POST /v1/leak/check`, with the same history a real client would have: 168 and 888 hourly values ending at that hour. It shows the answer next to the stored value, with the model version and the response time.

- The page is then a client of the API like any other. It uses no private access.
- For an hour without a trusted reading the page does not call: the API would answer 422 (docs/11).
- The page sends flows rounded to 0.1 m³/h, so a small difference from the stored value can appear and is shown as Δ.
- Opened from disk or from another host, the page does not try to reach an API.

## 5. Tests ([`tests/dashboard`](../tests/dashboard/test_dashboard_page.py))

The embedded data is checked against its sources: the model results equal those of the demo page, the network equals the simulator configuration, the headline numbers equal the committed reports and the gate limit, the history is long enough for a live call, the page loads nothing from the internet, no pump risk appears while there is no production model, and the API serves the page at the address the page expects.

## 6. Verification

Checked on 2026-12-29 in a browser, with the production models demand-h1 v4, demand-h24 v4 and leak-detector v2:

| Check | Result |
|-------|--------|
| Replay from a static server | Renders at 1440 px and at 375 px without horizontal scrolling, no console error |
| Pipe burst in Z2 (8 April, 15:00, 35 m³/h) | Alarm in the hour it starts; the 1 h forecast error of the last 24 h rises to 3.9 % |
| Stuck temperature sensor on P3 from 12 April | "27 of 28 sensors trusted", the reading is replaced by its flag |
| Live mode, 5 zone-hours | Forecasts equal the stored values in every case. Leak score equal in 3 of 4, one differed by 0.02 because of the rounded input. One hour without a reading was correctly not sent. Response times 14 to 77 ms on the laptop. |

## 7. Not yet

- **It is a replay.** Nothing streams. A live system needs a store for telemetry; the API is stateless and gets its history from the caller (ADR-003).
- **The page is not in the container image**, so the Kubernetes deployment does not serve it.
- **No login.** Like the API, it is for localhost.
- **No alarm handling.** An operator cannot acknowledge an alarm or record what was found, so the detector gets no feedback.
- **Fixed layout of the map.** The positions of four zones are written in the page. A real network needs coordinates.
- **Not tested with a screen reader**, and the charts have a table only for the selected zone.

## 8. Interview answer

> "The dashboard is one static page with the data embedded, so anyone can open it without installing anything, and the same page becomes a live client when the API serves it: it sends each hour to the real endpoints and shows the answer next to the stored result with the model version. The rule I held to is that the page shows nothing it cannot measure. The design I started from had tiles for water quality and non-revenue water, but the simulator has no such sensors, so they are not there. The pump model failed its quality gate, so the page shows pump sensors and says why there is no risk score. And a forecast line only reaches as far as it was known at that hour."
