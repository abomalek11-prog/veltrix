# 03 — Data Model

**Status:** written in Phase 0, before the build, and kept as written. The last section lists where the build differs.

## 1. Entities

```
Source --> Pump --> Pipe --> Tank --> Zone --> Consumption
                ^               ^          ^
              Sensor          Sensor     Sensor
```

| Entity | Key properties |
|--------|----------------|
| Source | `source_id`, capacity (m³/h) |
| Pump | `pump_id`, rated flow, rated head, install date, location |
| Pipe | `pipe_id`, from/to node, length, diameter |
| Tank | `tank_id`, capacity (m³), min/max operating level |
| Zone | `zone_id`, type (residential / commercial / industrial), population served |
| Sensor | `sensor_id`, `asset_id` (exactly one), metric, sampling interval |

## 2. Tables

### `telemetry` (model inputs; long format)

Raw telemetry, exactly as the simulator's sensor layer emits it:

| Column | Type | Notes |
|--------|------|-------|
| `timestamp` | datetime (naive, network local time) | 15-minute resolution in the MVP; DST is ignored for now |
| `sensor_id` | category | FK → `sensors` (ISA-style tags: `FT`=flow, `PT`=pressure, `LT`=level, `JT`=power, `VT`=vibration, `TT`=temperature) |
| `metric` | category | `flow`, `pressure`, `tank_level`, `power`, `vibration`, `temperature` |
| `value` | float \| null | null = missing reading (dropout or communication outage) |

`quality_flag` is **not** in raw telemetry. It is added by our **validation layer** (`ok`, `missing`, `out_of_range`, `stuck`), using rules that can also run on real production data. It is never copied from simulator ground truth. Long format means new sensors or metrics need no schema change; data is pivoted to wide format for modelling.

### `sensors` (metadata)

| Column | Notes |
|--------|-------|
| `sensor_id` | e.g. `PT-Z1` |
| `asset_id` | The site the sensor sits on. A communication outage silences every sensor of a site. |
| `asset_type` | `tank`, `pump`, `zone` |
| `metric`, `unit` | |

### `scenario_events` (ground truth; never a model input)

| Column | Type | Notes |
|--------|------|-------|
| `event_id` | string | |
| `type` | enum | `leak_gradual`, `leak_burst`, `pump_degradation`, `pump_failure`, `sensor_stuck`, `sensor_drift`, `comm_loss` |
| `asset_id` | string | Affected asset: zone for leaks, pump for pump events, **sensor_id** for sensor faults, site for `comm_loss` |
| `start`, `end` | datetime | `start` inclusive, `end` exclusive |
| `magnitude` | float | Leaks: peak leak flow (m³/h). `sensor_drift`: signed final drift as a fraction of the sensor's mean \|value\|. Otherwise null. |

### `maintenance_log` (an operational record; it would exist in reality)

| Column | Type | Notes |
|--------|------|-------|
| `pump_id` | string | |
| `date` | date | |
| `action` | enum | `inspection`, `repair` |
| `failure` | bool | Whether this entry records a failure |

Past maintenance entries are valid features (an operator knows them). Using them for training requires a point-in-time join: only entries **before** the prediction time.

## 3. Label derivation (Phase 2)

Labels are built from `scenario_events` per task:

- **Module B:** is timestamp *t* within an event window, and of which type?
- **Module C:** does a `pump_failure` event start within (t, t + 7 days]?

## 4. Dataset files on disk

Produced by `python -m veltrix.simulator --config <yaml> --out <dir>`:

```
<dir>/
  telemetry.parquet          model inputs
  sensors.parquet            sensor metadata
  maintenance_log.parquet    operational records (point-in-time joins only)
  manifest.json              lineage: config + SHA-256, seed, git commit, row counts
  truth/
    scenario_events.parquet  labels only, never features
    state.parquet            true physical state (incl. consumption, leak flow, pump health), for evaluation/QA only, never features
```

### A note on `pump_degradation` and censoring

A `pump_degradation` event runs from degradation onset to failure. If the simulation ends before the failure, the event is cut at the horizon and has no matching `pump_failure`. That is **right-censoring**: we know the pump was degrading but not when it would have failed. Labels and evaluation must treat censored windows explicitly, not as "no failure".

## As built (Phase 10 review)

The entity table in section 1 is the Phase 0 sketch. The simulator has no Source or Pipe entity and no pipe network graph (docs/04), and it does not store install dates, locations, population served or a sampling interval per sensor. A sensor row has `sensor_id`, `asset_id`, `asset_type`, `metric` and `unit`. Module B labels say whether a leak is active, not which type of anomaly it is. Sections 2 and 4 match the files.
