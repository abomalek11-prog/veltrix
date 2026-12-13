# 03 — Data Model

**Status:** Draft v0.1 (Phase 0)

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
| `sensor_id` | category | FK → `sensors` (ISA-style tags: `FT`=flow, `PT`=pressure, `LT`=level, `JT`=power) |
| `metric` | category | `flow`, `pressure`, `tank_level`, `power` (`vibration` and `temperature` come with pump scenarios) |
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
| `type` | enum | `comm_loss` (implemented); `leak_gradual`, `leak_burst`, `pump_degradation`, `pump_failure`, `sensor_fault` (planned) |
| `asset_id` | string | Affected asset |
| `start`, `end` | datetime | `start` inclusive, `end` exclusive |
| `magnitude` | float | Scenario-specific (e.g., leak flow in m³/h) |

### `maintenance_log` (an operational record; it would exist in reality)

| Column | Type | Notes |
|--------|------|-------|
| `pump_id` | string | |
| `date` | date | |
| `action` | enum | `inspection`, `repair`, `replacement` |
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
  manifest.json              lineage: config + SHA-256, seed, git commit, row counts
  truth/
    scenario_events.parquet  labels only, never features
    state.parquet            true physical state, for evaluation/QA only, never features
```
