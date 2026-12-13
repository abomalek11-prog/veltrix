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

| Column | Type | Notes |
|--------|------|-------|
| `timestamp` | datetime (naive, network local time) | 15-minute resolution in the MVP; DST is ignored for now |
| `sensor_id` | string | FK → Sensor |
| `metric` | enum | `flow`, `pressure`, `tank_level`, `vibration`, `temperature`, `power` |
| `value` | float \| null | null = missing reading |
| `quality_flag` | enum | `ok`, `missing`, `out_of_range`, `stuck` |

`quality_flag` is set by our **validation rules**, not copied from the simulator's ground truth. That makes it a legitimate input: the same rules can run in production. Long format means new sensors or metrics need no schema change. It is pivoted to wide format for modelling.

### `scenario_events` (ground truth; never a model input)

| Column | Type | Notes |
|--------|------|-------|
| `event_id` | string | |
| `type` | enum | `leak_gradual`, `leak_burst`, `pump_degradation`, `pump_failure`, `sensor_fault`, `comm_loss` |
| `asset_id` | string | Affected asset |
| `start`, `end` | datetime | |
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
