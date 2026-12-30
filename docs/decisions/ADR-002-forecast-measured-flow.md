# ADR-002: Forecast measured zone inflow, not true consumption

- **Status:** Accepted
- **Date:** 2026-12-13

## Context

The simulator knows true customer consumption. Sensors measure zone inflow = consumption + leaks + noise. Module A needs a target.

## Decision

The target is the hourly mean of **measured** zone inflow (`FT-<zone>`), using only `ok`-flagged readings.

## Consequences

**Positive**

- The model is trainable and deployable on real data. True consumption is unobservable in reality.
- It forecasts what operations need: the water the tank and pumps must actually supply, leaks included.
- No ground truth is used for training, so there is no simulator-only shortcut.

**Negative**

- Leaks are part of the target. A model with recent lags gradually learns a persistent leak as normal. Forecast residuals are therefore a weaker leak signal for Module B than residuals against true consumption would be.
- Sensor faults that pass validation (e.g. drift within range) contaminate the target.

**Revisited** when Module B was designed (docs/07): minimum-night-flow features were adopted, the leak-free forecasting model was not built, and Module B does not use forecast residuals. The options were: Options include a separate model trained on leak-free periods (identified from repair records, not simulator truth), and minimum-night-flow features.
