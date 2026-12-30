# ADR-003: The forecast API takes raw hourly history and computes features itself

- **Status:** Accepted
- **Date:** 2026-12-14

## Context

The demand models expect 20 engineered columns: lags, rolling means, seasonal lags, calendar terms and zone one-hot columns. A prediction API can either take those 20 columns from the caller, or take the raw signal and build the columns itself.

## Decision

`POST /v1/forecast/demand` takes the zone, the origin hour and the **168 hourly flow values** ending at the origin. The service builds the features with the same function training uses (`veltrix.features.demand.make_supervised`) and keeps the last row.

## Consequences

**Positive**

- **No training/serving skew.** There is one implementation of every feature. A test checks that the serving row equals the training row for the same history, value for value.
- Callers need no knowledge of model internals. A new model version with different features needs no client change, as long as 168 hours still cover them.
- Input validation happens on physical quantities (flow is not negative, the origin is on the hour, at most 25 % of hours are missing), where errors are easy to explain.

**Negative**

- A request carries 168 values instead of 20, which is still a few kilobytes.
- Building features costs about 17 ms per horizon. That is acceptable at this scale. A feature store would remove it if it ever mattered.

## Not done the same way: pump risk

`POST /v1/maintenance/pump-risk` takes the 10 daily condition features directly. Computing them needs 90 days of 15-minute readings from four sensors plus the maintenance log, which is far too much for one request body. In production those features would come from a scheduled feature job. That job was **not built**: Phase 7 has only the retraining and monitoring DAGs, and no pump model is in production. The API validates their ranges and the presence of every column. The same feature code then has to run in that job, which is the skew risk this ADR moves there.
