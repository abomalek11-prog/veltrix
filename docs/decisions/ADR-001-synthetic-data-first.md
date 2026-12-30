# ADR-001: Start with a lightweight synthetic simulator

- **Status:** Accepted
- **Date:** 2026-12-13

## Context

VELTRIX needs labelled time-series data for demand, anomalies and pump failures. Real utility telemetry with reliable leak and failure labels is rarely public. A hydraulic solver (EPANET) adds realism but also setup complexity, before we even have a working pipeline.

## Decision

Build a configurable, seeded Python simulator first. Its approximate physical relationships are documented in `04_assumptions_limitations.md`. Ground-truth events are stored separately from telemetry.

## Consequences

**Positive**

- Full control over scenarios, and perfect ground truth for evaluation.
- Reproducible, because the same config and seed give the same dataset.
- Fast to iterate, so the ML lifecycle can be built early.

**Negative**

- Results do not demonstrate real-world accuracy.
- There is a risk that models learn the generator. Randomised scenarios reduce it a little. Held-out parameter ranges were planned and not built (docs/04).

**Revisit when** the MVP pipeline is stable, and EPANET/WNTR can be evaluated for measurable added value.
