# 04 — Assumptions and Limitations

**Status:** Draft v0.1 (Phase 0). This file is updated whenever an assumption changes.

## Assumptions

1. **The data is synthetic.** It is produced by a statistical generator with approximate physical couplings, not by a hydraulic solver.
2. **Tank mass balance is exact.** The level changes by net inflow minus outflow per time step.
3. **Pressure is approximate.** Zone pressure = elevation head + tank water level − friction loss. Friction scales with flow^1.852 (the Hazen-Williams exponent). Pressure is not solved across the network: each zone is fed by one tank through one equivalent pipe.
3a. **Pumps** run at their rated flow when ON (no pump curve yet) and are controlled by tank level with hysteresis (start/stop thresholds). Power = ρ·g·Q·H/η.
3b. **The analysis is demand-driven (DDA):** zones receive their full demand whenever the tank has water, regardless of pressure. A pressure-driven model (PDA), where low pressure reduces delivered flow, is not implemented.
4. **Demand** follows daily and weekly cycles plus seasonal variation and noise.
5. **Leaks** are modelled as extra flow plus a local pressure drop, with randomised magnitude and duration.
7. **Sensors** add Gaussian relative and absolute error, a low-value cutoff (flow/power read 0 near zero), and quantisation to a fixed resolution. Errors are independent over time: no sensor drift or bias yet (planned as `sensor_fault` scenarios).
8. **Missing data** has two mechanisms: isolated random dropouts (independent per reading), and communication outages per site (Poisson arrivals, exponential durations) that silence all of a site's sensors. Outages are recorded in `scenario_events` as `comm_loss`.
6. **Pump degradation** is modelled as a gradual rise in vibration and temperature and a fall in efficiency before failure.

## Limitations

- **Model performance on simulated data is not evidence of real-world performance.** All reported metrics are labelled "simulated".
- Models may learn regularities of the generator rather than physics. We mitigate this with randomised scenario parameters and held-out parameter ranges at test time.
- There is no spatial pressure propagation, so leak localisation is limited to the zone level.
- Pump failures are rare by design, so metrics can have high variance and are reported with that caveat.
- The standby pump (P2) almost never runs in normal operation. Real utilities often rotate duty pumps to balance wear. This is not modelled yet, and it matters for Module C because a pump with no running hours produces little degradation signal.
- No valves, no pipe network graph, and no transient (water-hammer) effects.

## Future realism improvements

- Evaluate EPANET (via WNTR) to replace approximate pressure with solved hydraulics.
- Validate against a public real-world dataset, if one with suitable licensing is available.
