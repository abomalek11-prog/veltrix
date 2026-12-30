# 04 — Assumptions and Limitations

**Status:** written in Phase 0, last revised in the Phase 10 review ([docs/17](17_final_review.md)).

## Assumptions

1. **The data is synthetic.** It is produced by a statistical generator with approximate physical couplings, not by a hydraulic solver.
2. **Tank mass balance is exact.** The level changes by net inflow minus outflow per time step.
3. **Pressure is approximate.** Zone pressure = elevation head + tank water level − friction loss. Friction scales with flow^1.852 (the Hazen-Williams exponent). Pressure is not solved across the network: each zone is fed by one tank through one equivalent pipe.
3a. **Pumps** run at their rated flow when ON (no pump curve yet) and are controlled by tank level with hysteresis (start/stop thresholds). Power = ρ·g·Q·H/η.
3b. **The analysis is demand-driven (DDA):** zones receive their full demand whenever the tank has water, regardless of pressure. A pressure-driven model (PDA), where low pressure reduces delivered flow, is not implemented.
4. **Demand** follows daily and weekly cycles plus seasonal variation and noise.
5. **Leaks** are extra outflow inside a zone, downstream of the zone inlet meter, so tank outflow and the zone flow meter see them but consumption does not. The pressure drop emerges from higher pipe friction. Gradual leaks ramp up linearly then persist until repair; bursts appear at full size. Leak flow is constant, not pressure-dependent (real leaks follow an orifice law, Q ∝ p^0.5–1.5).
6. **Pump degradation**: health falls as 1 − progress² (accelerating P-F curve) over a random period, then the pump fails and is unavailable during repair, after which it is as new (renewal process). Vibration, bearing temperature (1-hour thermal lag) and power per unit flow rise with wear, and are visible only while the pump runs. Degradation progresses in calendar time, not running hours. Pump stations rotate duty/standby roles weekly.
7. **Sensors** add Gaussian relative and absolute error, a low-value cutoff (flow/power read 0 near zero), and quantisation to a fixed resolution. Faults: `sensor_stuck` (output frozen, exactly constant) and `sensor_drift` (bias growing linearly to a random fraction of the sensor's mean value).
8. **Missing data** has two mechanisms: isolated random dropouts (independent per reading), and communication outages per site (Poisson arrivals, exponential durations) that silence all of a site's sensors. Outages are recorded in `scenario_events` as `comm_loss`.

## Limitations

- **Model performance on simulated data is not evidence of real-world performance.** All reported metrics are labelled "simulated".
- Models may learn regularities of the generator rather than physics. Scenario parameters (leak size, duration, start time) are drawn at random, which helps a little. Held-out parameter ranges at test time were planned and **not built**: every dataset comes from the same `configs/simulator.yaml` and the splits are by time only, so no result here shows that a model works on a network it was not tuned on.
- There is no spatial pressure propagation, so leak localisation is limited to the zone level.
- The pump failure rate (1.5 per pump per year) is deliberately **higher than real fleets** (~0.2–0.5) to obtain enough failures. Even so, two simulated years contain only ~9 failures, so Module C uses a 10-year dataset (56 failures, 9 of them in the test period); its metrics still have high variance. Base rates in this data are not realistic.
- Pump failures are independent, so two pumps of a station can be down at once (a "double failure"). The tank then drains and customers lose supply. This is realistic, but emergency measures (temporary pumps, valve re-routing) are not modelled.
- Leak events cover ~2% of supplied water. Real non-revenue water is often 10–30%, largely unreported background leakage, which is not modelled as a baseline.
- No valves, no pipe network graph, and no transient (water-hammer) effects.
- Measurement noise is Gaussian and can make physically non-negative signals (e.g. vibration RMS) read slightly negative. Real instruments clamp at 0. Validation flags these as `out_of_range` (1 such reading in `sim_v1`).

## Future realism improvements

- Evaluate EPANET (via WNTR) to replace approximate pressure with solved hydraulics.
- Validate against a public real-world dataset, if one with suitable licensing is available.
