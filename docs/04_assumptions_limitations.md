# 04 — Assumptions and Limitations

**Status:** Draft v0.1 (Phase 0). This file is updated whenever an assumption changes.

## Assumptions

1. **The data is synthetic.** It is produced by a statistical generator with approximate physical couplings, not by a hydraulic solver.
2. **Tank mass balance is exact.** The level changes by net inflow minus outflow per time step.
3. **Pressure is approximate.** It is a baseline per zone minus a demand-dependent drop, plus noise. It is not solved across the network.
4. **Demand** follows daily and weekly cycles plus seasonal variation and noise.
5. **Leaks** are modelled as extra flow plus a local pressure drop, with randomised magnitude and duration.
6. **Pump degradation** is modelled as a gradual rise in vibration and temperature and a fall in efficiency before failure.

## Limitations

- **Model performance on simulated data is not evidence of real-world performance.** All reported metrics are labelled "simulated".
- Models may learn regularities of the generator rather than physics. We mitigate this with randomised scenario parameters and held-out parameter ranges at test time.
- There is no spatial pressure propagation, so leak localisation is limited to the zone level.
- Pump failures are rare by design, so metrics can have high variance and are reported with that caveat.

## Future realism improvements

- Evaluate EPANET (via WNTR) to replace approximate pressure with solved hydraulics.
- Validate against a public real-world dataset, if one with suitable licensing is available.
