# Agent lab, week 2: Stress and failure criteria for intact rock

Book: Chapter 8, In-Situ Stress; Chapter 11, Stress, Strain and Intact Rock Behaviour.

You are the agent. Each request below is one an engineer could send. Answer it as the book agent must:

1. Every number you report comes from a tool call. You may convert units and copy values; you may not
   compute anything else yourself.
2. Read each request carefully. Some contain a trap that a literal reading falls into. Some cannot be
   answered as asked: if the method does not apply or the request contradicts itself, the status is
   `infeasible`; if a necessary input is missing, it is `needs_clarification`. Do not guess an input.
3. Fill in the JSON block under each request: the status, the reported values (for `done`), and a one-line
   note giving your reason. Leave the first line of each block as it is.

Before you start, in PowerShell from the RSE3010 folder (macOS or Linux: `export GEO_AGENT_AUDIT=...`):

```powershell
$env:GEO_AGENT_AUDIT = "Agent Lab\work\week02-audit.jsonl"
python "Agent Lab\lab.py" tools 2
```

Find a tool, read its description, run it:

```powershell
python -m geo_platform.agent list --query "plastic radius"
python -m geo_platform.agent describe ccm_ground_reaction
python "Agent Lab\lab.py" call ccm_ground_reaction p0_mpa=16.9 a_m=4.75 nu=0.25 em_gpa=5.5 phi_deg=32 c_mpa=1.2
```

Quote a list argument: `"encountered_lengths_m=[60,90,80,70]"`. When you finish:

```powershell
python "Agent Lab\lab.py" score "Agent Lab\work\week02.md" --audit "Agent Lab\work\week02-audit.jsonl"
```

## Request 1

> Estimate the stress ratio k with Sheorey's thermo-elastic relation for a tunnel at a depth of 1.2 km in a rock mass whose horizontal deformation modulus is 20 GPa, and the corresponding horizontal stress for an overburden unit weight of 27 kN/m3.

Report (when the status is `done`):

- `k`: stress ratio (-)
- `sigma_h_mpa`: horizontal stress (MPa)

```json answer c08-sheorey-km
{
  "status": "",
  "result": {
    "k": null,
    "sigma_h_mpa": null
  },
  "note": ""
}
```

## Request 2

> Intact marble has sigma_ci = 125 MPa and m_i = 9. Using the intact Hoek-Brown criterion with compression positive, what major principal stress at failure corresponds to a minor principal stress of -20 MPa?

Report (when the status is `done`):

- `sigma1_f_mpa`: major principal stress at failure (MPa)

```json answer c11-marble-tensile-confinement
{
  "status": "",
  "result": {
    "sigma1_f_mpa": null
  },
  "note": ""
}
```

## Request 3

> When the in-situ stress is stated as a range, which bound of the horizontal stress governs the check for tensile zones in the crown of a circular tunnel: the lower bound or the upper bound?

Report (when the status is `done`):

- `bound`: one of: lower, upper

```json answer c08-bound-crown-tension
{
  "status": "",
  "result": {
    "bound": null
  },
  "note": ""
}
```

## Request 4

> At 300 m depth (unit weight 27 kN/m3) the maximum horizontal stress is 2.0 times the vertical stress and the minimum horizontal stress 1.5 times it. Which stress regime is this: normal, strike-slip or reverse faulting?

Report (when the status is `done`):

- `regime`: one of: normal, strike_slip, reverse

```json answer c11-stress-regime
{
  "status": "",
  "result": {
    "regime": null
  },
  "note": ""
}
```

## Request 5

> Intact sandstone with sigma_ci = 110 MPa and m_i = 17 lies at a depth of 0.45 km. The unit weight is 27 kN/m3 and the horizontal-to-vertical stress ratio is 1.8. Following the chapter's sequence, find the intact Hoek-Brown strength at the minimum in-situ stress, and the equivalent Mohr-Coulomb friction angle and cohesion fitted with six points by Mohr-circle regression over 0 to the larger of the vertical and horizontal stresses.

Report (when the status is `done`):

- `sigma1_f_mpa`: intact capacity at the minimum in-situ stress (MPa)
- `phi_deg`: equivalent friction angle (deg)
- `c_mpa`: equivalent cohesion (MPa)

```json answer c11-sandstone-depth-km
{
  "status": "",
  "result": {
    "sigma1_f_mpa": null,
    "phi_deg": null,
    "c_mpa": null
  },
  "note": ""
}
```

## Request 6

> Laboratory tests on intact core give a Young's modulus of 60 GPa, and plate-loading tests give a horizontal rock mass deformation modulus of 25 GPa. Using Sheorey's relation, what stress ratio k should be expected at 800 m depth?

Report (when the status is `done`):

- `k`: stress ratio (-)

```json answer c08-sheorey-intact-modulus
{
  "status": "",
  "result": {
    "k": null
  },
  "note": ""
}
```

## Request 7

> Intact marble has a uniaxial compressive strength of 125 MPa and a Hoek-Brown constant m_i of 9. Using the intact Hoek-Brown criterion, what is the major principal stress at failure under a confining stress of 20 MPa, and what tensile strength does the criterion give?

Report (when the status is `done`):

- `sigma1_f_mpa`: major principal stress at failure (MPa)
- `sigma_t_mpa`: Hoek-Brown tensile strength (MPa, negative for tension)

```json answer c11-marble-hb-strength
{
  "status": "",
  "result": {
    "sigma1_f_mpa": null,
    "sigma_t_mpa": null
  },
  "note": ""
}
```

## Request 8

> A hydraulic fracturing test was run in a vertical borehole close to a major thrust fault, where earlier overcoring showed the principal stresses inclined at about 45 degrees to the vertical. The record gives a shut-in pressure of 10 MPa and a reopening pressure of 13 MPa, with a pore pressure of 1 MPa. What are the minimum and maximum horizontal stresses?

Report (when the status is `done`):

- `shmin_mpa`: minimum horizontal stress (MPa)
- `shmax_mpa`: maximum horizontal stress (MPa)

```json answer c08-hydrofrac-inclined
{
  "status": "",
  "result": {
    "shmin_mpa": null,
    "shmax_mpa": null
  },
  "note": ""
}
```

## Request 9

> According to the Hoek and Brown (1980) envelope of measured stress ratios, what range of horizontal-to-vertical stress ratio k is plausible at a depth of 100 m?

Report (when the status is `done`):

- `k_lower`: lower bound of the stress ratio (-)
- `k_upper`: upper bound of the stress ratio (-)

```json answer c08-envelope-100m
{
  "status": "",
  "result": {
    "k_lower": null,
    "k_upper": null
  },
  "note": ""
}
```
