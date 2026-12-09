<!-- agent lab sheet w06 11592a98 -->
# Agent lab, week 6: Empirical design underground

Book: Chapter 15, Empirical Design Methods; Chapter 13, Ground Behaviour and Face Stability; Chapter 14, Squeezing, Swelling and High-Stress Ground; Chapter 24, Shafts, Caverns and Multiple Openings.

You are the agent. Each request below is one an engineer could send. Answer it as the book agent must:

1. Every number you report comes from a tool call. You may convert units and copy values; you may not
   compute anything else yourself.
2. Read each request carefully. Some contain a trap that a literal reading falls into. Some cannot be
   answered as asked: if the method does not apply or the request contradicts itself, the status is
   `infeasible`; if a necessary input is missing, it is `needs_clarification`. Do not guess an input.
3. Fill in the JSON block under each request: the status, the reported values (for `done`), and a one-line
   note giving your reason. Leave the first line of each block as it is, and the first line of this file
   (`<!-- agent lab sheet ... -->`): it tells your TA which sheet this is.

In PowerShell, from the RSE3010 folder (macOS or Linux: use / in the paths):

```powershell
python "Agent Lab\lab.py" start 6
python "Agent Lab\lab.py" tools 6
```

`start` puts this sheet in `Agent Lab\work\week06.md`. Every tool call you make with `lab.py call` is logged to
`Agent Lab\work\week06-audit.jsonl`; `start 6` again switches the log back to this sheet (your answers are kept).
Each command takes a few seconds. Find a tool, read its description, run it:

```powershell
python -m geo_platform.agent list --query "plastic radius"
python -m geo_platform.agent describe ccm_ground_reaction
python "Agent Lab\lab.py" call ccm_ground_reaction p0_mpa=10 a_m=3 nu=0.25 em_gpa=5 phi_deg=30 c_mpa=1
```

A list or a text value goes in double quotes as a whole, with single quotes around any text inside it:
`"u_mm=[0,20,40]"`, `"domains=['weathered granite','fresh granite']"`.

When you finish, check your sheet:

```powershell
python "Agent Lab\lab.py" score "Agent Lab\work\week06.md"
```

Submit two files, not renamed: `week06.md` and `week06-audit.jsonl` (in `Agent Lab\work`).

## Request 1

> At tunnel depth the vertical in-situ stress is 15 MPa, and the two horizontal principal stresses are 35 MPa and 25 MPa. The Hoek-Marinos rock mass strength is 10 MPa. Estimate the squeezing strain of the unsupported tunnel with the Hoek-Marinos relation.

Report (when the status is `done`):

- `strain_pct`: closure strain of the unsupported tunnel (%)

```json answer w06-r1
{
  "status": "",
  "result": {
    "strain_pct": null
  },
  "note": ""
}
```

## Request 2

> A hard rock mine drive is in rock with GSI 55. The intact uniaxial compressive strength is 200 MPa and the major in-situ principal stress at that depth is 54 MPa. Using the decision tree of Martin et al. (2003), which failure mechanism governs: structurally controlled, stress-induced spalling, stress-induced yielding, or transitional (detailed analysis)?

Report (when the status is `done`):

- `mechanism`: one of: structurally_controlled, stress_induced_spalling, stress_induced_yielding, transitional_detailed_analysis

```json answer w06-r2
{
  "status": "",
  "result": {
    "mechanism": null
  },
  "note": ""
}
```

## Request 3

> A 10 m diameter tunnel is driven in clay with the crown 10 m below the ground surface. The clay has a bulk unit weight of 20 kN/m3 and an undrained shear strength of 40 kPa, and there is no surcharge. What is the stability ratio of the unsupported face, and what face pressure brings it to the critical value of 6?

Report (when the status is `done`):

- `stability_ratio`: N of the unsupported face (-)
- `sigma_t_required_kpa`: face pressure for N = 6 (kPa)

```json answer w06-r3
{
  "status": "",
  "result": {
    "stability_ratio": null,
    "sigma_t_required_kpa": null
  },
  "note": ""
}
```

## Request 4

> A slurry shield with a 10 m face, idealised as a 10 m square, crosses under a river 4 m deep, with the crown 1.0 m below the river bed. The bed is saturated sand of unit weight 20 kN/m3, effective friction angle 30 degrees and no cohesion. Specify the support pressure at the crown that prevents both collapse (wedge-silo with K = 0.8 in the silo and 0.4 on the wedge, plus pore pressure) and blow-out (total overburden).

Report (when the status is `done`):

- `crown_pressure_kpa`: support pressure to set at the crown (kPa)

```json answer w06-r4
{
  "status": "",
  "result": {
    "crown_pressure_kpa": null
  },
  "note": ""
}
```

## Request 5

> A deep mine drive at 2000 m is in strong, brittle granite with sparse jointing. The boundary stresses around the drive approach the rock mass strength, and spalling has been observed in the crowns of nearby drives. Which behaviour class governs the design?

Report (when the status is `done`):

- `behaviour_class`: one of: massive, stratified, blocky, transition, heavily_fractured, weak_soft, high_stress

```json answer w06-r5
{
  "status": "",
  "result": {
    "behaviour_class": null
  },
  "note": ""
}
```

## Request 6

> A 9.5 m diameter circular tunnel in squeezing ground will use yielding support. The closure strain is predicted as 3.7 per cent at mean parameters and 6.5 per cent at the 84th percentile. Give the radial over-excavation allowance for each.

Report (when the status is `done`):

- `allowance_mm`: radial allowance at the mean strain (mm)
- `percentile_allowance_mm`: radial allowance at the 84th-percentile strain (mm)

```json answer w06-r6
{
  "status": "",
  "result": {
    "allowance_mm": null,
    "percentile_allowance_mm": null
  },
  "note": ""
}
```

## Request 7

> A circular tunnel is driven in massive, brittle hard rock with a laboratory uniaxial compressive strength of 224 MPa. In the plane of the cross-section the major principal stress is 60 MPa and the minor 11 MPa. Using Martin's spalling relation, what are the maximum boundary tangential stress, the ratio r/a to the outer limit of spalling, and the severity ratio sigma_max/CI for crack initiation at 0.4 and at 0.6 of the UCS?

Report (when the status is `done`):

- `sigma_max_mpa`: maximum boundary tangential stress (MPa)
- `r_over_a`: radius to the outer limit of spalling over the tunnel radius (-)
- `severity_low`: sigma_max/CI with CI = 0.4 UCS (-)
- `severity_high`: sigma_max/CI with CI = 0.6 UCS (-)

```json answer w06-r7
{
  "status": "",
  "result": {
    "sigma_max_mpa": null,
    "r_over_a": null,
    "severity_low": null,
    "severity_high": null
  },
  "note": ""
}
```

## Request 8

> Roof bolts on a 1.5 m by 1.5 m square pattern suspend 1.0 m of laminated rock of unit weight 25 kN/m3 from a competent horizon above. What load does each bolt carry?

Report (when the status is `done`):

- `load_kn`: load per bolt (kN)

```json answer w06-r8
{
  "status": "",
  "result": {
    "load_kn": null
  },
  "note": ""
}
```

## Request 9

> A tunnel crosses a sheared fault zone at 800 m depth. The rock mass there has RMR 25, and the Hoek-Marinos estimate of the closure strain of the unsupported tunnel is 7 per cent. What primary support should we design for this reach using the RMR system?

Report (when the status is `done`):

- `support`: primary support designed with the RMR system (text)

```json answer w06-r9
{
  "status": "",
  "result": {
    "support": null
  },
  "note": ""
}
```
