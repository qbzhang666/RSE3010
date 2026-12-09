<!-- agent lab sheet w09 7811a93f -->
# Agent lab, week 9: Integrated design

Book: Chapter 21, Reliability, Optimisation and Integrated Design; Chapter 19, Linings, Waterproofing and Durability; Chapter 20, Seismic and Dynamic Design; Appendix G, Codes and standards.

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
python "Agent Lab\lab.py" start 9
python "Agent Lab\lab.py" tools 9
```

`start` puts this sheet in `Agent Lab\work\week09.md`. Every tool call you make with `lab.py call` is logged to
`Agent Lab\work\week09-audit.jsonl`; `start 9` again switches the log back to this sheet (your answers are kept).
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
python "Agent Lab\lab.py" score "Agent Lab\work\week09.md"
```

Submit two files, not renamed: `week09.md` and `week09-audit.jsonl` (in `Agent Lab\work`).

## Request 1

> A precast segment subtends 67.5 degrees, has a radius of 3.4 m to its centroid, is 1.5 m wide and 0.3 m thick, and the concrete weighs 25 kN/m3. Stacked on supports at its two ends, what is the bending moment at its crown under self-weight, and the largest tensile fibre stress?

Report (when the status is `done`):

- `crown_moment_knm`: moment at the crown of the segment (kNm)
- `max_tension_mpa`: largest fibre tension (MPa)

```json answer w09-r1
{
  "status": "",
  "result": {
    "crown_moment_knm": null,
    "max_tension_mpa": null
  },
  "note": ""
}
```

## Request 2

> The friction angle of a rock unit has a mean of 30 degrees and a coefficient of variation of 10 per cent. The sliding surface of the governing mechanism is 40 m long. Give the 5 per cent characteristic value allowing for spatial averaging along the surface.

Report (when the status is `done`):

- `averaged_value_deg`: 5 per cent fractile of the spatial average (deg)

```json answer w09-r2
{
  "status": "",
  "result": {
    "averaged_value_deg": null
  },
  "note": ""
}
```

## Request 3

> The design earthquake gives a peak particle velocity of 450 mm/s at a bored tunnel in uniform ground, with an apparent shear-wave velocity of 1500 m/s and unknown incidence. What are the worst-case free-field axial strain and the free-field shear strain?

Report (when the status is `done`):

- `axial_strain_max`: largest free-field axial strain (-)
- `shear_strain_max`: free-field shear strain (-)

```json answer w09-r3
{
  "status": "",
  "result": {
    "axial_strain_max": null,
    "shear_strain_max": null
  },
  "note": ""
}
```

## Request 4

> Inspection of a segmental lining finds longitudinal cracks running close to the radial joints. What is the most probable cause: bursting or eccentric thrust, flexure, or lipping and point bearing?

Report (when the status is `done`):

- `cause`: one of: bursting_or_eccentric_thrust, flexure, lipping_or_point_bearing

```json answer w09-r4
{
  "status": "",
  "result": {
    "cause": null
  },
  "note": ""
}
```

## Request 5

> The friction angle of a rock unit has a mean of 30 degrees and a coefficient of variation of 10 per cent. The sliding surface of the governing mechanism is ten correlation lengths long. Taking exponential correlation, give the 5 per cent fractile of the point value and the 5 per cent fractile of the value averaged over the surface.

Report (when the status is `done`):

- `point_value_deg`: 5 per cent fractile of the point value (deg)
- `averaged_value_deg`: 5 per cent fractile of the spatial average (deg)

```json answer w09-r5
{
  "status": "",
  "result": {
    "point_value_deg": null,
    "averaged_value_deg": null
  },
  "note": ""
}
```

## Request 6

> A segmental ring has an internal diameter of 6.5 m and is 0.3 m thick; each ordinary segment subtends 67.5 degrees and is 1.5 m wide, in concrete of unit weight 25 kN/m3. For a segment stored on supports at its ends, what is the crown moment under self-weight and the peak tensile fibre stress?

Report (when the status is `done`):

- `crown_moment_knm`: moment at the crown of the segment (kNm)
- `max_tension_mpa`: largest fibre tension (MPa)

```json answer w09-r6
{
  "status": "",
  "result": {
    "crown_moment_knm": null,
    "max_tension_mpa": null
  },
  "note": ""
}
```

## Request 7

> A friction angle has a mean of 30 degrees and a coefficient of variation of 0.10. The failure surface spans ten correlation lengths (exponential correlation). Give the 5 per cent characteristic value as a point value and as the spatial average over the surface.

Report (when the status is `done`):

- `point_value_deg`: 5 per cent fractile of the point value (deg)
- `averaged_value_deg`: 5 per cent fractile of the spatial average (deg)

```json answer w09-r7
{
  "status": "",
  "result": {
    "point_value_deg": null,
    "averaged_value_deg": null
  },
  "note": ""
}
```

## Request 8

> A radial joint between segments 0.3 m thick transmits its thrust through a contact band 0.2 m high. Under a thrust of 500 kN and a moment of 60 kNm, what is the rotational stiffness of the joint by Janssen's model? Segment concrete modulus 40 GPa, ring width 1.5 m.

Report (when the status is `done`):

- `k_phi_knm_rad`: rotational stiffness of the joint (kNm/rad)

```json answer w09-r8
{
  "status": "",
  "result": {
    "k_phi_knm_rad": null
  },
  "note": ""
}
```

## Request 9

> A metro tunnel runs beneath a dense city centre, through variable ground below the water table, with strong interaction between the ground, the structure and the buildings above it. Under the second-generation Eurocode 7, which Geotechnical Category applies? Answer GC1, GC2 or GC3.

Report (when the status is `done`):

- `geotechnical_category`: one of: GC1, GC2, GC3

```json answer w09-r9
{
  "status": "",
  "result": {
    "geotechnical_category": null
  },
  "note": ""
}
```
