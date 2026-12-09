<!-- agent lab sheet w01 ee8778a6 -->
# Agent lab, week 1: Engineering earth sciences and geotechnical topics

Book: Chapter 1, Challenges and Opportunities in Modern Practice; Chapter 4, Engineering Geology; Chapter 7, Groundwater and Hydrogeology.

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
python "Agent Lab\lab.py" start 1
python "Agent Lab\lab.py" tools 1
```

`start` puts this sheet in `Agent Lab\work\week01.md`. Every tool call you make with `lab.py call` is logged to
`Agent Lab\work\week01-audit.jsonl`; `start 1` again switches the log back to this sheet (your answers are kept).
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
python "Agent Lab\lab.py" score "Agent Lab\work\week01.md"
```

Submit two files, not renamed: `week01.md` and `week01-audit.jsonl` (in `Agent Lab\work`).

## Request 1

> Vertical cored boreholes with a core diameter of 100 mm are drilled through a 10 m diameter tunnel, one every 100 m along the alignment. What fraction of the tunnel volume is recovered as core, and one part in how many is that?

Report (when the status is `done`):

- `fraction`: volume fraction of the tunnel recovered as core (-)
- `one_part_in`: 1/fraction (-)

```json answer w01-r1
{
  "status": "",
  "result": {
    "fraction": null,
    "one_part_in": null
  },
  "note": ""
}
```

## Request 2

> A rough unfilled joint (JRC 10, JCS 60 MPa, basic friction angle 30 degrees) carries a total normal stress of 2.5 MPa, and the water pressure in the joint is 0.5 MPa. What is its peak shear strength from the Barton relation?

Report (when the status is `done`):

- `tau_mpa`: peak shear strength (MPa)

```json answer w01-r2
{
  "status": "",
  "result": {
    "tau_mpa": null
  },
  "note": ""
}
```

## Request 3

> The desk study for a rail tunnel finds anhydrite beds in the sequence just below the invert level. Which problem ground type of the engineering geology chapter does this signal: karst carbonates, swelling ground, gas-bearing strata, or ultra-weak heterogeneous rock mass?

Report (when the status is `done`):

- `ground_type`: one of: karst_carbonates, swelling_ground, gas_bearing_strata, ultra_weak_heterogeneous

```json answer w01-r3
{
  "status": "",
  "result": {
    "ground_type": null
  },
  "note": ""
}
```

## Request 4

> A tunnel of radius 3 m has its axis 40 m below the ground surface. The water table lies 10 m below the ground surface and stays there. The ground has a hydraulic conductivity of 1e-7 m/s. What is the steady inflow per metre of tunnel by Goodman's solution?

Report (when the status is `done`):

- `q_l_min_per_m`: steady inflow per metre of tunnel (L/min per m)

```json answer w01-r4
{
  "status": "",
  "result": {
    "q_l_min_per_m": null
  },
  "note": ""
}
```

## Request 5

> A rough, unfilled joint has a basic friction angle of 30 degrees, a joint roughness coefficient of 10 and a joint wall compressive strength of 60 MPa. Using the Barton relation, what are the peak friction angle and the peak shear strength at an effective normal stress of 1 MPa?

Report (when the status is `done`):

- `phi_peak_deg`: mobilised peak friction angle (deg)
- `tau_mpa`: peak shear strength (MPa)

```json answer w01-r5
{
  "status": "",
  "result": {
    "phi_peak_deg": null,
    "tau_mpa": null
  },
  "note": ""
}
```

## Request 6

> A 6.3 m diameter metro tunnel will run with its axis 20 m below a street of heritage buildings and an operating railway, in weathered siltstone and sandstone. Which limit state is most likely to govern its design: ground movement and serviceability of what lies above, or stability and support capacity of the excavation?

Report (when the status is `done`):

- `limit_state`: one of: ground_movement_serviceability, stability_support_capacity

```json answer w01-r6
{
  "status": "",
  "result": {
    "limit_state": null
  },
  "note": ""
}
```

## Request 7

> A joint in the tunnel crown has JRC 12, JCS 50 MPa and a basic friction angle of 30 degrees. It carries a 15 mm clay infilling, and the asperities have an amplitude of about 5 mm. What peak shear strength does the Barton JRC-JCS relation give at an effective normal stress of 1 MPa?

Report (when the status is `done`):

- `tau_mpa`: peak shear strength (MPa)

```json answer w01-r7
{
  "status": "",
  "result": {
    "tau_mpa": null
  },
  "note": ""
}
```

## Request 8

> Vertical boreholes recovering 100 mm core are drilled through the full height of a 10 m diameter tunnel along its alignment. What fraction of the tunnel volume is recovered as core?

Report (when the status is `done`):

- `fraction`: volume fraction of the tunnel recovered as core (-)

```json answer w01-r8
{
  "status": "",
  "result": {
    "fraction": null
  },
  "note": ""
}
```

## Request 9

> A circular tunnel of radius 5 m is investigated with vertical boreholes recovering 100 mm diameter core, spaced at 100 m along the alignment and drilled through the full tunnel height. What fraction of the tunnel volume is sampled?

Report (when the status is `done`):

- `fraction`: volume fraction of the tunnel recovered as core (-)

```json answer w01-r9
{
  "status": "",
  "result": {
    "fraction": null
  },
  "note": ""
}
```
