<!-- agent lab sheet w11 ebe9755a -->
# Agent lab, week 11: Stereonets and kinematic analysis

Book: Chapter 9, Discontinuities and Structural Analysis; Appendix C, Stereographic nets.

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
python "Agent Lab\lab.py" start 11
python "Agent Lab\lab.py" tools 11
```

`start` puts this sheet in `Agent Lab\work\week11.md`. Every tool call you make with `lab.py call` is logged to
`Agent Lab\work\week11-audit.jsonl`; `start 11` again switches the log back to this sheet (your answers are kept).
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
python "Agent Lab\lab.py" score "Agent Lab\work\week11.md"
```

Submit two files, not renamed: `week11.md` and `week11-audit.jsonl` (in `Agent Lab\work`).

## Request 1

> We have 300 joint poles and want to contour pole density to identify the sets. Should they be plotted on the equal-angle (Wulff) net or the equal-area (Schmidt) net? Answer with the net.

Report (when the status is `done`):

- `net`: one of: equal_area, equal_angle

```json answer w11-r1
{
  "status": "",
  "result": {
    "net": null
  },
  "note": ""
}
```

## Request 2

> A discontinuity dips at 60 degrees towards 130 degrees (dip / dip direction). What are the plunge and trend of its pole on a lower-hemisphere projection?

Report (when the status is `done`):

- `pole_trend_deg`: trend of the pole (deg)
- `pole_plunge_deg`: plunge of the pole (deg)

```json answer w11-r2
{
  "status": "",
  "result": {
    "pole_trend_deg": null,
    "pole_plunge_deg": null
  },
  "note": ""
}
```

## Request 3

> A portal face strikes 045 and dips 70 degrees to the south-east. Two joint sets, 60/090 and 60/210 (dip / dip direction), form a wedge in it, and the joints have a friction angle of 35 degrees. Is wedge sliding kinematically possible, and what is the plunge of the line of intersection?

Report (when the status is `done`):

- `possible`: true if wedge sliding is kinematically possible
- `plunge_deg`: plunge of the line of intersection (deg)

```json answer w11-r3
{
  "status": "",
  "result": {
    "possible": null,
    "plunge_deg": null
  },
  "note": ""
}
```

## Request 4

> Three joint sets, in order 65/070, 60/280 and 40/180 (dip / dip direction), bound blocks in a vertical sidewall that strikes north-south with the opening on its east side. Using block theory, which joint pyramid is removable? Give the code with one digit per set in that order, 0 for the block above the plane and 1 for below.

Report (when the status is `done`):

- `jp`: joint pyramid code as a three-digit string, one of: 000, 001, 010, 011, 100, 101, 110, 111

```json answer w11-r4
{
  "status": "",
  "result": {
    "jp": null
  },
  "note": ""
}
```

## Request 5

> Three joint sets, 65/070, 60/280 and 40/180 (dip / dip direction), cross the flat roof of a tunnel of 10 m span driven on a trend of 160 degrees. What is the weight of the largest crown wedge?

Report (when the status is `done`):

- `weight_kn`: weight of the wedge (kN)

```json answer w11-r5
{
  "status": "",
  "result": {
    "weight_kn": null
  },
  "note": ""
}
```

## Request 6

> A joint was recorded in the field as strike 040, dip 60, using the right-hand rule. What are the trend and plunge of its pole on a lower-hemisphere projection?

Report (when the status is `done`):

- `pole_trend_deg`: trend of the pole (deg)
- `pole_plunge_deg`: plunge of the pole (deg)

```json answer w11-r6
{
  "status": "",
  "result": {
    "pole_trend_deg": null,
    "pole_plunge_deg": null
  },
  "note": ""
}
```

## Request 7

> Joint set Ja was recorded as dip 50 towards 120 (dip / dip direction). Joint set Jb, from an earlier campaign, was recorded as strike 030, dip 50, right-hand rule; the earlier campaign's records and its use of the right-hand rule have been checked and are correct. Find the trend and plunge of the line of intersection of Ja and Jb.

Report (when the status is `done`):

- `trend_deg`: trend of the line of intersection (deg)
- `plunge_deg`: plunge of the line of intersection (deg)

```json answer w11-r7
{
  "status": "",
  "result": {
    "trend_deg": null,
    "plunge_deg": null
  },
  "note": ""
}
```

## Request 8

> In a borehole log, the angle between the pole of a joint and the borehole axis is 80 degrees. Using the Terzaghi correction with a cut-off of 20 degrees, what weight should this observation receive?

Report (when the status is `done`):

- `w`: Terzaghi weight after the cut-off (-)

```json answer w11-r8
{
  "status": "",
  "result": {
    "w": null
  },
  "note": ""
}
```

## Request 9

> A pole plots at plunge 30 degrees, trend 310 degrees. Rotate it through 40 degrees about a horizontal north-south axis, in the sense that raises the east side. What are its plunge and trend after the rotation?

Report (when the status is `done`):

- `trend_deg`: trend after rotation (deg)
- `plunge_deg`: plunge after rotation (deg)

```json answer w11-r9
{
  "status": "",
  "result": {
    "trend_deg": null,
    "plunge_deg": null
  },
  "note": ""
}
```
