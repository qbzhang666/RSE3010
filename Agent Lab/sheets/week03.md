<!-- agent lab sheet w03 ef646815 -->
# Agent lab, week 3: Rock mass classification: RMR, Q and GSI

Book: Chapter 10, Rock Mass Classification.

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
python "Agent Lab\lab.py" start 3
python "Agent Lab\lab.py" tools 3
```

`start` puts this sheet in `Agent Lab\work\week03.md`. Every tool call you make with `lab.py call` is logged to
`Agent Lab\work\week03-audit.jsonl`; `start 3` again switches the log back to this sheet (your answers are kept).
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
python "Agent Lab\lab.py" score "Agent Lab\work\week03.md"
```

Submit two files, not renamed: `week03.md` and `week03-audit.jsonl` (in `Agent Lab\work`).

## Request 1

> Four GSI estimates are available for a blocky rock mass with good surfaces: the GSI chart, RMR'89 - 5, the Jcond89 correlation and the Jr/Ja correlation. Which one is the primary estimate, the others serving as checks? Answer with one of: chart, rmr89, jcond_correlation, jr_ja_correlation.

Report (when the status is `done`):

- `primary_estimate`: one of: chart, rmr89, jcond_correlation, jr_ja_correlation

```json answer w03-r1
{
  "status": "",
  "result": {
    "primary_estimate": null
  },
  "note": ""
}
```

## Request 2

> A granite has RQD = 70 % with two joint sets (J_n = 4), rough undulating joints (J_r = 3), unaltered joint walls (J_a = 1) and dry excavation conditions (J_w = 1.0). What is its Q value and quality class?

Report (when the status is `done`):

- `q`: rock mass quality Q (-)
- `quality`: quality class

```json answer w03-r2
{
  "status": "",
  "result": {
    "q": null,
    "quality": null
  },
  "note": ""
}
```

## Request 3

> A tunnel in sandstone at moderate depth, where sigma_ci/sigma_1 works out at about 50, crosses a heavily jointed, poorly interlocked 'sugar cube' zone. Which category of the SRF table governs there: weakness zones, competent rock with stress problems, squeezing rock or swelling rock?

Report (when the status is `done`):

- `srf_category`: one of: weakness_zones, competent_rock_stress, squeezing, swelling

```json answer w03-r3
{
  "status": "",
  "result": {
    "srf_category": null
  },
  "note": ""
}
```

## Request 4

> A heavily sheared fault-zone mudstone has a basic RMR89 of 12 (no orientation adjustment), which includes a groundwater rating R5 of 4 for dripping conditions. Estimate the GSI from the RMR correlation.

Report (when the status is `done`):

- `gsi`: GSI (-)

```json answer w03-r4
{
  "status": "",
  "result": {
    "gsi": null
  },
  "note": ""
}
```

## Request 5

> The joint spacing of a rock mass with an RQD of 68 % was not measured. Using the linear approximation of Priest and Hudson, estimate the discontinuity frequency, the mean spacing and the RMR89 spacing rating R3.

Report (when the status is `done`):

- `frequency_per_m`: discontinuity frequency (joints/m)
- `spacing_m`: mean spacing (m)
- `r3`: RMR89 spacing rating (-)

```json answer w03-r5
{
  "status": "",
  "result": {
    "frequency_per_m": null,
    "spacing_m": null,
    "r3": null
  },
  "note": ""
}
```

## Request 6

> A rock mass has a basic RMR89 of 60, assessed with a groundwater rating R5 of 7 for wet conditions and without any orientation adjustment. Estimate the GSI from the RMR correlation, and state the RMR value it is based on.

Report (when the status is `done`):

- `rmr89_dry`: the RMR value the GSI is based on (-)
- `gsi`: GSI (-)

```json answer w03-r6
{
  "status": "",
  "result": {
    "rmr89_dry": null,
    "gsi": null
  },
  "note": ""
}
```

## Request 7

> A sandstone has an intact uniaxial compressive strength of 110 MPa and an RQD of 68 %. The joint spacing was not measured, so estimate it from the RQD with the Priest-Hudson linear approximation. The joints are slightly rough with separation below 1 mm and highly weathered walls, and the groundwater condition is wet. Using RMR89 without orientation adjustment, give the basic RMR, the dry rating RMR'89 and the GSI estimated from it.

Report (when the status is `done`):

- `rmr_basic`: basic RMR89 (-)
- `rmr89_dry`: RMR'89 with R5 = 15 (-)
- `gsi`: GSI from RMR'89 (-)

```json answer w03-r7
{
  "status": "",
  "result": {
    "rmr_basic": null,
    "rmr89_dry": null,
    "gsi": null
  },
  "note": ""
}
```

## Request 8

> Core logging gives an RQD of 0.52 for a limestone with one joint set (J_n = 2), smooth undulating joints (J_r = 2), clay-coated surfaces with J_a = 4, J_w = 0.5 and SRF = 2.5. Compute Q and its quality class.

Report (when the status is `done`):

- `q`: rock mass quality Q (-)
- `quality`: one of: Exceptionally poor, Extremely poor, Very poor, Poor, Fair, Good, Very good, Extremely good, Exceptionally good

```json answer w03-r8
{
  "status": "",
  "result": {
    "q": null,
    "quality": null
  },
  "note": ""
}
```

## Request 9

> The Q logged for a rock mass was 3.37 (RQD = 68 %, J_n = 4, J_r = 1.5, J_a = 2, J_w = 0.66, SRF = 2.5). Estimate GSI from the Q-system GSI correlation.

Report (when the status is `done`):

- `gsi`: GSI from the Q-system correlation (-)

```json answer w03-r9
{
  "status": "",
  "result": {
    "gsi": null
  },
  "note": ""
}
```
