<!-- agent lab sheet w10 ddb530f4 -->
# Agent lab, week 10: Sustainability, resilience and the digital twin

Book: Chapter 3, Sustainability, Carbon and Resilience; Chapter 2, Digital Engineering and the Lifecycle Digital Twin; Chapter 27, Operation and Asset Management.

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
python "Agent Lab\lab.py" start 10
python "Agent Lab\lab.py" tools 10
```

`start` puts this sheet in `Agent Lab\work\week10.md`. Every tool call you make with `lab.py call` is logged to
`Agent Lab\work\week10-audit.jsonl`; `start 10` again switches the log back to this sheet (your answers are kept).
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
python "Agent Lab\lab.py" score "Agent Lab\work\week10.md"
```

Submit two files, not renamed: `week10.md` and `week10-audit.jsonl` (in `Agent Lab\work`).

## Request 1

> A segmental lining is cast from C50 concrete with a product-stage factor of 598 kgCO2e per cubic metre and reinforced with 135 kg of steel per cubic metre of concrete; the steel factor is 1.58 kgCO2e per kg. What is the combined A1-A3 factor of the reinforced lining per cubic metre?

Report (when the status is `done`):

- `factor_kgco2e_m3`: combined A1-A3 factor of the reinforced lining (kgCO2e/m3)

```json answer w10-r1
{
  "status": "",
  "result": {
    "factor_kgco2e_m3": null
  },
  "note": ""
}
```

## Request 2

> An event leaves a tunnel at 35% of its service. Restoration starts 45 days after the event and returns full service linearly over 120 days. What is the resilience index of this restoration?

Report (when the status is `done`):

- `r_index`: resilience index (-)

```json answer w10-r2
{
  "status": "",
  "result": {
    "r_index": null
  },
  "note": ""
}
```

## Request 3

> Over a 100-year horizon, compare a repair costing 1 unit now and every 15 years thereafter with a relining costing 2.5 units now and 0.5 units at year 50. Use a discount rate r = 0.04. Give the present cost of each and say which option is cheaper.

Report (when the status is `done`):

- `pv_repair`: present cost of the repeated repair (units of one repair)
- `pv_relining`: present cost of the relining (units of one repair)
- `cheaper`: one of: repair, relining

```json answer w10-r3
{
  "status": "",
  "result": {
    "pv_repair": null,
    "pv_relining": null,
    "cheaper": null
  },
  "note": ""
}
```

## Request 4

> A ground classifier was tested on 20 mapped faces. Nineteen were logged as competent rock and one as fault gouge. The classifier labelled all twenty faces as competent rock. What are its overall accuracy and its recall on the fault gouge class?

Report (when the status is `done`):

- `overall_accuracy`: share of all faces classified correctly (-)
- `recall`: recall on the fault gouge class (-)

```json answer w10-r4
{
  "status": "",
  "result": {
    "overall_accuracy": null,
    "recall": null
  },
  "note": ""
}
```

## Request 5

> On a cumulative radar plot that starts seven years before construction, a building shows 14 mm of settlement by the day excavation started and 23 mm of cumulative settlement at the end of the first year of construction. The pre-construction settlement was steady. How much settlement in that first year is attributable to the works?

Report (when the status is `done`):

- `construction_contribution_mm`: settlement attributable to the works in the first construction year (mm)

```json answer w10-r5
{
  "status": "",
  "result": {
    "construction_contribution_mm": null
  },
  "note": ""
}
```

## Request 6

> A project holds a structured asset model of the tunnel geometry, geology and lining. A surrogate model forecasts settlement and lining deterioration from the design parameters, and a decision module ranks maintenance interventions on cost and carbon. No monitoring, machine or inspection data is fed into the model. Which maturity level does this digital twin reach?

Report (when the status is `done`):

- `level`: one of: none (no structured asset model), descriptive (level 1), reflective (level 2), predictive (level 3), prescriptive (level 4)

```json answer w10-r6
{
  "status": "",
  "result": {
    "level": null
  },
  "note": ""
}
```

## Request 7

> Each metre of tunnel uses 6.22 cubic metres of lining concrete with a density of 2400 kg per cubic metre. The concrete's product-stage factor is 0.25 kgCO2e per kg of concrete. What is the A1-A3 carbon of the lining concrete per metre of tunnel, in kgCO2e?

Report (when the status is `done`):

- `gwp_a1a3_kgco2e`: A1-A3 carbon of the lining concrete per metre of tunnel (kgCO2e)

```json answer w10-r7
{
  "status": "",
  "result": {
    "gwp_a1a3_kgco2e": null
  },
  "note": ""
}
```

## Request 8

> Design X is reported at 7.0 tCO2e per metre for modules A1-A3. Design Y is reported at 10.6 tCO2e per metre for modules A1-A5. Can the two figures be compared directly to rank the designs? Answer comparable or not_comparable.

Report (when the status is `done`):

- `verdict`: one of: comparable, not_comparable

```json answer w10-r8
{
  "status": "",
  "result": {
    "verdict": null
  },
  "note": ""
}
```

## Request 9

> Radar monitoring of the corridor began on the day the tunnelling machine was launched; no earlier record exists. A building above the drive settled 9 mm over the first year of construction. How much of that settlement is attributable to the works once the movement already under way is removed?

Report (when the status is `done`):

- `construction_contribution_mm`: settlement attributable to the works (mm)

```json answer w10-r9
{
  "status": "",
  "result": {
    "construction_contribution_mm": null
  },
  "note": ""
}
```
