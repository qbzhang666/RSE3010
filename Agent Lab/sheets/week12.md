# Agent lab, week 12: Construction methods underground

Book: Chapter 22, Excavation Methods and Design Philosophies; Chapter 23, Mechanised Tunnelling; Chapter 25, Ground Improvement, Pre-Support and Construction Hazards; Chapter 26, Ground Movement, Monitoring and the Observational Method; Chapter 28, Risk, Contracts and Project Delivery.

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
$env:GEO_AGENT_AUDIT = "Agent Lab\work\week12-audit.jsonl"
python "Agent Lab\lab.py" tools 12
```

Find a tool, read its description, run it:

```powershell
python -m geo_platform.agent list --query "plastic radius"
python -m geo_platform.agent describe ccm_ground_reaction
python "Agent Lab\lab.py" call ccm_ground_reaction p0_mpa=16.9 a_m=4.75 nu=0.25 em_gpa=5.5 phi_deg=32 c_mpa=1.2
```

Quote a list argument: `"encountered_lengths_m=[60,90,80,70]"`. When you finish:

```powershell
python "Agent Lab\lab.py" score "Agent Lab\work\week12.md" --audit "Agent Lab\work\week12-audit.jsonl"
```

## Request 1

> A slurry shield bores a 10 m high face whose crown is 10 m below the ground surface; the water table is at the surface. The ground has a total unit weight of 20 kN/m3 and water 10 kN/m3. Take the collapse bound as the pore pressure plus 0.35 times the vertical effective stress, and the blow-out bound as the total overburden. The slurry weighs 12 kN/m3 and is set to 175 kPa at the crown. By how much does the slurry pressure rise from crown to invert, and does the setting stay inside the window over the whole face?

Report (when the status is `done`):

- `crown_to_invert_kpa`: rise of the slurry pressure from crown to invert (kPa)
- `target_within`: true if the setting satisfies both bounds from crown to invert

```json answer c23-face-pressure-crown-check
{
  "status": "",
  "result": {
    "crown_to_invert_kpa": null,
    "target_within": null
  },
  "note": ""
}
```

## Request 2

> A slurry shield with a 10 m high face passes with its crown 2 m below the ground surface; the water table is at the surface. Ground unit weight 20 kN/m3, water 10 kN/m3, slurry 12 kN/m3. Take the collapse bound as the pore pressure plus 0.35 times the vertical effective stress and the blow-out bound as the total overburden. What slurry pressure should be set at the crown so that the face stays between the two bounds from crown to invert?

Report (when the status is `done`):

- `crown_pressure_kpa`: slurry pressure to set at the crown (kPa)

```json answer c23-face-window-closed
{
  "status": "",
  "result": {
    "crown_pressure_kpa": null
  },
  "note": ""
}
```

## Request 3

> A site regression of monitored blasts gave K_v = 1140 and beta_v = 1.6 for peak particle velocity in mm/s, distance in m and charge in kg, with square-root scaling. What peak particle velocity is predicted at a receiver 100 m from a blast with 25 kg per delay, and what is the largest charge per delay at that distance that keeps the receiver within 5 mm/s?

Report (when the status is `done`):

- `ppv_mm_s`: predicted peak particle velocity with 25 kg per delay (mm/s)
- `max_charge_per_delay_kg`: largest charge per delay at 100 m for 5 mm/s (kg)

```json answer c22-ppv-scaled-distance
{
  "status": "",
  "result": {
    "ppv_mm_s": null,
    "max_charge_per_delay_kg": null
  },
  "note": ""
}
```

## Request 4

> A drive runs below the water table through clean, uniform sands and medium gravels that will not stand at the face. Which closed-face machine type suits this ground: earth pressure balance or slurry?

Report (when the status is `done`):

- `machine`: one of: epb, slurry

```json answer c23-machine-clean-sand
{
  "status": "",
  "result": {
    "machine": null
  },
  "note": ""
}
```

## Request 5

> Fresh concrete has been placed in an adjacent drive whose wall is 4 m from the nearest charged hole of the next round. The round is drilled 4 m deep with 45 mm holes; that hole holds a 3.2 m long column of 5 kg of emulsion and fires on its own delay. With the site constants K_v = 1140 and beta_v = 1.6 (mm/s, m, kg), what peak particle velocity will the fresh concrete experience?

Report (when the status is `done`):

- `ppv_mm_s`: peak particle velocity at the concrete (mm/s)

```json answer c22-near-field-concrete
{
  "status": "",
  "result": {
    "ppv_mm_s": null
  },
  "note": ""
}
```

## Request 6

> A medium-fine sand has a D15 of 0.15 mm. The microfine cement under consideration has a D85 of 8 micrometres. Calculate the groutability ratio and state whether permeation grouting is reliable, uncertain or not achievable.

Report (when the status is `done`):

- `n_ratio`: groutability ratio D15 soil / D85 grout (-)
- `outcome`: one of: reliable, uncertain, not_achievable

```json answer c25-groutability-micrometres
{
  "status": "",
  "result": {
    "n_ratio": null,
    "outcome": null
  },
  "note": ""
}
```

## Request 7

> On a slurry shield the chamber pressure is read by a bulkhead sensor 2 m above the invert, and the operating setpoint is 271 kPa on that sensor. The face is 10 m high, its crown 10 m below the surface, the water table at the surface; ground unit weight 20 kN/m3, water 10 kN/m3, slurry 12 kN/m3. The collapse bound is the pore pressure plus 0.35 times the vertical effective stress and the blow-out bound the total overburden. What slurry pressure does the setpoint give at the crown, and does it keep the face inside the window from crown to invert?

Report (when the status is `done`):

- `target_crown_kpa`: slurry pressure at the crown (kPa)
- `target_within`: true if the setting satisfies both bounds from crown to invert

```json answer c23-face-pressure-sensor-level
{
  "status": "",
  "result": {
    "target_crown_kpa": null,
    "target_within": null
  },
  "note": ""
}
```

## Request 8

> A tunnel round holds 200 kg of emulsion in 40 holes of 5 kg each, and every hole fires on its own electronic delay. The site constants are K_v = 1140 and beta_v = 1.6 (mm/s, m, kg, square-root scaling). What peak particle velocity is predicted at a building 50 m from the face?

Report (when the status is `done`):

- `ppv_mm_s`: predicted peak particle velocity (mm/s)

```json answer c22-ppv-total-charge
{
  "status": "",
  "result": {
    "ppv_mm_s": null
  },
  "note": ""
}
```

## Request 9

> Which perimeter control technique fires the contour holes before the rest of the round: smooth blasting or presplitting?

Report (when the status is `done`):

- `technique`: one of: smooth_blasting, presplitting

```json answer c22-presplit-first
{
  "status": "",
  "result": {
    "technique": null
  },
  "note": ""
}
```
