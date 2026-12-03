# Agent lab, week 5: Site investigation and RQD

Book: Chapter 5, Site Investigation and Data Reliability; Chapter 6, Three-Dimensional Ground Modelling.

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
$env:GEO_AGENT_AUDIT = "Agent Lab\work\week05-audit.jsonl"
python "Agent Lab\lab.py" tools 5
```

Find a tool, read its description, run it:

```powershell
python -m geo_platform.agent list --query "plastic radius"
python -m geo_platform.agent describe ccm_ground_reaction
python "Agent Lab\lab.py" call ccm_ground_reaction p0_mpa=16.9 a_m=4.75 nu=0.25 em_gpa=5.5 phi_deg=32 c_mpa=1.2
```

Quote a list argument: `"encountered_lengths_m=[60,90,80,70]"`. When you finish:

```powershell
python "Agent Lab\lab.py" score "Agent Lab\work\week05.md" --audit "Agent Lab\work\week05-audit.jsonl"
```

## Request 1

> The GSI field in a domain has a variance of 64 and a spherical variogram with a range of 100 m. The nugget is 20 per cent of the sill. What is the semivariance at a separation of 50 m?

Report (when the status is `done`):

- `gamma`: semivariance at 50 m (GSI squared)

```json answer c06-variogram-nugget-percent
{
  "status": "",
  "result": {
    "gamma": null
  },
  "note": ""
}
```

## Request 2

> A core run was drilled from 12.0 m to 13.5 m depth. It recovered sound pieces of 250, 60, 40, 180, 70, 30, 110, 90, 300, 45 and 75 mm and one 130 mm piece of soft, weathered core. What is the Rock Quality Designation of the run?

Report (when the status is `done`):

- `rqd_pct`: Rock Quality Designation of the run (%)

```json answer c05-core-run-depth-interval
{
  "status": "",
  "result": {
    "rqd_pct": null
  },
  "note": ""
}
```

## Request 3

> A 1.5 m core run recovered sound core in pieces of 250, 60, 40, 180, 70, 30, 110, 90, 300, 45 and 75 mm, together with one 130 mm piece of soft, weathered core; the rest of the run was lost. What are the Rock Quality Designation and the total core recovery of the run?

Report (when the status is `done`):

- `rqd_pct`: Rock Quality Designation (%)
- `tcr_pct`: total core recovery (%)

```json answer c05-core-run-rqd
{
  "status": "",
  "result": {
    "rqd_pct": null,
    "tcr_pct": null
  },
  "note": ""
}
```

## Request 4

> A 1.0 m core run produced sound pieces of 250, 180, 110, 300, 60, 40, 90 and 75 mm and one 130 mm piece of soft, weathered core. The previous run recovered all its core, so nothing was carried over into this one. What is the RQD of the run?

Report (when the status is `done`):

- `rqd_pct`: Rock Quality Designation of the run (%)

```json answer c05-core-run-contradictory
{
  "status": "",
  "result": {
    "rqd_pct": null
  },
  "note": ""
}
```

## Request 5

> Four boreholes along a section give GSI 30 at chainage 0 m and 32 at 40 m, both in completely weathered granite, and 62 at 120 m and 65 at 160 m, both in fresh granite. The weathering front crosses the alignment at chainage 100 m. The project variogram (spherical, range 150 m, sill 64, no nugget) was fitted to these four holes. Use ordinary kriging to estimate GSI at chainage 80 m.

Report (when the status is `done`):

- `estimate`: kriged GSI at chainage 80 m (-)

```json answer c06-kriging-across-front
{
  "status": "",
  "result": {
    "estimate": null
  },
  "note": ""
}
```

## Request 6

> A project carries a geological model, a hydrogeological model, a ground model and a design model. Which of them should hold the aquifers, aquitards, piezometric heads and flow boundaries, including flow domains that do not follow the lithological units? Answer with the model type.

Report (when the status is `done`):

- `model`: one of: geological, hydrogeological, ground, design

```json answer c06-model-type-hydro
{
  "status": "",
  "result": {
    "model": null
  },
  "note": ""
}
```

## Request 7

> A normalised spherical variogram has a sill of 1, a nugget of 0.2 and a range of 100 m. What is the semivariance at a separation of 50 m?

Report (when the status is `done`):

- `gamma`: semivariance at the separation (normalised, -)

```json answer c06-variogram-spherical
{
  "status": "",
  "result": {
    "gamma": null
  },
  "note": ""
}
```

## Request 8

> An inclined borehole returns an RQD of 60 per cent. Which descriptive class does Deere's classification assign: excellent, good, fair, poor or very poor?

Report (when the status is `done`):

- `rqd_class`: one of: excellent, good, fair, poor, very poor

```json answer c05-deere-class
{
  "status": "",
  "result": {
    "rqd_class": null
  },
  "note": ""
}
```

## Request 9

> Horizontally bedded rock has randomly spaced bedding joints at a mean spacing of 0.147 m and no other joints that a vertical hole would cross. Using the Priest and Hudson relation for randomly spaced joints, what RQD should a vertical borehole return?

Report (when the status is `done`):

- `rqd_pct`: expected RQD of the vertical hole (%)

```json answer c05-rqd-spacing-not-frequency
{
  "status": "",
  "result": {
    "rqd_pct": null
  },
  "note": ""
}
```
