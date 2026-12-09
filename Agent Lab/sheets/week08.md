<!-- agent lab sheet w08 56e5bbee -->
# Agent lab, week 8: Numerical modelling

Book: Chapter 17, Numerical Modelling.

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
python "Agent Lab\lab.py" start 8
python "Agent Lab\lab.py" tools 8
```

`start` puts this sheet in `Agent Lab\work\week08.md`. Every tool call you make with `lab.py call` is logged to
`Agent Lab\work\week08-audit.jsonl`; `start 8` again switches the log back to this sheet (your answers are kept).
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
python "Agent Lab\lab.py" score "Agent Lab\work\week08.md"
```

Submit two files, not renamed: `week08.md` and `week08-audit.jsonl` (in `Agent Lab\work`).

## Request 1

> A tunnel with an excavated diameter of 6 m has its axis 5 m below the ground surface in stiff clay, for which the trough width parameter K is 0.5. The expected volume loss is 1 per cent. Using the Gaussian settlement trough, what are the trough width parameter i and the maximum surface settlement?

Report (when the status is `done`):

- `i_m`: distance from the centreline to the point of inflection (m)
- `s_max_mm`: maximum surface settlement (mm)

```json answer w08-r1
{
  "status": "",
  "result": {
    "i_m": null,
    "s_max_mm": null
  },
  "note": ""
}
```

## Request 2

> A shallow tunnel at 20 m depth in soil passes beneath historic buildings, and the shape of the settlement trough will feed a damage assessment. Stiffness has been measured at several strain levels. Which constitutive model should the numerical analysis use: Mohr-Coulomb, Hoek-Brown, hardening soil with small-strain stiffness, cohesion-weakening friction-strengthening, or creep?

Report (when the status is `done`):

- `model`: one of: mohr_coulomb, hoek_brown, hardening_soil_small_strain, cwfs, creep_viscoplastic

```json answer w08-r2
{
  "status": "",
  "result": {
    "model": null
  },
  "note": ""
}
```

## Request 3

> A running tunnel in strong rock is cut by three persistent joint sets at wide spacing, so the excavation intersects only a handful of blocks, and the stability of a crown block governs. Which family of numerical method should be used: continuum, boundary element, distinct element, or combined finite-discrete?

Report (when the status is `done`):

- `family`: one of: continuum, boundary_element, distinct_element, combined_finite_discrete

```json answer w08-r3
{
  "status": "",
  "result": {
    "family": null
  },
  "note": ""
}
```

## Request 4

> What maximum surface settlement should be expected above a tunnel with an excavated diameter of 6 m and its axis at 20 m depth, for a volume loss of 1 per cent?

Report (when the status is `done`):

- `s_max_mm`: maximum surface settlement (mm)

```json answer w08-r4
{
  "status": "",
  "result": {
    "s_max_mm": null
  },
  "note": ""
}
```

## Request 5

> The crown of a 6 m diameter tunnel lies 17 m below the ground surface in stiff clay (K = 0.5), and the volume loss is 1 per cent. What are the trough width i and the maximum surface settlement?

Report (when the status is `done`):

- `i_m`: distance from the centreline to the point of inflection (m)
- `s_max_mm`: maximum surface settlement (mm)

```json answer w08-r5
{
  "status": "",
  "result": {
    "i_m": null,
    "s_max_mm": null
  },
  "note": ""
}
```

## Request 6

> A cross-passage meets a 6 m diameter running tunnel at 25 m axis depth. Using a two-dimensional plane-strain model with a stress relaxation factor, with the domain extending 30 m either side of the centreline and 30 m below the invert, compute the hoop force and bending moment in the running-tunnel lining at the junction.

Report (when the status is `done`):

- `n_kn_m`: hoop force in the lining at the junction (kN/m)
- `m_knm_m`: bending moment in the lining at the junction (kNm/m)

```json answer w08-r6
{
  "status": "",
  "result": {
    "n_kn_m": null,
    "m_knm_m": null
  },
  "note": ""
}
```

## Request 7

> A dry two-unit profile has an upper granular layer 2.5 m thick with a unit weight of 20 kN/m3 over weak sedimentary rock with a unit weight of 21 kN/m3. The tunnel axis is at 25 m depth. With an in-plane horizontal stress ratio of 0.75 and an out-of-plane ratio of 0.9, what initial vertical and horizontal stresses should the model show at axis level?

Report (when the status is `done`):

- `sigma_v_kpa`: total vertical stress at axis level (kPa)
- `sigma_h_in_plane_kpa`: in-plane horizontal stress (kPa)
- `sigma_h_out_of_plane_kpa`: out-of-plane horizontal stress (kPa)

```json answer w08-r7
{
  "status": "",
  "result": {
    "sigma_v_kpa": null,
    "sigma_h_in_plane_kpa": null,
    "sigma_h_out_of_plane_kpa": null
  },
  "note": ""
}
```

## Request 8

> A segmental lining with an internal diameter of 5.4 m is built inside a shield that bores a 6.0 m hole. The axis is 20 m below the surface in rock with K = 0.25, and the volume loss is 1 per cent. What maximum surface settlement does the Gaussian trough give?

Report (when the status is `done`):

- `s_max_mm`: maximum surface settlement (mm)

```json answer w08-r8
{
  "status": "",
  "result": {
    "s_max_mm": null
  },
  "note": ""
}
```

## Request 9

> A 6 m diameter tunnel is driven with its axis 20 m below ground in rock, with a trough width parameter of 0.25. The volume loss, as a fraction of the excavated area, is 0.01. What maximum surface settlement does the Gaussian trough give?

Report (when the status is `done`):

- `s_max_mm`: maximum surface settlement (mm)

```json answer w08-r9
{
  "status": "",
  "result": {
    "s_max_mm": null
  },
  "note": ""
}
```
