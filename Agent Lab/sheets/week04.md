# Agent lab, week 4: Failure criteria for the rock mass

Book: Chapter 12, Rock Mass Strength and Design Parameters; Appendix E, Material constants.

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
$env:GEO_AGENT_AUDIT = "Agent Lab\work\week04-audit.jsonl"
python "Agent Lab\lab.py" tools 4
```

Find a tool, read its description, run it:

```powershell
python -m geo_platform.agent list --query "plastic radius"
python -m geo_platform.agent describe ccm_ground_reaction
python "Agent Lab\lab.py" call ccm_ground_reaction p0_mpa=16.9 a_m=4.75 nu=0.25 em_gpa=5.5 phi_deg=32 c_mpa=1.2
```

Quote a list argument: `"encountered_lengths_m=[60,90,80,70]"`. When you finish:

```powershell
python "Agent Lab\lab.py" score "Agent Lab\work\week04.md" --audit "Agent Lab\work\week04-audit.jsonl"
```

## Request 1

> A tunnel in sandstone (sigma_ci 110 MPa, m_i 17, GSI 63, intact modulus 30 GPa) is excavated by uncontrolled production blasting that causes significant damage to the surrounding rock. Determine m_b, the rock mass uniaxial compressive strength and the rock mass modulus from the generalised Hoek-Diederichs relation for the rock around the opening.

Report (when the status is `done`):

- `mb`: rock mass constant m_b (-)
- `sigma_cm_mpa`: rock mass uniaxial compressive strength (MPa)
- `em_gpa`: rock mass modulus, Hoek-Diederichs generalised (GPa)

```json answer c12-poor-blasting-disturbance
{
  "status": "",
  "result": {
    "mb": null,
    "sigma_cm_mpa": null,
    "em_gpa": null
  },
  "note": ""
}
```

## Request 2

> A sandstone rock mass has an intact uniaxial compressive strength of 110 MPa, Hoek-Brown constant m_i = 17 and a Geological Strength Index of 63. Taking the disturbance factor D = 0, determine the generalised Hoek-Brown constants m_b, s and a and the uniaxial compressive strength of the rock mass.

Report (when the status is `done`):

- `mb`: rock mass constant m_b (-)
- `s`: rock mass constant s (-)
- `a_hb`: exponent a_HB (-)
- `sigma_cm_mpa`: rock mass uniaxial compressive strength (MPa)

```json answer c12-sandstone-hb-constants
{
  "status": "",
  "result": {
    "mb": null,
    "s": null,
    "a_hb": null,
    "sigma_cm_mpa": null
  },
  "note": ""
}
```

## Request 3

> What value of the Hoek-Brown constant m_i does the book's table of material constants give for intact granodiorite?

Report (when the status is `done`):

- `mi`: Hoek-Brown constant m_i (-)

```json answer appe-mi-granodiorite
{
  "status": "",
  "result": {
    "mi": null
  },
  "note": ""
}
```

## Request 4

> The intact modulus of the sandstone has been measured (30 GPa), GSI is 63 and D is 0; RMR 60 is also available. Which modulus relation should supply the design value of E_m: Hoek-Diederichs generalised, Hoek-Diederichs simplified, the GSI and sigma_ci expression, Bieniawski, or Serafim-Pereira?

Report (when the status is `done`):

- `relation`: one of: hd_generalised, hd_simplified, gsi_sigma_ci, bieniawski, serafim_pereira

```json answer c12-modulus-primary-relation
{
  "status": "",
  "result": {
    "relation": null
  },
  "note": ""
}
```

## Request 5

> A laboratory reports an intact granite with a uniaxial compressive strength of 320 MPa and a Young's modulus of 55 GPa. Against the book's indicative ranges, which of the two values is implausible? Answer sigma_ci or ei.

Report (when the status is `done`):

- `implausible`: one of: sigma_ci, ei

```json answer appe-granite-implausible-value
{
  "status": "",
  "result": {
    "implausible": null
  },
  "note": ""
}
```

## Request 6

> What Hoek-Brown m_i does the book's table of material constants give for limestone?

Report (when the status is `done`):

- `mi`: Hoek-Brown constant m_i (-)

```json answer appe-mi-limestone-no-texture
{
  "status": "",
  "result": {
    "mi": null
  },
  "note": ""
}
```

## Request 7

> An old site report gives the uniaxial compressive strength of a fresh granite as 1500 kgf/cm2. Converted with the book's factor, what is it in MPa, and does it lie within, below or above the book's indicative range for granite?

Report (when the status is `done`):

- `sigma_ci_mpa`: uniaxial compressive strength (MPa)
- `check`: one of: within, below, above

```json answer appe-granite-ucs-kgf
{
  "status": "",
  "result": {
    "sigma_ci_mpa": null,
    "check": null
  },
  "note": ""
}
```

## Request 8

> The design basis for a sandstone tunnel (sigma_ci 110 MPa, m_i 17, GSI 63, E_i 30 GPa) carried a disturbance factor of 0.8, set for the original poor-quality drill-and-blast scheme. The tunnel will now be bored by a TBM. Determine the rock mass uniaxial compressive strength and the generalised Hoek-Diederichs modulus for the TBM drive.

Report (when the status is `done`):

- `sigma_cm_mpa`: rock mass uniaxial compressive strength (MPa)
- `em_gpa`: rock mass modulus, Hoek-Diederichs generalised (GPa)

```json answer c12-tbm-redesign-disturbance
{
  "status": "",
  "result": {
    "sigma_cm_mpa": null,
    "em_gpa": null
  },
  "note": ""
}
```

## Request 9

> Using Bieniawski's linear relation between rock mass modulus and RMR, estimate the deformation modulus of a rock mass rated RMR 42.

Report (when the status is `done`):

- `em_gpa`: rock mass modulus from the Bieniawski relation (GPa)

```json answer c12-bieniawski-poor-rock
{
  "status": "",
  "result": {
    "em_gpa": null
  },
  "note": ""
}
```
