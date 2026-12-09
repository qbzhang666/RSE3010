<!-- agent lab sheet w07 1abfe604 -->
# Agent lab, week 7: Analytical methods: convergence-confinement

Book: Chapter 16, Analytical Methods and Ground–Support Interaction; Chapter 18, Support and Reinforcement.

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
python "Agent Lab\lab.py" start 7
python "Agent Lab\lab.py" tools 7
```

`start` puts this sheet in `Agent Lab\work\week07.md`. Every tool call you make with `lab.py call` is logged to
`Agent Lab\work\week07-audit.jsonl`; `start 7` again switches the log back to this sheet (your answers are kept).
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
python "Agent Lab\lab.py" score "Agent Lab\work\week07.md"
```

Submit two files, not renamed: `week07.md` and `week07-audit.jsonl` (in `Agent Lab\work`).

## Request 1

> Unsupported circular tunnel, radius 4.75 m, far-field stress 16 900 kPa (hydrostatic). Rock mass modulus 2.12 GPa, Poisson's ratio 0.22, friction angle 23.8 degrees, cohesion 1720 kPa. How far does the plastic zone extend from the tunnel centre, and how much does the wall converge?

Report (when the status is `done`):

- `rp_m`: plastic radius measured from the tunnel centre (m)
- `u_mm`: wall convergence (mm)

```json answer w07-r1
{
  "status": "",
  "result": {
    "rp_m": null,
    "u_mm": null
  },
  "note": ""
}
```

## Request 2

> Split sets 39 mm in diameter and 2.4 m long, rated at 100 kN each, are installed on a 1.2 m by 1.2 m pattern. Treating the pattern as an equivalent boundary support with the bolt tie expression (steel modulus 200 GPa, anchor and plate deformation neglected), what support stiffness does it provide and at what displacement does it reach its capacity?

Report (when the status is `done`):

- `ks_mpa_per_m`: support stiffness of the pattern (MPa/m)
- `usm_mm`: displacement at capacity (mm)

```json answer w07-r2
{
  "status": "",
  "result": {
    "ks_mpa_per_m": null,
    "usm_mm": null
  },
  "note": ""
}
```

## Request 3

> Pattern bolts of 25 mm diameter, 4 m free length, 200 kN capacity and steel modulus 200 GPa are installed at 1.5 m circumferentially and 1.5 m longitudinally. Taking the anchor and plate constant Q as zero, what are the maximum support pressure, the support stiffness and the displacement at which the pattern reaches its capacity?

Report (when the status is `done`):

- `psm_mpa`: maximum support pressure (MPa)
- `ks_mpa_per_m`: support stiffness (MPa/m)
- `usm_mm`: displacement at capacity (mm)

```json answer w07-r3
{
  "status": "",
  "result": {
    "psm_mpa": null,
    "ks_mpa_per_m": null,
    "usm_mm": null
  },
  "note": ""
}
```

## Request 4

> In weak ground where the plastic zone will reach about twice the tunnel radius, which longitudinal deformation profile should be used to set the convergence at installation: Vlachopoulos-Diederichs or Panet? Answer with the name.

Report (when the status is `done`):

- `profile`: one of: vlachopoulos_diederichs, panet

```json answer w07-r4
{
  "status": "",
  "result": {
    "profile": null
  },
  "note": ""
}
```

## Request 5

> Chain-link mesh is pinned under the bolt plates across a tunnel crown. Is it acting as reinforcement, support or retention? Answer with one word.

Report (when the status is `done`):

- `role`: one of: reinforcement, support, retention

```json answer w07-r5
{
  "status": "",
  "result": {
    "role": null
  },
  "note": ""
}
```

## Request 6

> Steel sets with a cross-sectional area of 5000 mm2, yield stress 275 MPa and modulus 200 GPa are placed at 1.0 m spacing in a tunnel of radius 4.75 m. Assuming full blocking, what maximum support pressure and stiffness do they provide?

Report (when the status is `done`):

- `psm_mpa`: maximum support pressure (MPa)
- `ks_mpa_per_m`: support stiffness (MPa/m)

```json answer w07-r6
{
  "status": "",
  "result": {
    "psm_mpa": null,
    "ks_mpa_per_m": null
  },
  "note": ""
}
```

## Request 7

> A 9.5 m diameter circular tunnel is driven at 650 m depth where the in-situ stress is hydrostatic at 16.9 MPa. Rock mass: E_m 13.52 GPa, nu 0.22, phi 31.5 degrees, c 2.85 MPa. A 0.5 m concrete lining (60 MPa, 40 GPa, nu 0.25) goes in 3 m behind the face. With the convergence-confinement method and the Vlachopoulos-Diederichs profile, give the unsupported convergence and the lining factor of safety.

Report (when the status is `done`):

- `u_max_mm`: unsupported convergence of the wall (mm)
- `fos`: factor of safety of the lining (-)

```json answer w07-r7
{
  "status": "",
  "result": {
    "u_max_mm": null,
    "fos": null
  },
  "note": ""
}
```

## Request 8

> Use the convergence-confinement method to find the lining factor of safety for a circular tunnel of radius 4.75 m where the vertical stress is 8 MPa and the horizontal stress is 20 MPa. Rock mass: E_m 2.12 GPa, nu 0.22, phi 23.8 degrees, c 1.72 MPa; 0.5 m concrete lining (60 MPa, 40 GPa, nu 0.25) installed 3 m behind the face.

Report (when the status is `done`):

- `fos`: factor of safety of the lining (-)

```json answer w07-r8
{
  "status": "",
  "result": {
    "fos": null
  },
  "note": ""
}
```

## Request 9

> A circular tunnel of radius 4.75 m sits in a hydrostatic stress field of 16.9 MPa. The rock mass has E_m = 2.12 GPa, Poisson's ratio 0.22, friction angle 23.8 degrees and cohesion 1.72 MPa. A 0.5 m concrete lining (strength 60 MPa, modulus 40 GPa, Poisson's ratio 0.25) is installed 3 m behind the face. Using the convergence-confinement method with the Vlachopoulos-Diederichs profile, what are the factor of safety of the lining, the equilibrium support pressure and the convergence before the lining acts?

Report (when the status is `done`):

- `fos`: factor of safety of the lining (-)
- `p_eq_mpa`: equilibrium support pressure (MPa)
- `us0_mm`: convergence before the support acts (mm)

```json answer w07-r9
{
  "status": "",
  "result": {
    "fos": null,
    "p_eq_mpa": null,
    "us0_mm": null
  },
  "note": ""
}
```
