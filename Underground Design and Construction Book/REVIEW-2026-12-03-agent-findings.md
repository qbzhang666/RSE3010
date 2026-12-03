# Book inconsistencies found while building the book agent (3 Dec 2026)

While building tools and golden tests from every chapter, the agents recomputed the book's printed numbers from its
own equations. The tools follow the book's equations; where a printed value differs, the test checks the equation
and notes the printed value.

**Status (3 Dec 2026): groups A and B are corrected in the book** (17 edits in 12 files, as suggested below; A5 adds
the thin-ring limit to Appendix D: capacity about 6 per cent higher and stiffness about 8 per cent lower than the
thick-cylinder forms for the 0.5 m ring, and the Ch 18 table caption says the rings use the thin-ring forms).
Groups C and D are open.

## A. Statements that the book's own equations contradict (worth fixing)

1. **Ch 8, lines 271-273**: says the upper-bound case with high horizontal stress governs "stress-induced failure in
   the sidewalls". By the book's Kirsch result the sidewall stress (3 - k) sigma_v is largest at the LOWER bound
   (k = 0.4 at 1000 m: 70.2 MPa against 27.0 MPa at k = 2.0). High horizontal stress raises the crown and invert
   stress. Suggest: "governs spalling and stress-induced failure in the crown and invert".
2. **Ch 20, lines 129-130**: "The compressibility ratio has the same function for the axial mode." Appendix D (lines
   371-372) and Wang (1993) give C the ring thrust in ovaling, not the longitudinal axial mode. Suggest: "The
   compressibility ratio governs the ring thrust in the same mode."
3. **Ch 11, lines 1003-1006 against Appendix E, lines 59-61**: Ch 11 says the modulus ratios 273 (sandstone) and 235
   (limestone) are "each within the range usual for its rock type"; Appendix E gives roughly 230-250 for sandstone
   and 280-670 for limestone, so both lie outside. Either widen the appendix ranges or say "close to".
4. **Ch 25, line 197 (fig:r3d-freeze-wall caption)**: "Columns of 0.45 to 1.05 m radius merge into a closed wall".
   The merged columns in the render data are 0.70 to 1.05 m; equal 0.45 m columns at 1.17 m spacing cannot close
   (closure radius 0.585 m). Suggest "0.70 to 1.05 m".
5. **Ch 18 against Appendix D**: Ch 18 says the element expressions are collected in Appendix D, but Appendix D
   prints the thick-cylinder ring expressions (0.2 m shell: 1.24 MPa, 244.9 MPa/m), while Table tab:support-element-scc
   and Ch 16 use the thin-ring forms (1.26 MPa, 236.4 MPa/m). Say which form the table uses, or print both.
6. **Appendix D line 256 against Appendix E lines 254-256**: D heads the tie expression "bolts and cables
   (ungrouted)"; E says the appendix does not treat cables. Reconcile.
7. **Ch 5, line 369 (fig:gsi-strength-sensitivity caption)**: "a factor of about 1.8 per 10 points whatever the
   starting GSI"; the equations give 2.02 from GSI 25 to 35. Suggest "about 1.8 to 2".
8. **Ch 6, line 96 (fig:support-scale caption)**: "one to two orders of magnitude finer than any decision"; core
   against route selection is about 4.5 orders. Suggest "two to five orders" or restrict the claim.

## B. Printed values that round differently from the book's own equation

| Where | Printed | Equation gives |
|---|---|---|
| Ch 3, line 236, fig:sus-lining-carbon caption | D_i/t = 18 costs 40 % more | 41.0 % |
| Ch 5, line 458, fig:mwd-specific-energy caption | e_s = 87 MJ/m3 | 87.5 (88) |
| Ch 11, line 1082, tab:intact_strength_results, sandstone tension | -6.5 MPa | -6.45 (-6.4) |
| Ch 12, lines 424 and 443, sigma_1m^f at 12.15 MPa, D = 0 | 91.2 MPa | 91.15 (91.1) |
| Ch 13, line 398, fig:face-pressure-window caption | window closes at about 1.6 m | 1.51 m (about 1.5 m) |
| Appendix E, line 61, sandstone modulus ratio | 230 to 250 | 235 to 250 |
| Appendix E, lines 61-62, granite and gneiss | 280 to 400 | gneiss alone 280 to 375 |

## C. Missing information that stops a reader reproducing a figure

1. **Ch 26, line 167 (fig:deflection-ratio caption)**: the building's position across the trough (from 6 m on one
   side to 24 m on the other) is given only in the render caption; the printed ratios depend on it.
2. **Ch 13**: the wedge-silo earth-pressure coefficients (K = 0.8 in the silo, 0.4 on the wedge) are not printed; the
   plotted pressures depend on them.
3. **Ch 6, line 249**: the kriging mean (50) is not given; **line 328**: the "moderate" confidence band (1-3 m) is
   not stated.
4. **Ch 4**: rockhead is not defined in words (the script places it at the base of grade IV); the Barton peak angle
   is capped at 70 degrees in the figure but not in the text.
5. **Ch 7, lines 106 and 194**: "about a third for a threefold change in radius" holds only for H of about 50 m or
   more; "six times wider" should say at which settlement level (half the maximum).

## D. Wording and notation

1. **Ch 8, lines 88-92**: sigma_h is defined as the minimum horizontal stress and then used as the average of the two
   in k = sigma_h/sigma_v.
2. **Ch 22, line 420**: smooth blasting "fires the perimeter last", while fig:blast-round fires the lifters after the
   contour (7 then 8).
3. **Ch 6, line 225**: "about 95 per cent of the sill" is 95 per cent of the structured part (96 per cent of the
   sill).
4. **Appendix E tab:mi**: no shale or mudstone row although tab:intact-props groups them; Ch 11 prints both.
5. **Figure scripts**: f5.py draws the RMR class bands at 20/40/60/80 against the table's 21/41/61/81; f9.py draws
   the umbrella pipes at 10 per cent against the caption's 7 per cent; f1.py labels the roughness term i, the symbol
   the caption uses for the Patton angle; f7.py comments name "Appendix F" for Appendix D.
