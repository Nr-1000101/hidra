# Force-field parameters

`openff_unconstrained-2.3.0.offxml`: OpenFF Sage 2.3.0 (unconstrained variant), The Open Force Field Initiative,
https://github.com/openforcefield/openff-forcefields (release 2026.09.0, `openforcefields/offxml/`), licensed under
CC-BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Unmodified copy.

Used by `../thermal.py` only for its bonded parameters (bond, angle, proper and improper torsion stiffness), matched on
the molecular graph with RDKit; no OpenFF software is needed. To update, replace the file, point `thermal.SAGE_OFFXML`
at it, refit `thermal.CALIBRATION` (the research repository's `thermal_calibration.py --fit`; not included here).
