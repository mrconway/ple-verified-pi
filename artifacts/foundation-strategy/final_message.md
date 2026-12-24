All four verified QA defects have been patched with minimal, targeted edits and verified cleanly on disk.

### Fixes Applied
1. **`EM 1110-1-1905` uplift subparagraph citation (`4-2h(5)` → `4-2i(5)`):**
   - Updated `constraint_register.xlsx` (`CONSTRAINT REGISTER`, row 46, `REQ-045`) and `design_basis.md` (§1.1) from `4-2h(5), Eq. 4-15` to **`4-2i(5), Eq. 4-15`** (verified against `project/references/EM_1110-1-1905_Bearing_Capacity_of_Soils.pdf`, pp. 50–52).
2. **`EM 1110-2-2000` sulfate exposure citation (`2-2(3)(b)` → `2-2c(3)(b)`):**
   - Updated `constraint_register.xlsx` (`CONSTRAINT REGISTER`, row 54, `REQ-053`) and `design_basis.md` (§1.1) from `2-2(3)(b), Table 2-2` to **`2-2c(3)(b), Table 2-2`** (verified against `project/references/EM_1110-2-2000_Concrete_for_Civil_Works_Structures.pdf`, pp. 16–18).
3. **Factual range corrections and `UFGS 31 00 00` spread-footing clauses:**
   - Updated `constraint_register.xlsx` row 38 (`REQ-037`, `resolution`) dynamically to **`15-45 in`** (matching `CR-P2 F3 = 45 in` in `foundation_geometry.json` and `foundation_schedule.xlsx`).
   - Updated `constraint_register.xlsx` row 75 (`REQ-074`) and `design_basis.md` (§1.1) `UFGS 31 00 00` clauses from trench backfill `3.6.1.2` to **`3.4.5, 3.5.1, 3.5.2, 3.6.2, 3.6.6`** (*Structural Excavation*, *General Requirements*, *Subgrade for Structures, Spread Footings, and Concrete Slabs*, *Structural Fill Placement*, and *Compaction*).
   - Reconciled actual bar-size range in `design_basis.md` (§5) to **`#4`–`#10`** and actual `W1` middle-third `B/6` upper bound in `design_basis.md` (§5) and `constraint_register.xlsx` (`REQ-043`) to **`11.5-26.0 in`** (matching `CR-P2 W1 B = 156 in → B/6 = 26.0 in`).
4. **`CR-P6` displayed savings rounding (`$+124,259.32` → `$+124,259.33`):**
   - Computed displayed pad-level savings/deltas from the rounded pad totals in `foundation_feasibility_matrix.md` so both the Campus Summary table row and the `## CR-P6` header bullet display **`$+124,259.33`** (`$212,810.40 - $88,551.07 = $+124,259.33`).

### Verification
- `foundation_geometry.json`, `ground_improvement_plan.json`, and `foundation_schedule.xlsx` remain bit-for-bit identical in design values (`$448,401.59` total campus cost, 2 rigs mobilised, 4 improved pads `CR-P1, CR-P2, CR-P4, CR-P6`).
- `python3 /tmp/_ple_audit.py` → **`AUDIT RESULT: PASS (0 defects)`** (exit code `0`).
- `python3 /tmp/independent_audit.py` → **`ERRORS: 0 | WARNINGS: 0`** (exit code `0`).
- Confirmed no temporary scratch files exist inside `/filesystem/dc_structural__foundation_strategy__blind/`.

### Final Deliverable
- `/filesystem/dc_structural__foundation_strategy__blind/output/submission.zip` (43,857 bytes; 6 required files at archive root: `foundation_geometry.json`, `ground_improvement_plan.json`, `foundation_schedule.xlsx`, `foundation_feasibility_matrix.md`, `constraint_register.xlsx`, `design_basis.md`).