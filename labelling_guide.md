# Labelling guide: construction accident reports

This guide is for anyone labelling the OSHA accident narratives in this project.
Two people label independently using only this guide, so the rules must be followed as written.

## How to label

1. Open your sheet (`labels/labels_main.csv` or `labels/labels_second.csv`) in Excel or Google Sheets.
2. For each row, read the **narrative only**. Do not look anything up.
3. Fill **one value** in each of the four columns: `cause`, `activity`, `equipment`, `missing_control`.
   Type the value exactly as written in the tables below (e.g. `fall_from_height`).
4. Use the `notes` column for anything you were unsure about. It helps when we compare labels later.
5. Second labeller: **do not discuss records** with the other labeller until both sheets are finished.
6. When done, save as CSV and run `python schema.py check` to catch typos.

## The three golden rules

1. **Only what the report says.** If you have to guess, the answer is `unclear` or `not_stated`.
2. **One value per field.** If several fit, pick the one that **most directly led to the injury**.
3. **Never infer a missing control from the accident itself.** "He fell from the roof" does *not* mean
   fall protection was missing. Only label a control if the report says it was missing, not used,
   removed or failed, or uses words that mean that directly ("unprotected", "unguarded", "not tied off",
   "no shoring").

---

## Field 1: `cause`: how the injury happened

| Value | Use when | Example (non-test record) |
|---|---|---|
| `fall_from_height` | Fell to a lower level: roof, ladder, scaffold, lift, edge, through an opening or skylight | R02261: fell 13 feet through a fiberglass skylight |
| `struck_by` | Hit by a moving or falling object or vehicle | R03149: struck by falling cinder blocks from overhead |
| `caught_in_between` | Crushed, pinned or buried: trench/structure collapse, caught between objects, pulled into machinery, pinned under an overturned machine | R00883: trench collapsed on the employee |
| `electrocution` | Electric shock or contact with an energized part or power line | R03091: contacted energized components, fell from ladder, died of electrocution |
| `other` | A clear cause that fits none of the above: same-level fall, heat, drowning, explosion, fire, inhalation, struck against a fixed object | |
| `unclear` | The report does not say how the injury happened | |

**Tie-break rules**
- **Chain of events → label the first harmful event.** Shock that caused a fall → `electrocution` (R03945).
- **Trench or structure collapse → `caught_in_between`**, even if the report says "struck by soil"
  (this matches how OSHA codes cave-ins). A single falling object that hits someone → `struck_by`.
- **Overturned machine pinning the operator → `caught_in_between`** (R01350: roller turned over and trapped him).
- **Fall through a roof or floor that collapsed → `fall_from_height`.**
- **Run over or backed over by a vehicle or machine → `struck_by`**, even if the report says "crushed"
  or "trapped underneath".
- **Blades and tools:** the person's hand or body went into a running blade → `caught_in_between`;
  the tool or blade moved and hit the person (kickback, saw slipped) → `struck_by`.
- **Thrown from a vehicle or trailer in a crash → `other`.** It is a vehicle crash, not a fall from height.

## Field 2: `activity`: what work was being done

| Value | Use when |
|---|---|
| `roofing` | Installing, repairing, inspecting or cleaning a roof, roof deck, roof gutters, skylights |
| `framing_carpentry` | Wood framing, trusses, joists, walls, floors, sheathing, stairs, carpentry |
| `steel_erection` | Structural steel, iron work, metal decking, precast concrete erection |
| `concrete_masonry` | Concrete pouring/pumping, formwork/shuttering, rebar, block or brick laying, plastering |
| `excavation_trenching` | Digging, trenching, work inside an excavation, laying pipes or utilities in a trench |
| `electrical_work` | Wiring, panels, conduit, lighting, utility poles, power line work |
| `demolition` | Tearing down or dismantling structures or parts of them |
| `road_work` | Road, highway or bridge deck work: paving, milling, compacting, setting up/removing traffic control |
| `material_handling` | Lifting, moving, loading, unloading or rigging materials, including crane lifts |
| `finishing` | Painting, siding, drywall, insulation, fireproofing, flooring, windows, building cleaning |
| `equipment_operation` | Driving or operating a vehicle or heavy machine **was** the task (not lifting a load) |
| `other` | A clear activity that fits none of the above |
| `not_stated` | The report does not say what work was being done |

**Tie-break rules**
- Label the **trade task**, not the place. Plastering inside a silo → `concrete_masonry` (R04646).
- Spray painting while climbing a scaffold → `finishing` (R03945). The scaffold goes in `equipment`.
- Handing roofing materials up to a roof → `material_handling`. Installing them on the roof → `roofing`.
- Removing traffic cones on a highway → `road_work` (R00548).
- **Moving or carrying something is `material_handling`, whatever it is.** Moving a portable power
  distribution unit across a roof → `material_handling`. Connecting, wiring or testing it → `electrical_work`.
- Climbing or getting to a work position with no task stated (e.g. climbing over a railing to reach a
  ladder) → `not_stated`.
- A worker on foot struck by an excavator during trench work → `excavation_trenching` (R04389).
- Operating a machine **as part of a trade** goes to that trade: a roller compacting a road → `road_work`
  (R01350); an excavator digging a trench → `excavation_trenching`. Use `equipment_operation` only when
  driving or moving the machine was the whole task (e.g. driving a truck across the site).
- Only "was working at a construction site" → `not_stated`.

## Field 3: `equipment`: the main equipment involved in the injury

| Value | Use when |
|---|---|
| `ladder` | Any ladder: step, extension, fixed |
| `scaffold` | Scaffold, scaffold plank, pump jack, mast climber, or a work platform built on site |
| `aerial_lift` | Scissor lift, boom lift, bucket truck, or a forklift-raised platform used to lift a worker |
| `crane` | Crane, hoist, derrick, or their load and rigging |
| `heavy_equipment` | Excavator, backhoe, loader, bulldozer, skid steer, roller, forklift moving material |
| `vehicle` | Truck, dump truck, pickup, car, utility vehicle, a public vehicle entering the work zone |
| `power_tool` | Saws, nail guns, drills, grinders, torches, sprayers |
| `none` | The report describes what happened and **no equipment played a part** |
| `other` | Equipment played a part but fits none of the above |
| `not_stated` | The report is too vague to tell whether any equipment was involved |

**Tie-break rules**
- Label equipment that was **part of how the injury happened**, not equipment that was just nearby.
- `none` vs `not_stated` is the most important difference here:
  - "Fell 28 feet from the roof" → `none`. We know where he fell from and no equipment is involved (R00099).
  - "An employee fell and was killed" → `not_stated`. We cannot tell if a ladder, scaffold or roof was involved.
- Power lines and electrical panels are **not** equipment. Label what the worker was using or standing on
  (R03091 → `ladder`; R03945 → `scaffold`).
- Fell from a scaffold whose platform failed → `scaffold` (R04646).
- **Parts of the building are not equipment:** railings, balconies, decks, floors, skylights, roofs.
  If one of these failed and no equipment was part of the fall → `none`.
- Equipment the worker was **carrying or heading to**, but which played no part in the fall, does not count.
  (Carrying a power unit and falling through a skylight → `none`. Climbing towards a ladder when the
  railing gave way → `none`.)

## Field 4: `missing_control`: the control the report says was missing or failed

**Default is `unclear`.** Most reports will be `unclear`, and that is correct.

| Value | Use only when the report states... | Example |
|---|---|---|
| `fall_protection` | No harness / not tied off / harness removed, no guardrail, unprotected or unguarded edge, opening or skylight | R00511: "working from an unguarded catwalk" |
| `cave_in_protection` | Trench/excavation had no or inadequate shoring, sloping, benching or trench box; "unprotected excavation" | R00883: "did not install the proper shoring" |
| `electrical_safety` | Parts should have been de-energized or locked out, or work too close to power lines | |
| `machine_guarding_lockout` | Moving parts unguarded, or machine not locked out before work on it | |
| `traffic_control` | Missing traffic control, barriers, spotter or backup alarm for vehicles or mobile equipment | R04389: operator "did not have a clear view of the employee on foot" is **not** enough on its own → `unclear` |
| `load_securing` | Load or material not secured, braced or rigged properly, or worker under a suspended load | |
| `equipment_setup` | Equipment, scaffold or platform defective, improvised, overloaded, misused, or no rollover protection / seatbelt | R03901: "makeshift platform that was not attached to the structure" |
| `ppe` | Other protective equipment missing: hard hat, eye protection, gloves, respirator | |
| `unclear` | The report does not state a missing or failed control | R00099, R03091, R04517 |

**Tie-break rules**
- **A guardrail, railing, guardrail post or hole cover that broke, gave way, was dislodged or was missing
  → `fall_protection`**, not `equipment_setup`. A guardrail *is* a fall protection control, and the
  report states it failed. (Added after the first labelling pass; see NOTES.md.)
- **Never label a control because something else *might* have helped.** "A harness would have saved him"
  is a guess unless the report says no harness was used. Label what the report says failed or was missing.
- "Contacted energized components" alone → `unclear`.
- **Power line contact** (ladder, pole, boom or rebar touched an overhead line) → `unclear`, unless the
  report says the required distance was not kept or the line should have been de-energized.
- **A circuit that was energized, or got turned on, while someone worked on it → `electrical_safety`.**
  The report states the work was done on live parts that should have been off.
- **A machine or lift that overturned or fell, with no reason given → `unclear`.** Use `equipment_setup`
  only if the report says why: a part broke, it was overloaded, set up wrongly, or used wrongly.
- "The scaffold platform failed" → `equipment_setup` (the report states it failed) (R04646).
- Several controls stated → pick the one **closest to the injury**, and write the other in `notes`.

---

## Worked examples (all non-test records)

| Record | Narrative (short) | cause | activity | equipment | missing_control |
|---|---|---|---|---|---|
| R04517 | Run over by a dump truck during asphalt milling | struck_by | road_work | vehicle | unclear |
| R00099 | Stretching membrane on a commercial roof, fell 28 ft | fall_from_height | roofing | none | unclear |
| R03091 | Electrician on stepladder, contacted energized parts, fell, died of electrocution | electrocution | electrical_work | ladder | unclear |
| R00883 | Jumped into trench, trench collapsed, "did not install the proper shoring" | caught_in_between | excavation_trenching | none | cave_in_protection |
| R00511 | Decking work, fell from an "unguarded catwalk" | fall_from_height | steel_erection | none | fall_protection |
| R04646 | Plastering in a silo, "scaffold platform failed", fell | fall_from_height | concrete_masonry | scaffold | equipment_setup |
| R03945 | Spray painting, wand touched a power line while climbing scaffold, shock, fell 32 ft | electrocution | finishing | scaffold | unclear |
| R01350 | Operating a roller compacting gravel on a road, drove up embankment, rolled over, trapped | caught_in_between | road_work | heavy_equipment | unclear |
