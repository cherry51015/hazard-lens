# What the data can and cannot say (Task 3)

Produced by `python analyze.py`. Labels: the LLM's labels on all 1,067 records (9 accidents written
twice are counted once, see NOTES.md). Outcome: OSHA's coded `Degree of Injury` (Fatal / Nonfatal).
Full tables: `outcome_by_pair.csv`, `outcome_by_cause.csv`, `outcome_by_activity.csv`, `top_pairs.csv`.

## 1. Every record is already a death or a serious injury
Since 2015 OSHA only requires employers to report deaths, in-patient hospitalisations, amputations and
eye losses. So the file has no minor injuries at all: **759 of 1,067 (71%) are deaths**, and the other
308 are serious injuries, mostly hospitalisations. "Which pairs most often end in death or
hospitalisation" therefore means "which pairs come up most often in these reports".

## 2. The pairs that come up most often
Pairs with a stated activity and at least 10 reports, ranked by number of reports:

| Activity | Cause | Reports | Deaths | Death share (95% interval) | Missing control named most |
|---|---|---|---|---|---|
| roofing | fall from height | 144 | 100 | 0.69 (0.61–0.76) | fall protection |
| material handling | fall from height | 80 | 51 | 0.64 (0.53–0.73) | fall protection |
| framing / carpentry | fall from height | 61 | 34 | 0.56 (0.43–0.67) | fall protection |
| material handling | struck by | 61 | 46 | 0.75 (0.63–0.84) | load securing |
| steel erection | fall from height | 58 | 39 | 0.67 (0.54–0.78) | fall protection |
| excavation / trenching | caught in or between | 53 | 41 | 0.77 (0.64–0.87) | cave-in protection |
| finishing | fall from height | 52 | 39 | 0.75 (0.62–0.85) | fall protection |
| concrete / masonry | fall from height | 48 | 31 | 0.65 (0.50–0.77) | fall protection |
| other | fall from height | 45 | 30 | 0.67 (0.52–0.79) | fall protection |
| road work | struck by | 43 | 37 | 0.86 (0.73–0.93) | traffic control |

- **Falls from height are half of all reports** (527 of 1,067), led by roofing.
- By cause, the death share is highest for **electrocution (0.89)** and lowest for falls (0.66).
- **Road work + struck by** (vehicles backing over or hitting workers) has one of the highest death
  shares. Road work is Rodic's core business, so this is the pair I would put first in a toolbox talk.

## 3. Why these reports cannot tell you how risky an activity is
1. **No denominator.** Risk is accidents divided by exposure (worker-hours, number of workers doing the
   task). The file only has the accidents. Roofing tops the list partly because a lot of people do
   roofing. Without hours worked per activity, "most reports" is not "most dangerous".
2. **Only the worst outcomes are in the file.** No minor injuries and no near-misses, so the file cannot
   show how often an activity leads to harm at all, only what the worst cases looked like.
3. **The death share is not a death rate.** Deaths are always reported and investigated; serious injuries
   are reported by the employer and are more likely to be missed. That pushes every death share up, and
   by different amounts per cause. Electrocution's 0.89 partly reflects that a non-fatal shock rarely
   leads to a hospital stay, so it rarely lands in this file.
4. **Small groups.** 41 of the 65 activity-cause pairs have fewer than 10 reports. Even for ranked pairs
   the intervals are wide: framing falls 0.43–0.67, concrete falls 0.50–0.77. Most differences between
   pairs in the table are within each other's intervals.
5. **Labels have errors.** The LLM's activity is right about 57% of the time on the test set (cause 93%),
   so pair counts mix in some wrong activities. A check on the 149 test records shows the death share by
   cause hardly changes between my hand labels and the LLM's labels (e.g. falls 0.71 vs 0.70,
   electrocution 0.94 vs 0.94; `label_check.csv`), but activity-level numbers are less reliable.
6. **Reports say what the inspector wrote down.** A missing control is labelled only when the report
   states it, so "unclear" does not mean the control was in place. Activity is not stated in 51 reports.
7. **One accident, one record.** Accidents with several injured workers were counted once (duplicate
   narratives removed), keeping the first worker's outcome. Multi-victim accidents (trench collapses,
   explosions) are under-counted.
8. **Different place and time.** US sites, 2015–2017, US rules and US equipment. Indian sites differ in
   work methods, equipment, enforcement and reporting, so the shares should not be carried over as numbers.

## 4. What the data is good for
- **Which accident patterns repeat** among serious accidents, and the **controls the reports say were
  missing** (fall protection on roofs, cave-in protection in trenches, traffic control on roads).
  That is exactly what a toolbox talk needs, and it is what the warning tool (Task 4) uses.
- Real, specific stories ("backed over while walking across a driveway being paved") that make a
  toolbox talk less generic than a rule list.
- To actually measure risk, Rodic would need its own exposure data (hours per activity per site) and its
  own near-miss reports, counted the same way across sites.
