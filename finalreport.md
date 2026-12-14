# Elephant–Human Conflict Landscape Priority Assessment

## Project study and viva preparation guide

**Study area:** Kaziranga-influenced landscape, Assam, India  
**Prediction unit:** H3 hexagonal map cell and year  
**Purpose:** rank landscape cells for field verification and planning  
**Models compared:** LightGBM, Logistic Regression, Random Forest, and a past-conflict baseline

---

## 1. The project in one minute

This project turns historical, reported human–elephant conflict records into a map of **relative priority by landscape cell**. We cleaned the conflict data, divided the area into approximately 0.74 km² H3 hexagons, calculated terrain, land-cover, infrastructure-distance, and past-conflict features for each cell-year, and trained three classifiers to rank cells that contain reported conflicts above sampled background cells.

The dashboard lets a user choose LightGBM, Logistic Regression, or Random Forest and inspect the selected model’s map, summary cards, ranked cell table, and feature influence. A separate benchmark compares all three models with a simple past-conflict ranking baseline on 2022 validation and 2023 test data.

The system is a **decision-support prototype**. Its scores are not calibrated probabilities of a future incident. The input records are presence-only: they record reported incidents, but do not establish that cells without reports were conflict-free.

### Short answer for a presentation

> We built a cell-level spatial ranking system from historical conflict reports and landscape features. We trained three different classifiers on the same time split, compared them with a past-conflict baseline, and made their maps explorable in a dashboard. The project helps identify cells for field verification; it does not predict elephant locations or guarantee future incidents.

---

## 2. What problem are we trying to solve?

Conflict records are points: a latitude, longitude, year, and source. A forest or wildlife team, however, needs to make decisions about **areas**: where to verify conditions, investigate recurring conflict, review infrastructure or land-cover context, or consider mitigation. The project therefore aggregates the landscape into cells and estimates a relative score for each cell-year.

The main questions are:

1. Where have conflict reports occurred, and how has the reporting changed over time?
2. Which landscape characteristics and past reports are associated with cells containing a reported conflict?
3. Can models rank the observed presence cells above sampled background cells in later years?
4. Which cells could be considered first for human field review?

The project does **not** answer whether an elephant is currently in a cell, whether a specific future attack will happen, or whether a cell without a report was safe.

---

## 3. Data and its limitations

### 3.1 Conflict records

The raw file is `Elephant Human Conflict EDA/HEC_2018_2024_combined.csv`. It contains 5,116 rows and four columns: `latitudeDD`, `LongitudeD`, `HEC_Source`, and `Year`.

The audit retained **5,096 rows** and excluded 20 malformed records:

- 9 rows had `(0, 0)` coordinates and blank years.
- 11 rows had malformed or out-of-range coordinates, including an apparent longitude typo and possible latitude/longitude swaps.

The records cover 12 observed years: **2004–2010 and 2019–2023**. There are no records for 2011–2018 or 2024. These are gaps in the supplied export. They must not be treated as zero-conflict years.

The data contains 2,663 exact repeated rows beyond the first copy (52.3% of cleaned rows). There are 2,433 distinct four-field rows and 2,058 unique coordinate pairs. The largest repeated-coordinate count is 78. A repeated row could represent duplicate reporting, a merge artifact, or a genuine repeat event; the data alone cannot decide. We preserve the raw file and record the cleaning decisions. For the model’s past-density feature, the default `deduped` mode removes exact `(latitude, longitude, source, year)` repeats so they do not inflate counts. Presence labels are binary cell-years, so repeats do not create multiple positive labels in one cell-year.

The two source cohorts cover disjoint periods: `HEC_2004_2010` (3,129 records) and `HEC_2018_2024` (1,967 records, actually 2019–2023). They may have different collection and reporting practices. A comparison across them may reflect a change in data collection as well as a change in conflict patterns.

In 2023 the raw file contains 119 record rows, but the held-out benchmark has 67 positive cell-year rows. Those are different counts: multiple record rows can fall into the same hexagon and year, and the benchmark uses unique positive cell-years plus the same number of sampled background cell-years.

### 3.2 EDA: what it did

The existing `Elephant Human Conflict EDA/EDA.py` is a descriptive analysis pipeline. It inspects and cleans the input, summarizes missing values, coordinates, years and duplicates, analyzes spatial and temporal patterns, groups locations into exploratory grids, examines clusters and densities, and creates visualizations. Its cleaned-data and summary outputs were independently recomputed and matched during the project audit.

The EDA’s approximate **0.009-degree grid** and KDE bandwidth were exploratory. Degrees are not a fixed metric distance, and a 0.01-radian haversine KDE bandwidth is approximately 64 km. Those settings are not the cell definition or kernel used by the production ML pipeline. The ML pipeline instead uses an H3 grid and projected metric distances.

EDA is useful for understanding the data and spotting issues. It is not the benchmark model and its exploratory density plots are not the source of the reported ML evaluation metrics.

### 3.3 Environmental and infrastructure data

The ML features combine conflict history with static landscape context:

- OpenStreetMap features for forest, roads, railways, water, and settlements.
- Copernicus GLO-30 elevation, processed to a working 30 m grid.
- ESA WorldCover 2021 tree-cover class for the forest fraction.
- Reported conflict events for the past-conflict density feature.

The OSM, elevation, and land-cover layers are a **single contemporary snapshot** rather than a year-by-year historical reconstruction. Therefore, a map for an earlier year is a hindcast using current covariate layers and that year’s leakage-safe past-conflict history. It should not be described as a reconstruction of the exact landscape that existed in that year.

The audit acquired a Nagaon–Sonitpur–Biswanath district-union boundary and confirmed that it covers all 5,096 cleaned conflict records. **Implementation detail:** the current `ml/src/grid.py` creates the modelling grid by polyfilling the configured study bounding box, not by clipping every hexagon to the district polygon. Edge cells can therefore extend outside the district-union outline. The boundary acquisition is recorded for provenance and coverage checks; do not claim the generated grid is a polygon-clipped district grid.

---

## 4. Why cells? Why hexagons? Why approximately 1 km² instead of 5 km²?

### Why aggregate to cells?

The response records are event points, while a field team needs a manageable spatial unit to compare areas. A cell provides a consistent unit for joining an event to landscape features, creating labels, assigning a score, and ranking areas.

Cell aggregation also avoids pretending that the model predicts the location of an individual elephant. The output concerns landscape cells associated with reported conflict patterns.

### What is H3?

H3 is a hierarchical global indexing system for hexagonal cells. Each cell has a unique identifier such as `883c526db7fffff`; the identifier encodes its location and resolution. The code uses H3 v4 to map latitude/longitude points to cells, create parent cells for spatial-block diagnostics, and obtain the cell polygon boundary for the map.

At **H3 resolution 8**, the average cell area is approximately **0.74 km²**. The project’s grid contains 12,115 cells. It is near the intended “about 1 km²” scale, but it is a hexagon tessellation, not a 1 km by 1 km square grid.

### Why hexagons?

Hexagons provide a regular tessellation with six immediate neighbors and less directional bias than a square grid for many neighborhood operations. H3 also supplies stable cell IDs, parent/child resolutions, and geographic cell boundaries, which makes it practical for event assignment and map display.

This is a design choice, not proof that hexagons are scientifically superior for every HEC study. A square grid can also be valid if its size, projection, and alignment are defined carefully. H3 was selected because this project needed a consistent, hierarchical cell index and the H3 tooling fit the data pipeline.

### Why not 5 km by 5 km squares?

A 5 km by 5 km square covers 25 km². That is roughly 34 times the area of a 0.74 km² H3 resolution-8 cell. Such a large unit can merge very different settings—settlement edges, roads, forest, waterways, and conflict locations—into one average. It can make a useful overview but can be too coarse for local field prioritization.

The approximately 1 km² target preserves more local variation while still smoothing individual point locations into a landscape unit. It is a compromise: smaller cells create many sparse cell-years; larger cells blur local differences. The project selected resolution 8 as the nearest H3 level to the stated 1 km² target, but it did **not** conduct a formal resolution-sensitivity experiment. A future study should compare several cell sizes and check whether rankings remain stable.

---

## 5. End-to-end project workflow

1. **Audit the source.** Count rows, inspect columns, coordinate ranges, missing values, years, duplicates, source cohorts, and coverage. Keep the raw CSV unchanged.
2. **Ingest and clean.** Rename fields to canonical names, categorize exclusions, preserve duplicates in the adjudicated event table, and project event coordinates to UTM zone 46N (EPSG:32646) for metric calculations.
3. **Build the grid.** Polyfill the configured study bounding box with H3 resolution 8. The grid includes cells without reported conflicts as possible accessible background candidates.
4. **Create features.** For every cell, compute distance and terrain/land-cover features. Cross each cell with all 12 observed years and calculate past-conflict density using events strictly earlier than the target year.
5. **Create labels.** For each observed year, label a cell `1` if it contains at least one reported conflict record that year. Draw an equal number of background cells labeled `0` from eligible cells outside a 5 km buffer around prior events. Leave all other cell-years unlabeled and out of training.
6. **Split by time.** Train on 2004–2010 and 2019–2021; validate on 2022; reserve 2023 as the final test year. The year gap remains a gap.
7. **Train models.** Fit LightGBM, standardized Logistic Regression, and Random Forest using the same nine features and training rows. LightGBM uses 2022 for early stopping. The two scikit-learn comparators use fixed settings and do not use 2023 for fitting or tuning.
8. **Evaluate rankings.** Compute PR-AUC, ROC-AUC, and threshold-based recall at the nominal top 10% for 2022 and 2023. Compare each learned model with the past-conflict baseline using paired bootstrap confidence intervals.
9. **Score complete map layers.** Score all 12,115 cells for each observed year with all three learned models. Store outputs in SQLite and export year-specific GeoJSON maps.
10. **Serve and explore.** FastAPI serves model- and year-filtered map cells and priority rows. The Next.js dashboard uses MapLibre for maps, a model selector shared across model-dependent sections, and Recharts for feature influence.

### Main technologies

| Part | Technology | Role |
|---|---|---|
| Data processing | Python, pandas, GeoPandas, Shapely | Cleaning, joins, geometry, spatial feature preparation |
| Spatial indexing | H3 v4 | Cell IDs, event-to-cell assignment, hexagon boundaries |
| Geospatial layers | OSM, Rasterio, rasterstats | Infrastructure, terrain, land-cover inputs |
| Distances / neighborhoods | UTM 46N, SciPy `cKDTree` | Metric distances and past-event buffers/counts |
| Models | LightGBM, scikit-learn | Three classifiers and baseline metrics |
| Interpretability | SHAP; model-specific feature summaries | LightGBM and Logistic Regression cell contributions; global model summaries |
| Experiment records | MLflow, JSON, joblib | LightGBM run tracking, model artifacts, benchmark outputs |
| Backend / storage | FastAPI, SQLAlchemy, SQLite | API and stored cell-year results |
| Dashboard | Next.js, TypeScript, Tailwind, MapLibre, Recharts | Interactive map, cards, priority table, model insights |

---

## 6. What is a cell-year? How are training labels made?

A **cell-year** is one hexagon paired with one observed year. For example, cell `883c526db7fffff` in 2023 is one cell-year. Features are calculated for each such pair.

### Positive presence label

`label = 1` means one or more cleaned conflict records map to that cell in that year. It means **a report was present**, not that every possible conflict in that cell was captured.

### Sampled background label

`label = 0` means the pipeline selected that cell-year as a background or pseudo-absence example. It was not selected because a survey verified it had no conflict. For target year `Y`, a background candidate must have no presence in `Y` and be more than 5 km from every event with year `< Y`. The sample size matches the number of positive cells for that year, sampled without replacement using seed 42.

This gives a **1:1 presence/background evaluation sample**. It makes training and ranking comparisons manageable, but it does not reproduce the true landscape prevalence of conflict. This is one reason model outputs cannot be interpreted as real-world probabilities.

All other cell-years have a missing label and are ignored during fitting and benchmark scoring. They are not silently treated as negative examples.

### Leakage prevention

The `past_conflict_density` feature for target year `Y` counts only events with `event_year < Y`, within 10 km of a cell centroid. It never includes events from `Y` or later. The background buffer follows the same strict-before-year principle. The 2022 validation and 2023 test labels are not used to fit the classifiers; 2023 is read for evaluation after model decisions are frozen.

The split is temporal, not a random shuffle:

- **Training:** 2004–2010 and 2019–2021 (2,574 labeled rows: 1,287 presences and 1,287 backgrounds).
- **Validation:** 2022 (236 labeled rows: 118 and 118).
- **Test:** 2023 (134 labeled rows: 67 and 67).

The second period is a different source cohort, and the first period has no held-out years because of the 2011–2018 export gap. Thus the 2023 comparison is useful but small and potentially affected by source/reporting shift.

---

## 7. What data is fed into each model?

All three trained models receive the same feature vector, in the order below. Coordinates and H3 IDs are used to build/join the rows but are **not** model predictors.

| Feature | Meaning | Unit / interpretation |
|---|---|---|
| `dist_forest_km` | Distance from the cell centroid to nearest mapped forest geometry | km |
| `dist_road_km` | Distance from centroid to nearest mapped road | km |
| `dist_rail_km` | Distance from centroid to nearest mapped railway | km |
| `dist_water_km` | Distance from centroid to nearest mapped water feature | km |
| `dist_settlement_km` | Distance from centroid to nearest mapped settlement | km |
| `elev_m` | Mean elevation within the hexagon from the DEM | metres |
| `slope_deg` | Mean slope within the hexagon from the DEM | degrees |
| `forest_frac` | Share of the hexagon classified as tree cover in WorldCover | 0–1 fraction |
| `past_conflict_density` | Deduplicated reported events within 10 km with year earlier than target year | count |

The distance calculation uses projected UTM coordinates, not degree differences, so the distance columns are measured in kilometres. `forest_frac = 0.25` means roughly one quarter of the cell’s raster area was marked as tree cover by the chosen land-cover mask; it does not mean forest quality or elephant habitat suitability.

### What do the numbers beside road, rail, water, elevation, etc. mean when clicking a cell?

In the current map detail panel, the displayed signed numbers are **feature contributions**, not the raw feature measurements. For LightGBM, they are SHAP contributions on the model’s log-odds margin. For Logistic Regression, they are standardized-feature contributions to the linear log-odds margin. A positive contribution pushes the model’s positive-class score upward relative to its baseline margin; a negative contribution pushes it downward. The panel sorts by absolute contribution and shows the largest few.

For example, a displayed `dist_road_km` contribution of `+0.20` is **not** “0.20 km from a road.” It means that the model’s road-distance term contributed approximately +0.20 log-odds units for that row (the exact interpretation depends on the model’s parameterization). The raw road distance is a separate value measured in kilometres. The API stores a `value` field for supported per-cell explanations, but the current panel displays the contribution and feature name, not the raw measurement.

Random Forest currently has a global feature-importance summary, not a per-cell contribution calculation. Its clicked-cell panel therefore shows the selected cell’s score and explains that the model has no per-cell contribution display. Do not interpret the global road/rail/water importance list as the reason for one particular Random Forest cell’s score.

---

## 8. The three models and the baseline

### 8.1 LightGBM

LightGBM is a gradient-boosted decision-tree model. It builds trees in sequence; later trees try to correct errors made by the earlier ensemble. It can learn non-linear patterns and interactions, such as a distance having a different association at different elevations or past-density levels.

The project fixed its settings before evaluation: binary objective, AUC early-stopping metric, learning rate 0.05, 31 leaves, minimum 20 child samples, 0.9 row/feature sampling settings, L2 regularization 1.0, seed 42, deterministic mode, and one thread. It allowed up to 5,000 boosting rounds with patience 50 on 2022. Early stopping selected **30 iterations**. The untouched 2023 test data did not choose the iteration.

### 8.2 Logistic Regression

Logistic Regression calculates a weighted sum of the inputs and passes it through a sigmoid function. In simplified form:

```text
z = intercept + sum(coefficient[j] * standardized_feature[j])
score = 1 / (1 + exp(-z))
```

The nine features are standardized first because their units differ (kilometres, metres, degrees, fractions, and counts). Standardization means subtracting the training mean and dividing by the training standard deviation. Logistic Regression is comparatively simple and provides a useful linear reference. The model used regularization strength equivalent to `C = 1`, up to 2,000 iterations, and seed 42.

For a cell, its linear term can be decomposed into standardized feature contributions: `standardized_feature × coefficient`. That is why the dashboard can show local Logistic Regression log-odds contributions. It is not a SHAP decomposition, though its signed additive terms sum to the model’s linear margin before the sigmoid.

### 8.3 Random Forest

Random Forest fits many decision trees on bootstrapped training samples, with random feature subsets considered at splits, then averages their outputs. This reduces dependence on one tree and can model non-linear relationships without requiring feature standardization.

This project used 500 trees, `max_features = sqrt`, minimum leaf size 2, balanced class weights, seed 42, and one worker. It supplies a probability-like class score from the ensemble’s predicted class proportions. Its global `feature_importances_` values are impurity-based: they summarize how much a feature helped split nodes across the forest. They do not say whether a feature increases or decreases a particular cell’s score and are not per-cell explanations.

### 8.4 Past-conflict baseline

The baseline is **not a trained model**. It ranks a cell by `past_conflict_density`: the deduplicated count of earlier reported events within 10 km of the cell centroid. It represents the straightforward idea that places with more historical reports may remain higher-priority locations.

It is an important comparator: a complex ML model should be compared against this simple historical hotspot rule. In the dashboard benchmark it is a row in the comparison, not one of the three selectable trained-model maps.

### 8.5 How the models differ

| Method | Learns from labeled examples? | Main pattern it can represent | Feature standardization? | Local explanation in current dashboard? |
|---|---:|---|---:|---|
| LightGBM | Yes | Sequential boosted-tree interactions and non-linear splits | No | Yes: SHAP contributions |
| Logistic Regression | Yes | Weighted, approximately linear effects in standardized feature space | Yes | Yes: additive standardized log-odds contributions |
| Random Forest | Yes | Averages many non-linear, feature-randomized trees | No | No per-cell contributions currently; global impurity importance only |
| Past-conflict baseline | No | Earlier event count within 10 km | No | The score is the count itself; no fitted feature attribution |

The models all see the same nine input columns and time split, but they learn different mathematical relationships. A fair benchmark compares their outputs on identical held-out rows. It does not make their internal explanations or score scales interchangeable.

---

## 9. What is the score? What does a colored cell mean?

For each trained classifier, the score is the model’s positive-class output for the cell-year: the model estimates how compatible that feature vector is with the **sampled presence class** rather than the sampled background class. LightGBM and Logistic Regression apply a sigmoid to a margin; Random Forest averages tree class outputs.

For the baseline, the score is a past-event count, not a classifier probability. The baseline is evaluated as a ranking and is not included in the model selector’s maps.

The stored map score is mapped to a display band using shared thresholds:

| Score | Dashboard band |
|---:|---|
| `< 0.25` | Low |
| `0.25` to `< 0.50` | Moderate |
| `0.50` to `< 0.75` | High |
| `>= 0.75` | Critical |

These bands are a **visual ranking convention** in this prototype. The model outputs have not been calibrated against true incident probabilities, and the models may have different score distributions. In particular, Logistic Regression can output values that round to `1.000`; this does not mean a real incident is certain. Nor should identical colors across model choices be treated as equal real-world risk. Compare cells within a selected model and use the held-out benchmark to discuss performance.

### What is the significance of the score?

It is useful for sorting cells within a selected map and deciding which areas merit attention first. It is not a forecast certainty, a number of expected attacks, an elephant’s location, or a probability that can be communicated as “80% chance of conflict.” The training sample is balanced by design, uses background points rather than surveyed safe cells, and therefore does not reflect real landscape prevalence.

---

## 10. How to read the dashboard

### Model selector and year selector

The model selector is shared across the map, overview, priority table, and feature-influence sections. The year selector in the map controls its displayed cell-year layer. The priority table has its own year selector. Only the 12 observed years are offered. The benchmark remains a fixed comparison of all models on 2022 and 2023; changing the map model does not change benchmark metrics.

### Overview cards

- **Cells assessed:** number of scored map cells for the selected model and map layer (12,115 for this grid/year).
- **Higher priority:** number and share of those cells assigned High or Critical by the common thresholds. This is a count of display bands, not a count of predicted incidents.
- **Top contributing factors / global features:** selected model’s feature summary. The method changes by model: mean absolute SHAP for LightGBM, mean absolute standardized Logistic Regression contribution for Logistic Regression, and impurity-based global importance for Random Forest. The scales differ and should not be compared numerically across these methods.

### Risk map and clicked cell

Each colored polygon is a model-scored H3 cell. Click it to see its ID, selected model score, and risk band. LightGBM displays SHAP contributions; Logistic Regression displays the largest local log-odds contributions; Random Forest currently has no per-cell explanation in this dashboard.

The polygon is a model output over an area. It is not a point location or a claim that every part of the polygon has identical conditions. Each input is summarized at cell scale (centroid distance or zonal mean) and can hide within-cell variation.

### Historical conflict toggle: dots versus hexagons

- **Colored hexagons** are generated by the selected model for each cell and year.
- **Dots** are cleaned historical report coordinates from the event data, filtered up to the selected map year. They are not model predictions, GPS tracks, elephant sightings, or live locations.

Several reports can overlap at one location. The cleaned event table retains duplicate record rows for auditability, so coincident records may visually overlap as one dot. Turning on the toggle provides geographic context for reported points; it does not validate the absence of conflict elsewhere.

### Priority table

The table ranks up to 100 cells for its selected year by the currently selected model’s score. It reports H3 ID, relative score, risk band, and factors. For LightGBM and Logistic Regression, the listed factors are cell-specific contributions. For Random Forest, the header says **Global Model Features** because the same overall feature importance ranking is shown; those features are not cell-specific explanations.

The ranking is a shortlist for human review, not an automated patrol order. If the model’s probability outputs have many ties, ranks within a tie may depend on cell ID ordering and should not be presented as meaningful fine-grained differences.

### Feature influence and benchmark section

The feature chart/card describes the selected model using that model’s own method. It is useful for understanding what inputs the model relies on generally. It is not causal evidence that changing a road, railway, waterway, forest, or settlement would cause a particular change in conflict.

The benchmark section deliberately stays fixed and displays each model plus the past-conflict baseline for 2022 validation and 2023 test. This lets the audience compare models without changing the evaluation set when they explore map layers.

---

## 11. Benchmark: terms and exact results

The benchmark evaluates **ranking quality** on labeled presence/background cell-years. It is not a conventional accuracy score against verified positive and verified negative observations.

### Metrics

- **PR-AUC / average precision:** summarizes precision–recall performance across score thresholds, emphasizing retrieval of the positive class. Because this dataset deliberately has a 50% positive sample rate, its PR-AUC values are conditional on the sampling design.
- **ROC-AUC:** probability that a randomly chosen positive example receives a higher score than a randomly chosen background example (with the usual treatment of ties). It measures ranking, not probability calibration.
- **Recall at nominal top 10%:** the code takes the 90th-percentile score as a cutoff and calculates the share of positives at or above it. If many scores tie at the cutoff, all tied cells are selected, so the actual selected share can exceed 10%. The project records `top10_effective_share` for this reason.
- **Paired bootstrap 95% interval:** 1,000 resamples, seed 42. The same sampled rows are used to calculate each model and baseline metric in each resample. For differences, the interval is for `model metric − baseline metric`. If that interval includes zero, this sample does not establish a clear difference for that metric.

### Held-out results

| Year / role | Method | n positive + background | PR-AUC | ROC-AUC | Recall at nominal top 10% | Actual share selected at cutoff |
|---|---|---:|---:|---:|---:|---:|
| 2022 validation | LightGBM | 118 + 118 | 0.9993 | 0.9992 | 32.2% | 16.1% |
|  | Logistic Regression | 118 + 118 | 0.9977 | 0.9968 | 43.2% | 21.6% |
|  | Random Forest | 118 + 118 | 0.9992 | 0.9991 | 55.9% | 28.0% |
|  | Past-conflict baseline | 118 + 118 | 0.9988 | 0.9987 | 20.3% | 10.2% |
| 2023 untouched test | LightGBM | 67 + 67 | 0.9950 | 0.9947 | 28.4% | 14.2% |
|  | Logistic Regression | 67 + 67 | 0.9958 | 0.9951 | **59.7%** | **29.9%** |
|  | Random Forest | 67 + 67 | 0.9955 | 0.9951 | 49.3% | 24.6% |
|  | Past-conflict baseline | 67 + 67 | 0.9917 | 0.9899 | 20.9% | 10.4% |

### What can we conclude?

On the 2023 sample, Logistic Regression had the highest reported recall at the 90th-percentile cutoff, followed by Random Forest, LightGBM, and the baseline. But ties mean those selected sets were approximately 29.9%, 24.6%, 14.2%, and 10.4% of rows respectively—not a common strict 10% field budget. Therefore, state this result as “higher recall at the implemented score cutoff,” not “found more conflicts using exactly 10% of the cells.” A strict fixed-budget top-k evaluation with a disclosed tie rule would be a useful next benchmark.

The PR-AUC difference confidence intervals against baseline for 2023 are:

| Model minus baseline | Paired 95% CI for PR-AUC difference | Interpretation |
|---|---:|---|
| LightGBM | [-0.0059, 0.0193] | Includes zero |
| Logistic Regression | [-0.0059, 0.0209] | Includes zero |
| Random Forest | [-0.0044, 0.0182] | Includes zero |

All three intervals include zero. Thus, the benchmark does **not** establish that any trained model improves overall PR-AUC ranking over the past-conflict baseline on this test sample. The same is true for their 2023 ROC-AUC difference intervals. Logistic Regression and Random Forest have higher recall at the implemented cutoff, with paired recall-difference intervals above zero, but the selected-cell shares differ because of ties.

The near-1.0 PR-AUC/ROC-AUC scores should not be treated as evidence of near-perfect real-world prediction. Background candidates were selected outside 5 km buffers of past events, making them easier to distinguish from event presences. The evaluation has no verified true negatives and uses only 67 positive test cell-years. These metrics describe discrimination within this sampling design.

### Which model performed best?

There is no single answer independent of the task:

- For **highest recall at the implemented top-score cutoff on 2023**, Logistic Regression was highest (59.7%), but it selected 29.9% of the labeled test rows because of tied scores.
- For **overall PR-AUC/ROC-AUC**, the three trained models were very close; the confidence intervals do not establish a clear winner over the baseline.
- For a **strictly limited field budget**, the present recall calculation is not an exact fixed-10%-of-cells test. Use a strict top-k metric with a predetermined tie rule before claiming which model is best under that constraint.

### Spatial-block cross-validation

The LightGBM training summary also records a spatial-block diagnostic using H3 resolution-4 parents. Six of nine spatial blocks had usable two-class folds; three were skipped because a fold lacked positives. The six-fold diagnostic PR-AUC was 0.510 ± 0.477 and ROC-AUC 0.825 ± 0.165. Results are highly variable because blocks are sparse and the sample is small. This is a robustness diagnostic, not the headline held-out-year benchmark.

---

## 12. How to use the project responsibly

A forest or wildlife department could use the system to:

1. Open a year and model, and identify cells with higher relative scores.
2. Review the top-ranked cells together with historical report dots and local knowledge.
3. Prioritize field verification, community discussions, or review of mitigation coverage.
4. Record field findings and later compare them with the model’s ranking.
5. Reassess the approach after collecting more complete and consistently geocoded data.

The score should be one input to planning, alongside local knowledge, access, current reports, season and operational constraints. The current dataset has year but no month, date, time, or elephant tracking information. It cannot support real-time dispatch or seasonal predictions.

Before operational use, a department should validate the model prospectively with new field data, improve coverage of non-conflict observations, check reporting bias, test spatial and temporal stability, choose an operational cell budget, calibrate if probabilities are required, and agree on who reviews model outputs. A high score should prompt review—not an automatic intervention.

---

## 13. Likely viva questions and concise answers

### “Why use ML? Why not show a simple heatmap?”

A heatmap shows where past reports were concentrated. This project also uses cell-level environmental and infrastructure features plus a time-safe past-conflict feature to produce a ranked score, then evaluates whether the ranking places later reported-presence cells above sampled background cells. The past-conflict baseline is included precisely to check whether the ML models add value beyond historical concentration. In this evaluation the models have not proven a significant PR-AUC improvement over that baseline.

### “What is the model’s accuracy?”

We do not report ordinary accuracy as proof of real-world accuracy because background cells are not verified negatives. We report PR-AUC, ROC-AUC, and recall at a score cutoff on sampled presence/background data. For 2023, Logistic Regression had PR-AUC 0.9958, ROC-AUC 0.9951, and 59.7% recall at the implemented cutoff; its actual selected share was 29.9% because of ties. These values are sampling-dependent ranking metrics, not calibrated probability accuracy.

### “What was the baseline and who calculated it?”

The baseline is the project pipeline’s deterministic `past_conflict_density`: count deduplicated reports within 10 km of a cell centroid, using only events before the target year. The evaluation script calculates its PR-AUC, ROC-AUC, recall, and paired confidence intervals on the same held-out examples as the models. It does not require model fitting.

### “Did the models see 2023 during training?”

No. All three models were fit on 2004–2010 and 2019–2021. LightGBM used 2022 for early stopping; 2023 was held out for final evaluation. The comparators used the same training rows and fixed settings. The full-grid map scoring later applies the fitted models to all available cell-years for visualization; that scoring does not refit the models.

### “Why is the validation/test set only 236/134 rows?”

Those counts are labeled cell-years: 118 positive and 118 sampled background for 2022, and 67 positive and 67 background for 2023. They are not all grid cells. The full map has 12,115 scored cells per year; only the labeled subset is eligible for this presence/background evaluation.

### “What does 0.8 mean on the map?”

It is the selected classifier’s score for that feature vector, transformed by the model’s probability output. It is not an 80% real-world incident probability. The training data is balanced presence/background sampling and there are no verified negative cells or calibration study.

### “Why does Logistic Regression show 1.000?”

The score is rounded to three decimals in the panel. The classifier’s sigmoid output can be extremely close to 1 for a sample that strongly resembles the positive class in this balanced training design. That is not certainty of a future incident. The score’s calibration and the sampling design must be considered.

### “What do road/rail/water values mean?”

The input columns are distances from the cell centroid to the nearest mapped feature, measured in kilometres. But the signed numbers shown in the clicked-cell contribution panel are contributions to the model margin, not those distances themselves. The contribution sign shows whether that term pushes the model score up or down; magnitude is on a model-specific scale.

### “Why are the Random Forest factors the same for cells?”

The current Random Forest interface displays global impurity-based feature importance. It explains which variables the forest used across its trees, not why one individual cell received its score. A per-cell Random Forest explanation would require adding and validating a local attribution method.

### “What are the dots and hexagons?”

Dots are historical cleaned conflict-record coordinates up to the selected year. Hexagons are cells scored by the selected model. Dots are observed reports; hexagons are model outputs. Neither layer is a live elephant location.

### “Why is the baseline not in the map selector?”

The current map selector is for the three fitted classifiers. The baseline is included in the benchmark as a simple reference ranking but has not been added as a selectable full-grid map layer.

### “Can it predict 2014 or 2025?”

The year selector shows the 12 observed years only. There are no conflict records for 2011–2018 or 2024, and the project does not validate maps for those missing years or future years. Although a single-cell scoring fallback can construct features for a requested year, that is not evidence of a validated gap-year or future forecast.

### “Why did we use 5 km for background sampling and 10 km for past density?”

They serve different purposes. The **5 km** buffer excludes background candidates near past report locations to reduce labeling a nearby potentially affected area as background. The **10 km** radius defines the past-conflict-density predictor and baseline. Both distances are implemented in UTM metres; they are design parameters, not universal ecological laws.

### “Are feature importance scores causal?”

No. The models learn associations in the available data. Correlated or biased reporting, omitted variables, and the contemporary covariate snapshot limit causal interpretation. Feature influence tells us what the model relied on, not what intervention will reduce conflict.

---

## 14. Limitations and next research steps

1. **Presence-only reports:** no surveyed, verified conflict-free cells; background is pseudo-absence sampling.
2. **Sampling-induced separation:** backgrounds are outside past-event buffers, which can inflate absolute ranking metrics.
3. **Small test sample:** 67 positive and 67 background cell-years in 2023; confidence intervals are broad.
4. **Tied scores:** nominal top-10% recall selects more than 10% of rows for several models; add a strict top-k metric with a fixed tie-break rule.
5. **Source shift:** the early and recent cohorts cover different periods and may use different reporting processes.
6. **Missing years:** no data from 2011–2018 or 2024; do not interpolate or call these zero-conflict years.
7. **Static covariates:** current road, forest, terrain, and land-cover layers are used for historical maps.
8. **Grid boundary:** the current grid is generated from a bounding box and is not clipped to the acquired admin boundary polygon.
9. **Uncalibrated scores:** shared 0.25/0.50/0.75 bands are display categories, not validated probability thresholds; score distributions differ among models.
10. **Resolution sensitivity:** H3 resolution 8 was chosen near the 1 km² target, but alternative cell sizes were not formally benchmarked.
11. **Random Forest local explanation:** global feature importances are available, but local cell-level attribution is not currently shown.
12. **Model selection uncertainty:** the best recall model depends on the metric and operational budget; current evidence does not identify a universal winner.

Useful next steps are to obtain more complete conflict and non-conflict field observations; establish consistent geocoding/reporting; validate on additional untouched years and spatial areas; run a cell-resolution sensitivity study; evaluate strict top-k recall at a real operational budget; review score calibration; and add Random Forest local explanations only if they can be validated and presented accurately.

---

## 15. Reproducibility and project artifacts

Important files:

- `AUDIT_REPORT.md` — data quality and audit results.
- `Elephant Human Conflict EDA/EDA.py` and `hec_eda_results/` — descriptive EDA pipeline and exported summaries.
- `ml/src/ingest.py`, `grid.py`, `features.py`, `labels.py`, `split.py` — data-to-feature pipeline.
- `ml/src/train_lgbm.py` — LightGBM training and validation-based early stopping.
- `ml/src/train_benchmarks.py` — Logistic Regression and Random Forest fitting.
- `ml/src/evaluate.py` — metrics, paired bootstrap intervals, and benchmark JSON.
- `ml/src/predict.py` — LightGBM full-grid scoring and SHAP generation.
- `ml/src/score_benchmark_maps.py` — full-grid comparator scores and GeoJSON exports.
- `ml/models/metrics_latest.json` — recorded split metrics and confidence intervals.
- `ml/models/benchmark_models.joblib` — fitted Logistic Regression and Random Forest estimators.
- `ml/models/model_feature_summary.json` — comparator feature-influence summaries.
- `data/predictions/` — year-specific GeoJSON map outputs (local generated data).
- `data/elephant.db` — SQLite store for events, model versions, and per-cell/year scores.
- `backend/` — FastAPI endpoints for map, hotspots, explanations, and insights.
- `frontend_hec/` — interactive Next.js dashboard.

To recreate the current ML products from already prepared data, use the documented commands in `README.md`: train LightGBM, train the two comparators, evaluate, and run `score_benchmark_maps.py`. The raw/external/processed datasets, database, and per-year generated maps are local project data and may not be included in a source-only copy of the repository.

---

## 16. Final defense statement

> This project is an explainable spatial prioritization prototype. It converts reported conflict points into H3 cell-year samples, joins them with nine landscape and history features, trains three classifiers using a time-based split, and compares their rankings with a past-conflict baseline. On the 2023 sampled test set, Logistic Regression had the highest recall at the implemented score cutoff, but tied scores caused it to select about 30% of rows rather than a strict 10%, and all models’ PR-AUC difference intervals versus baseline include zero. Because background cells are not verified negatives, the scores are not calibrated probabilities. The system can help guide field verification, but it needs prospective validation and better observation data before operational claims.
