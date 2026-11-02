# Monoclonal Antibody Production Optimization

This project develops a data-driven workflow to optimize monoclonal antibody (mAb) production in a 1 L batch bioreactor. Using 30 selected simulated batch runs, it compares regression models, predicts antibody concentration from initial culture conditions and harvest time, and identifies operating conditions that maximize space-time profit. Economic calculations incorporate media and inoculum costs, antibody value, and one day of downtime between batches. The project also quantifies predictive uncertainty and exports reproducible figures and tables.

## Highlights

- **Analyzed** 30 simulated batch runs containing 2,550 time-series measurements and four predictive inputs.
- **Developed** a batch-aware validation workflow to assess generalization to previously unseen production runs.
- **Compared** regularized linear regression with a nonlinear Random Forest model using MAE, RMSE, and R².
- **Optimized** glucose, glutamine, inoculum density, and harvest time for predicted space-time profit.
- **Quantified** uncertainty using batch bootstrap resampling and held-out residuals, and exported publication-ready figures and CSV summaries.

## Environment

- Python 3.13
- Matplotlib 3.11.2
- NumPy 2.5.4
- Pandas 3.0.6
- scikit-learn 1.9.1

The Python standard-library modules `pathlib` and `itertools` are also used; their versions are included with Python. Run `python main.py` from the repository root after installing the listed dependencies and placing `initial_conditions.csv` and the 30 selected `batch_####.csv` files in `datasets/`. The script writes results to `tables/` and `figures/`.

## Code Design

### 1. File discovery and data loading

Execution begins in `main.py`, which locates the repository directory using the resolved path of the running script. This avoids depending on the terminal's current working directory. It then discovers the selected batch files with the `batch_*.csv` filename pattern and loads `datasets/initial_conditions.csv`. Each batch file is read into a Pandas DataFrame, assigned a numeric Batch ID parsed from its filename, and appended to a list. Concatenating the list produces one long-format dataset of time-resolved measurements. The script prints file counts, column names, and example rows to make missing or incorrectly formatted inputs easier to detect. The combined dataset contains 2,550 measurements across the 30 selected batches.

### 2. Linking measurements to experimental conditions

The measured time series do not independently provide all the initial culture settings needed to evaluate an operating strategy. Therefore, the combined measurement table is merged with the initial-conditions table using Batch ID. The merge uses suffixes to distinguish initial glucose, glutamine, and viable cell density (VCD) from their time-varying measurements. The optimization features are the three *initial* settings plus harvest time, rather than the observed nutrient concentrations or cell density at harvest. This distinction matters because an operator can choose starting conditions and a stopping time before production, while the later measurements would not be known in advance. The resulting dataset preserves the link between every observation and its batch of origin.

### 3. Engineering and economic calculations

Measurement times are converted from hours to days to match the scheduling and economic model. The initial cell culture cost is computed as `10 × glucose + 20 × glutamine + 0.0005 × initial VCD`, in dollars per liter, using the specified units. The antibody concentration is converted into a culture value by multiplying mAb concentration in mg/L by 1,000. Subtracting cost from value gives profit per liter. To account for reactor utilization, space-time profit divides this profit by harvest time plus one day of downtime. Space-time yield similarly divides antibody concentration by harvest time plus one day. These calculations are performed for each observed time point, allowing the workflow to compare harvest strategies rather than only final batch titers. The best observed measurement is reported as a descriptive benchmark, not automatically treated as the globally optimal strategy.

### 4. Batch-aware training and evaluation

The predictive target is mAb concentration in mg/L. Four inputs are supplied to the models: initial glucose, initial glutamine, initial VCD, and harvest time. `GroupShuffleSplit` reserves 20% of batches for testing, using Batch ID as the grouping variable and random seed 42. This produces 24 training batches (2,040 measurements) and six test batches (510 measurements). Grouping is essential because adjacent measurements from the same run share operating conditions and correlated process behavior. Splitting individual rows at random could allow a model to see portions of a test batch during training and exaggerate its performance. The group-based split provides a more meaningful evaluation on held-out runs, although a single split still leaves sampling uncertainty.

### 5. Model selection and comparison

Two regression approaches are trained on the same split. Ridge Regression is implemented in a pipeline with `StandardScaler` and `Ridge(alpha=1.0)`, ensuring features with different physical units are standardized before regularized linear fitting. The Random Forest uses 200 trees, maximum depth 12, minimum two samples per leaf, seed 42, and parallel computation. The models are compared using mean absolute error (MAE), root mean squared error (RMSE), and the coefficient of determination (R²). MAE gives an interpretable average absolute deviation; RMSE emphasizes larger errors; and R² summarizes explained variation relative to a constant baseline. The results are saved as `tables/model_comparison.csv`, making the comparison accessible independently of terminal output.

### 6. Final model and candidate optimization

After comparing models, the script fits a new Random Forest with the same main hyperparameters on all 2,550 measurements. This makes the selected data available for the final prediction task. Candidate operating strategies are generated from the Cartesian product of glucose, glutamine, and VCD levels in the provided initial-conditions table and positive harvest times represented in the observed data. The model predicts mAb concentration for each candidate; the economic formulas then calculate its cost, value, space-time profit, and space-time yield. The candidate with the largest predicted space-time profit is selected. This is a grid-based search over the defined candidates, not continuous optimization or experimental confirmation. Some candidate combinations may be absent from the 30 selected runs, making the prediction model's generalization important.

### 7. Uncertainty, diagnostics, and outputs

To characterize model-fitting uncertainty at the selected operating point, the script resamples entire batches with replacement 100 times and fits a smaller Random Forest to each resample. Percentiles of these predictions provide bootstrap uncertainty ranges. Separately, the trained test-set Random Forest generates residuals on the six held-out batches. Ten thousand simulations combine resampled bootstrap predictions with resampled test residuals, producing approximate predictive intervals that include a component of observation-level error. These intervals are heuristic, not guaranteed calibrated coverage. The script also reports residual mean, standard deviation, and the 95th percentile of absolute error. Finally, it saves actual-versus-predicted and profit-versus-harvest-time figures, along with model comparison, optimal conditions, and prediction-interval tables. These artifacts support inspection, communication, and reproducibility of the workflow.

## Analysis

### Experimental design and coverage

The available simulated process provides 1,029 potential batch runs, but the working budget is limited to 30. The selected 30 files span four initial glucose levels (5, 20, 25, and 35 mM), four initial glutamine levels (1, 4, 5, and 7 mM), and four initial VCD levels (200,000; 800,000; 1,000,000; and 1,400,000 cells/mL). They represent 28 distinct combinations of these three initial conditions, so two runs share settings with other selected runs. The selected conditions therefore provide broad coverage of low and high nutrient and inoculum settings while retaining limited replication. This is useful for learning how responses vary over a wide experimental region rather than concentrating all runs around a single assumed optimum.

The choice has limitations. Thirty batches cannot densely cover a three-dimensional design space, and only two extra runs beyond the 28 unique combinations are available to examine repeatability. The sampled conditions are not a full factorial design: four values for each of three factors would yield 64 unique combinations. Because the dataset is sparse, the final model must predict outcomes at combinations that may not have been directly observed among the selected runs. Moreover, the selected glucose, glutamine, and VCD levels alone do not demonstrate that the design was statistically optimal, randomized, or balanced. The evidence supports describing the selection as a broad-coverage design, not as a formally optimized design of experiments. The exported data and printed coverage summary make these choices auditable.

Each batch provides multiple measurements over time, giving 2,550 rows overall. Those observations are useful for learning time-dependent antibody accumulation, but they do not amount to 2,550 independent experimental runs. Measurements within a batch share the same starting conditions and underlying simulated trajectory. The use of a batch-aware train/test split respects that distinction. A stronger future design would reserve additional independent batches at the predicted optimum, include more replicates, and allocate some runs to underrepresented regions or regions where the model is uncertain.

### Model architecture and validation

A predictive model is needed because the objective depends on mAb concentration at a chosen harvest time, and concentration may respond nonlinearly to nutrients, inoculum size, and cultivation duration. Ridge Regression provides a transparent baseline. Its standardized inputs prevent the numerical magnitude of VCD from dominating the regularization merely because its units are much larger than those of the nutrient concentrations. An alpha of 1.0 applies moderate L2 regularization, which can stabilize coefficient estimates. However, without manually engineered nonlinear terms or interactions, Ridge primarily represents additive linear relationships. Such a model may miss threshold effects, diminishing returns, and interactions between nutrient availability and cell density.

Random Forest Regression was chosen as the final predictive architecture because its ensemble of decision trees can represent nonlinear relationships and interactions without assuming a specific kinetic equation. The 200-tree ensemble reduces sensitivity to individual tree partitions; a maximum depth of 12 limits tree complexity; and a minimum leaf size of two discourages fitting isolated observations. A fixed random seed improves reproducibility, while parallel execution reduces runtime. These are reasonable starting hyperparameters, but they were not established by a documented grid search or cross-validation optimization. Consequently, their suitability is supported by the held-out results rather than proof that they are globally best.

Both models were evaluated on the same six unseen batches. Ridge achieved MAE = 0.1797 mg/L, RMSE = 0.2348 mg/L, and R² = 0.5709. Random Forest achieved MAE = 0.0684 mg/L, RMSE = 0.0829 mg/L, and R² = 0.9465. Random Forest lowered MAE by approximately 62% and RMSE by approximately 65% relative to Ridge, while explaining substantially more test-set variation. This provides a clear empirical reason to select the nonlinear model for subsequent optimization. The results can be checked in [`tables/model_comparison.csv`](tables/model_comparison.csv).

![Random Forest predictions versus held-out observations](figures/actual_vs_predicted.png)

The actual-versus-predicted plot shows predictions concentrated near the ideal one-to-one line, consistent with the high R². Nevertheless, errors remain, and strong test performance on one split does not guarantee accurate predictions at untested combinations. Random Forest predictions are also generally poor at extrapolating beyond the range of their training features. Although the candidate grid is restricted to levels represented in the overall provided initial-conditions table, some combinations may still be new to the 30-run training set. The model should therefore be used as a screening and decision-support tool, not as a substitute for confirmatory cultivation experiments.

### Economic objective and process tradeoffs

The optimization objective is space-time profit, not maximum final antibody concentration. The cost model assigns $10/L per mM of initial glucose, $20/L per mM of initial glutamine, and $0.0005/L per initial viable cell per mL. The value model assigns $1,000/L per mg/L of mAb. The resulting profit per liter is divided by harvest duration plus one day of reactor downtime. Thus, more nutrient or a larger inoculum can improve productivity only if the associated increase in antibody value justifies its extra starting cost. Similarly, allowing a culture to continue longer may increase titer while reducing profit per unit reactor time.

This tradeoff is central to interpreting the optimum. Glucose and glutamine provide resources for cellular growth and antibody production, but the model does not assume that more of either always improves profitability. VCD changes the initial population available for production while increasing inoculum-related cost. Harvest time determines both how much antibody has accumulated and how long the reactor remains occupied. Because the denominator includes the fixed one-day turnaround, extremely short runs can be penalized by downtime, while very long runs can suffer declining time-normalized returns. The model captures empirical associations in the selected simulated batches; it does not establish a mechanistic causal effect for each factor.

Space-time yield provides a complementary physical performance metric. It divides mAb concentration by total cycle duration without deducting production costs. Consequently, the conditions that maximize yield need not maximize profit. A nutrient-rich strategy could produce more antibody per reactor-day yet generate less economic value after input costs. The reported optimum is explicitly chosen by space-time profit; yield is presented to describe its productivity rather than as the selection criterion.

### Recommended operating conditions

The candidate search selected an initial glucose concentration of **15 mM**, an initial glutamine concentration of **3 mM**, an initial VCD of **600,000 cells/mL**, and a harvest time of **3.3333 days** (80 hours). These are *model-predicted* settings, not a newly validated batch result. The model estimates mAb concentration at harvest of **1.0051 mg/L**. Applying the specified economic formulas gives a culture cost of **$510.00/L** and an estimated culture value of **$1,005.14/L**. The resulting space-time profit is **$114.26/(L·day)**, with space-time yield of **0.2320 mg/(L·day)**. The calculations include the required one day of downtime, giving a total cycle length of about 4.3333 days.

| Quantity | Recommended prediction |
|---|---:|
| Initial glucose | 15 mM |
| Initial glutamine | 3 mM |
| Initial VCD | 600,000 cells/mL |
| Harvest time | 3.3333 days |
| Culture cost | $510.00/L |
| mAb concentration | 1.0051 mg/L |
| Culture value | $1,005.14/L |
| Space-time profit | $114.26/(L·day) |
| Space-time yield | 0.2320 mg/(L·day) |

The selected initial settings lie within the broader levels listed in `initial_conditions.csv`, but they are not among the four levels reported for each variable in the 30 selected batches. The optimum therefore relies on the model's ability to generalize to an incompletely sampled region. This is a significant qualification: the numerical maximum is the best *predicted candidate* under the chosen model, search grid, and economic assumptions. It should not be described as a proven global process optimum.

![Predicted space-time profit versus harvest time](figures/profit_vs_harvest_time.png)

The profit-versus-harvest-time plot fixes the three selected starting conditions and varies harvest time. It illustrates why stopping near 3.33 days is economically preferable to harvesting much earlier or later under the predicted response. Very early harvests have insufficient product value to cover costs, while the profit per reactor-day decreases after the predicted peak as the cycle grows longer. The peak is a useful operational recommendation, but its exact timing should be confirmed experimentally. Full-precision values are exported in [`tables/optimal_conditions.csv`](tables/optimal_conditions.csv).

### Predictive uncertainty and limitations

A point prediction alone could overstate the precision of the operating recommendation. The workflow therefore provides two related uncertainty summaries. First, 100 batch-level bootstrap resamples are used to retrain Random Forest models and assess variation in predictions at the selected optimum. These yield bootstrap ranges of **0.9306–1.0455 mg/L** for mAb, **$930.61–$1,045.54/L** for culture value, **$97.06–$123.59/(L·day)** for space-time profit, and **0.2148–0.2413 mg/(L·day)** for space-time yield. Because entire batches are resampled, this procedure better respects the clustered data structure than independently resampling individual measurements.

Second, the code estimates residual variation on the held-out test batches. The mean residual, defined as observed minus predicted mAb, is **−0.0405 mg/L**; its sample standard deviation is **0.0724 mg/L**; and the 95th percentile absolute error is **0.1505 mg/L**. The negative mean indicates that predictions are, on average, somewhat higher than observed measurements in this test set. This bias deserves attention when interpreting economic predictions because even modest mAb overprediction can affect the estimated profit.

To construct approximate predictive intervals, the script combines resampled bootstrap model predictions with resampled held-out residuals over 10,000 simulations. The resulting central 95% intervals are **0.8068–1.1006 mg/L** for mAb concentration, **$806.81–$1,100.65/L** for culture value, **$68.49–$136.30/(L·day)** for space-time profit, and **0.1862–0.2540 mg/(L·day)** for space-time yield. These intervals are wider than the bootstrap-only ranges because they also reflect observed test prediction errors.

| Metric | Approximate lower 2.5% | Approximate upper 97.5% |
|---|---:|---:|
| mAb concentration (mg/L) | 0.8068 | 1.1006 |
| Culture value ($/L) | 806.81 | 1,100.65 |
| Space-time profit ($/(L·day)) | 68.49 | 136.30 |
| Space-time yield (mg/(L·day)) | 0.1862 | 0.2540 |

These are **approximate model-based predictive intervals**, not formally calibrated 95% frequentist coverage guarantees. Residuals from the six test batches may not represent error at every candidate setting, and reusing the data to select an optimum can make post-selection uncertainty look too narrow. The bootstrap retrains at a fixed selected optimum rather than re-optimizing in each replicate, so it does not measure uncertainty in which operating point should be selected. Furthermore, a simulated dataset may omit operational disturbances, scale-up effects, product-quality constraints, and economic variability present in a physical manufacturing process. The intervals are therefore best interpreted as a transparent sensitivity estimate under the available model and data.

### Conclusions and next steps

Within the defined candidate search, Random Forest provides a substantially better predictive fit than Ridge Regression and recommends **15 mM glucose, 3 mM glutamine, 600,000 viable cells/mL, and an 80-hour harvest**. The corresponding predicted space-time profit is approximately **$114.26/(L·day)**, with a model-based approximate predictive interval of **$68.49–$136.30/(L·day)**. The recommendation balances antibody value against culture cost and reactor occupancy, rather than maximizing titer alone.

The strongest next step is to conduct replicate confirmation runs at the proposed optimum and nearby settings, including alternative harvest times. Additional batches should target underrepresented combinations and quantify biological variability. Repeated grouped cross-validation, systematic hyperparameter tuning, and a second predictive approach such as gradient boosting could test the stability of model selection. Re-optimizing inside bootstrap repetitions would help quantify uncertainty in the *location* of the optimum. Finally, the economic model could be extended to account for variable product pricing, labor, utilities, and quality constraints. Until those checks are performed, the selected conditions remain a promising model-supported operating recommendation rather than a verified industrial optimum.

