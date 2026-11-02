from pathlib import Path
import pandas as pd


def main():
    # Locate the datasets directory
    project_dir = Path(__file__).resolve().parent
    data_dir = project_dir / "datasets"

    # Check available batch datasets
    batch_files = sorted(data_dir.glob("batch_*.csv"))

    print("Number of batch files:", len(batch_files))
    print("First five batch files:")
    for file in batch_files[:5]:
        print(file.name)


    # Load initial conditions
    initial_conditions = pd.read_csv(
        data_dir / "initial_conditions.csv"
    )

    # Display dataset information
    print("Monoclonal Antibody Production Optimization")
    print("------------------------------------------")
    print("Number of initial conditions:",
          len(initial_conditions))
    print(initial_conditions.head())

    # Load all 30 batch datasets
    batch_data = []

    for file in batch_files:
        batch_id = int(file.stem.split("_")[1])

        df = pd.read_csv(file)
        df["Batch ID"] = batch_id

        batch_data.append(df)

    # Combine all batch datasets
    combined_data = pd.concat(
        batch_data, ignore_index=True
    )

    print("\nCombined dataset shape:")
    print(combined_data.shape)

    print("\nDataset columns:")
    print(combined_data.columns.tolist())

    print("\nFirst five measurements:")
    print(combined_data.head())

    # Add initial conditions to each batch measurement
    combined_data = combined_data.merge(
        initial_conditions,
        on="Batch ID",
        how="left",
        suffixes=("", "_initial")
    )

    # Calculate harvest time in days
    combined_data["Harvest time [d]"] = (
        combined_data["Time [h]"] / 24
    )

    # Calculate initial cell culture cost
    combined_data["Cost [$/L]"] = (
        10 * combined_data["Glucose [mM]_initial"]
        + 20 * combined_data["Glutamine [mM]_initial"]
        + 0.0005 * combined_data["VCD [cells/mL]_initial"]
    )

    # Calculate cell culture value
    combined_data["Value [$/L]"] = (
        1000 * combined_data["mAb [mg/L]"]
    )

    # Calculate space-time profit
    combined_data["Space-time profit"] = (
        (combined_data["Value [$/L]"]
         - combined_data["Cost [$/L]"])
        / (combined_data["Harvest time [d]"] + 1)
    )

    # Calculate space-time yield
    combined_data["Space-time yield"] = (
        combined_data["mAb [mg/L]"]
        / (combined_data["Harvest time [d]"] + 1)
    )

    print("\nEconomic calculations:")
    print(combined_data[
        ["Batch ID", "Harvest time [d]",
         "Cost [$/L]", "Value [$/L]",
         "Space-time profit", "Space-time yield"]
    ].head())

    # Find the best observed production condition
    best_index = combined_data["Space-time profit"].idxmax()
    best_batch = combined_data.loc[best_index]

    print("\nBEST OBSERVED PRODUCTION CONDITION")
    print("----------------------------------")

    print("Batch ID:", int(best_batch["Batch ID"]))

    print("Initial glucose [mM]:",
          best_batch["Glucose [mM]_initial"])

    print("Initial glutamine [mM]:",
          best_batch["Glutamine [mM]_initial"])

    print("Initial VCD [cells/mL]:",
          best_batch["VCD [cells/mL]_initial"])

    print("Harvest time [d]:",
          round(best_batch["Harvest time [d]"], 2))

    print("Cell culture cost [$/L]:",
          round(best_batch["Cost [$/L]"], 2))

    print("Cell culture value [$/L]:",
          round(best_batch["Value [$/L]"], 2))

    print("Space-time profit [$/L/day]:",
          round(best_batch["Space-time profit"], 2))

    print("Space-time yield [mg/L/day]:",
          round(best_batch["Space-time yield"], 4))

    from sklearn.model_selection import GroupShuffleSplit

    # Define input features and prediction target
    feature_columns = [
        "Glucose [mM]_initial",
        "Glutamine [mM]_initial",
        "VCD [cells/mL]_initial",
        "Harvest time [d]"
    ]

    X = combined_data[feature_columns]
    y = combined_data["mAb [mg/L]"]

    # Split by batch to avoid data leakage
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(
            X, y, groups=combined_data["Batch ID"]
        )
    )

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    print("\nMACHINE LEARNING DATA PREPARATION")
    print("---------------------------------")
    print("Training measurements:", len(X_train))
    print("Testing measurements:", len(X_test))
    print("Training batches:",
          combined_data.iloc[train_idx]["Batch ID"].nunique())
    print("Testing batches:",
          combined_data.iloc[test_idx]["Batch ID"].nunique())

    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import (
        mean_absolute_error,
        mean_squared_error,
        r2_score
    )
    import numpy as np

    # Define regression models
    models = {
        "Ridge Regression": make_pipeline(
            StandardScaler(),
            Ridge(alpha=1.0)
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
    }

    print("\nMODEL COMPARISON")
    print("----------------------------------------")

    for name, model in models.items():
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(
            mean_squared_error(y_test, predictions)
        )
        r2 = r2_score(y_test, predictions)

        print(f"\n{name}")
        print(f"MAE: {mae:.4f} mg/L")
        print(f"RMSE: {rmse:.4f} mg/L")
        print(f"R2: {r2:.4f}")

    # Export model comparison results
    comparison_results = []

    for name, model in models.items():
        predictions = model.predict(X_test)

        comparison_results.append({
            "Model": name,
            "MAE [mg/L]": mean_absolute_error(
                y_test, predictions
            ),
            "RMSE [mg/L]": np.sqrt(
                mean_squared_error(y_test, predictions)
            ),
            "R2": r2_score(y_test, predictions)
        })

    results_df = pd.DataFrame(comparison_results)

    tables_dir = project_dir / "tables"
    tables_dir.mkdir(exist_ok=True)

    results_df.to_csv(
        tables_dir / "model_comparison.csv",
        index=False
    )

    print("\nModel comparison exported successfully.")

    # Check the experimental design coverage
    selected_ids = [
        int(file.stem.split("_")[1])
        for file in batch_files
    ]

    selected_conditions = initial_conditions[
        initial_conditions["Batch ID"].isin(selected_ids)
    ]

    print("\nEXPERIMENTAL DESIGN COVERAGE")
    print("--------------------------------")

    for column in [
        "Glucose [mM]",
        "Glutamine [mM]",
        "VCD [cells/mL]"
    ]:
        print(f"\n{column}:")
        print(sorted(selected_conditions[column].unique()))

    print("\nUnique initial condition combinations:",
          selected_conditions[
              ["Glucose [mM]", "Glutamine [mM]",
               "VCD [cells/mL]"]
          ].drop_duplicates().shape[0])

    # Train final Random Forest model on all selected data
    final_model = RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    final_model.fit(X, y)

    print("\nFINAL MODEL TRAINING")
    print("--------------------------------")
    print("Algorithm: Random Forest Regression")
    print("Number of batch runs:",
          combined_data["Batch ID"].nunique())
    print("Number of measurements:", len(X))
    print("Model trained successfully.")

    # Generate candidate operating conditions
    from itertools import product

    glucose_values = sorted(
        initial_conditions["Glucose [mM]"].unique()
    )
    glutamine_values = sorted(
        initial_conditions["Glutamine [mM]"].unique()
    )
    vcd_values = sorted(
        initial_conditions["VCD [cells/mL]"].unique()
    )

    harvest_times = sorted(
        combined_data.loc[
            combined_data["Harvest time [d]"] > 0,
            "Harvest time [d]"
        ].unique()
    )

    candidates = pd.DataFrame(
        product(
            glucose_values,
            glutamine_values,
            vcd_values,
            harvest_times
        ),
        columns=feature_columns
    )

    # Predict antibody concentration
    candidates["Predicted mAb [mg/L]"] = (
        final_model.predict(candidates[feature_columns])
    )

    # Calculate predicted production economics
    candidates["Cost [$/L]"] = (
        10 * candidates["Glucose [mM]_initial"]
        + 20 * candidates["Glutamine [mM]_initial"]
        + 0.0005 * candidates["VCD [cells/mL]_initial"]
    )

    candidates["Predicted value [$/L]"] = (
        1000 * candidates["Predicted mAb [mg/L]"]
    )

    candidates["Predicted space-time profit"] = (
        (candidates["Predicted value [$/L]"]
         - candidates["Cost [$/L]"])
        / (candidates["Harvest time [d]"] + 1)
    )

    candidates["Predicted space-time yield"] = (
        candidates["Predicted mAb [mg/L]"]
        / (candidates["Harvest time [d]"] + 1)
    )

    # Identify the best predicted condition
    best_candidate = candidates.loc[
        candidates["Predicted space-time profit"].idxmax()
    ]

    print("\nOPTIMAL PREDICTED PRODUCTION CONDITIONS")
    print("----------------------------------------")
    print(best_candidate.to_string())

    # Bootstrap uncertainty estimation by batch
    bootstrap_predictions = []
    rng = np.random.default_rng(42)

    unique_batches = combined_data["Batch ID"].unique()

    best_features = pd.DataFrame(
        [best_candidate[feature_columns].to_dict()]
    )

    for i in range(100):
        sampled_batches = rng.choice(
            unique_batches,
            size=len(unique_batches),
            replace=True
        )

        sampled_indices = np.concatenate([
            np.flatnonzero(
                combined_data["Batch ID"].to_numpy() == batch_id
            )
            for batch_id in sampled_batches
        ])

        bootstrap_model = RandomForestRegressor(
            n_estimators=100,
            max_depth=12,
            min_samples_leaf=2,
            random_state=42 + i,
            n_jobs=-1
        )

        bootstrap_model.fit(
            X.iloc[sampled_indices],
            y.iloc[sampled_indices]
        )

        prediction = bootstrap_model.predict(
            best_features
        )[0]

        bootstrap_predictions.append(prediction)

    bootstrap_predictions = np.array(
        bootstrap_predictions
    )

    harvest_time = best_candidate["Harvest time [d]"]
    culture_cost = best_candidate["Cost [$/L]"]

    bootstrap_values = 1000 * bootstrap_predictions

    bootstrap_profits = (
        (bootstrap_values - culture_cost)
        / (harvest_time + 1)
    )

    bootstrap_yields = (
        bootstrap_predictions / (harvest_time + 1)
    )

    print("\nBOOTSTRAP UNCERTAINTY ESTIMATES")
    print("--------------------------------")

    for name, values in [
        ("mAb [mg/L]", bootstrap_predictions),
        ("Value [$/L]", bootstrap_values),
        ("Space-time profit [$/L/day]", bootstrap_profits),
        ("Space-time yield [mg/L/day]", bootstrap_yields)
    ]:
        lower, upper = np.percentile(values, [2.5, 97.5])
        print(f"{name}: [{lower:.4f}, {upper:.4f}]")

    # Evaluate prediction errors on held-out test batches
    rf_model = models["Random Forest"]

    test_predictions = rf_model.predict(X_test)

    test_residuals = np.asarray(y_test) - test_predictions

    print("\nTEST PREDICTION ERROR ANALYSIS")
    print("--------------------------------")
    print("Number of test measurements:", len(test_residuals))
    print("Mean residual [mg/L]:",
          round(np.mean(test_residuals), 4))
    print("Residual standard deviation [mg/L]:",
          round(np.std(test_residuals, ddof=1), 4))
    print("95th percentile absolute error [mg/L]:",
          round(np.percentile(np.abs(test_residuals), 95), 4))

    # Approximate predictive uncertainty
    rng_prediction = np.random.default_rng(123)

    n_simulations = 10000

    sampled_model_predictions = rng_prediction.choice(
        bootstrap_predictions,
        size=n_simulations,
        replace=True
    )

    sampled_residuals = rng_prediction.choice(
        test_residuals,
        size=n_simulations,
        replace=True
    )

    predictive_mab = (
        sampled_model_predictions + sampled_residuals
    )

    predictive_value = 1000 * predictive_mab

    predictive_profit = (
        (predictive_value - culture_cost)
        / (harvest_time + 1)
    )

    predictive_yield = (
        predictive_mab / (harvest_time + 1)
    )

    print("\nAPPROXIMATE PREDICTIVE INTERVALS")
    print("--------------------------------")

    for name, values in [
        ("mAb [mg/L]", predictive_mab),
        ("Value [$/L]", predictive_value),
        ("Space-time profit [$/L/day]", predictive_profit),
        ("Space-time yield [mg/L/day]", predictive_yield)
    ]:
        lower, upper = np.percentile(
            values, [2.5, 97.5]
        )

        print(
            f"{name}: [{lower:.4f}, {upper:.4f}]"
        )

    # Plot actual vs predicted mAb concentrations
    import matplotlib.pyplot as plt

    figures_dir = project_dir / "figures"
    figures_dir.mkdir(exist_ok=True)

    plt.figure(figsize=(7, 6))

    plt.scatter(
        y_test,
        test_predictions,
        alpha=0.6,
        edgecolors="black",
        linewidths=0.3,
        label="Test measurements"
    )

    plot_min = min(
        np.min(y_test),
        np.min(test_predictions)
    )
    plot_max = max(
        np.max(y_test),
        np.max(test_predictions)
    )

    plt.plot(
        [plot_min, plot_max],
        [plot_min, plot_max],
        "r--",
        label="Perfect prediction"
    )

    plt.xlabel("Actual mAb concentration (mg/L)")
    plt.ylabel("Predicted mAb concentration (mg/L)")
    plt.title("Random Forest: Actual vs Predicted mAb")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        figures_dir / "actual_vs_predicted.png",
        dpi=300
    )

    plt.close()

    print("\nActual vs predicted figure saved successfully.")

    # Plot predicted profit versus harvest time
    optimal_conditions = candidates[
        (candidates["Glucose [mM]_initial"] ==
         best_candidate["Glucose [mM]_initial"])
        &
        (candidates["Glutamine [mM]_initial"] ==
         best_candidate["Glutamine [mM]_initial"])
        &
        (candidates["VCD [cells/mL]_initial"] ==
         best_candidate["VCD [cells/mL]_initial"])
    ].sort_values("Harvest time [d]")

    plt.figure(figsize=(8, 5))

    plt.plot(
        optimal_conditions["Harvest time [d]"],
        optimal_conditions["Predicted space-time profit"],
        marker="o",
        linewidth=2,
        label="Predicted profit"
    )

    plt.scatter(
        best_candidate["Harvest time [d]"],
        best_candidate["Predicted space-time profit"],
        color="red",
        s=100,
        zorder=5,
        label="Predicted optimum"
    )

    plt.xlabel("Harvest time (days)")
    plt.ylabel("Space-time profit ($/L/day)")
    plt.title("Predicted Profit vs Harvest Time")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        figures_dir / "profit_vs_harvest_time.png",
        dpi=300
    )

    plt.close()

    print("\nProfit optimization figure saved successfully.")

    # Export optimal predicted operating conditions
    optimal_df = best_candidate.to_frame().T

    optimal_df.to_csv(
        tables_dir / "optimal_conditions.csv",
        index=False
    )

    # Export approximate predictive intervals
    interval_results = []

    for name, values in [
        ("mAb [mg/L]", predictive_mab),
        ("Value [$/L]", predictive_value),
        ("Space-time profit [$/L/day]", predictive_profit),
        ("Space-time yield [mg/L/day]", predictive_yield)
    ]:
        lower, upper = np.percentile(values, [2.5, 97.5])

        interval_results.append({
            "Metric": name,
            "Lower 2.5%": lower,
            "Upper 97.5%": upper
        })

    intervals_df = pd.DataFrame(interval_results)

    intervals_df.to_csv(
        tables_dir / "prediction_intervals.csv",
        index=False
    )

    print("\nFinal optimization tables exported successfully.")


if __name__ == "__main__":
    main()
