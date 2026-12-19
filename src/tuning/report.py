"""Generate reports and visualizations for Optuna studies."""

import json
from pathlib import Path

import optuna
import pandas as pd

from optuna.visualization import (
    plot_optimization_history,
    plot_param_importances,
    plot_parallel_coordinate,
    plot_slice,
)


def save_tuning_report(
    study: optuna.Study,
    output_dir: str | Path,
) -> None:
    """Save tuning results, best parameters, and visualizations."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    _save_trials_csv(study, output_dir)
    _save_best_params(study, output_dir)
    _save_plots(study, output_dir)
    _save_markdown_report(study, output_dir)


def _save_trials_csv(
    study: optuna.Study,
    output_dir: Path,
) -> None:
    """Export all trial results to CSV."""

    dataframe = study.trials_dataframe(
        attrs=("number", "value", "params", "state", "duration"),
    )

    dataframe = dataframe.sort_values(
        by="value",
        ascending=True,
        na_position="last",
    )

    dataframe.to_csv(
        output_dir / "trials.csv",
        index=False,
    )


def _save_best_params(
    study: optuna.Study,
    output_dir: Path,
) -> None:
    """Export the best trial information to JSON."""

    if not study.best_trials:
        raise ValueError("Study has no completed trials.")

    best_trial = study.best_trial

    result = {
        "trial_number": best_trial.number,
        "best_value": best_trial.value,
        "params": best_trial.params,
        "state": best_trial.state.name,
    }

    with open(
        output_dir / "best_params.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            result,
            file,
            indent=4,
            ensure_ascii=False,
        )


def _save_plots(
    study: optuna.Study,
    output_dir: Path,
) -> None:
    """Export Optuna visualizations as HTML files."""

    plots = {
        "optimization_history.html": plot_optimization_history,
        "parameter_importance.html": plot_param_importances,
        "parallel_coordinate.html": plot_parallel_coordinate,
        "slice.html": plot_slice,
    }

    for filename, plot_function in plots.items():
        try:
            figure = plot_function(study)
            figure.write_html(
                str(output_dir / filename),
            )
        except (ValueError, RuntimeError) as error:
            print(
                f"Warning: Could not generate {filename}: {error}"
            )


def _save_markdown_report(
    study: optuna.Study,
    output_dir: Path,
) -> None:
    """Generate a human-readable Markdown report."""

    completed_trials = [
        trial
        for trial in study.trials
        if trial.state == optuna.trial.TrialState.COMPLETE
    ]

    failed_trials = [
        trial
        for trial in study.trials
        if trial.state == optuna.trial.TrialState.FAIL
    ]

    pruned_trials = [
        trial
        for trial in study.trials
        if trial.state == optuna.trial.TrialState.PRUNED
    ]

    if not completed_trials:
        raise ValueError("Study has no completed trials.")

    best_trial = study.best_trial

    lines = [
        "# Hyperparameter Tuning Report",
        "",
        "## Summary",
        "",
        f"- Study name: {study.study_name}",
        f"- Total trials: {len(study.trials)}",
        f"- Completed trials: {len(completed_trials)}",
        f"- Failed trials: {len(failed_trials)}",
        f"- Pruned trials: {len(pruned_trials)}",
        f"- Best trial: {best_trial.number}",
        f"- Best validation loss: {best_trial.value:.6f}",
        "",
        "## Best Hyperparameters",
        "",
        "| Hyperparameter | Value |",
        "|---|---:|",
    ]

    for name, value in best_trial.params.items():
        lines.append(f"| {name} | {value} |")

    lines.extend([
        "",
        "## Top 10 Trials",
        "",
        "| Trial | Validation Loss | Parameters |",
        "|---:|---:|---|",
    ])

    top_trials = sorted(
        completed_trials,
        key=lambda trial: trial.value,
    )[:10]

    for trial in top_trials:
        params = ", ".join(
            f"{name}={value}"
            for name, value in trial.params.items()
        )

        lines.append(
            f"| {trial.number} | {trial.value:.6f} | {params} |"
        )

    lines.extend([
        "",
        "## Visualizations",
        "",
        "- [Optimization History](optimization_history.html)",
        "- [Parameter Importance](parameter_importance.html)",
        "- [Parallel Coordinate](parallel_coordinate.html)",
        "- [Slice Plot](slice.html)",
        "",
        "## Trial Results",
        "",
        "See [trials.csv](trials.csv) for complete trial results.",
    ])

    (output_dir / "report.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )
