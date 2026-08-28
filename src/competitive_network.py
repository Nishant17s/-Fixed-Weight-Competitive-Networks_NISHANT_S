"""Fixed-weight competitive network for machine condition classification."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "dataset" / "machine_sensor_data.csv"
RESULTS_DIR = ROOT / "results"

FEATURES = ("vibration_mm_s", "temperature_c")
PROTOTYPES = {
    "Normal": (0.15, 0.10),
    "Warning": (0.50, 0.50),
    "Critical": (0.90, 0.90),
}


def load_data(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def feature_limits(rows: list[dict[str, str]]) -> dict[str, tuple[float, float]]:
    return {
        feature: (
            min(float(row[feature]) for row in rows),
            max(float(row[feature]) for row in rows),
        )
        for feature in FEATURES
    }


def normalize(values: tuple[float, float], limits: dict[str, tuple[float, float]]) -> tuple[float, float]:
    normalized = []
    for value, feature in zip(values, FEATURES):
        lower, upper = limits[feature]
        normalized.append((value - lower) / (upper - lower))
    return tuple(normalized)


def distances(vector: tuple[float, float]) -> dict[str, float]:
    return {
        label: math.sqrt(sum((value - prototype[index]) ** 2 for index, value in enumerate(vector)))
        for label, prototype in PROTOTYPES.items()
    }


def classify(vector: tuple[float, float]) -> tuple[str, dict[str, float]]:
    scores = distances(vector)
    winner = min(scores, key=scores.get)
    return winner, scores


def classify_rows(rows: list[dict[str, str]], limits: dict[str, tuple[float, float]]) -> list[dict[str, str]]:
    predictions = []
    for row in rows:
        values = tuple(float(row[feature]) for feature in FEATURES)
        vector = normalize(values, limits)
        winner, scores = classify(vector)
        predictions.append(
            {
                "machine_id": row["machine_id"],
                "actual_condition": row["condition"],
                "predicted_condition": winner,
                "distance_to_winner": f"{scores[winner]:.4f}",
                "vibration_mm_s": row["vibration_mm_s"],
                "temperature_c": row["temperature_c"],
            }
        )
    return predictions


def save_predictions(predictions: list[dict[str, str]]) -> None:
    output_path = RESULTS_DIR / "predictions.csv"
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=predictions[0].keys())
        writer.writeheader()
        writer.writerows(predictions)


def save_plot(rows: list[dict[str, str]], new_prediction: str) -> None:
    colors = {"Normal": "#2a9d8f", "Warning": "#e9c46a", "Critical": "#e76f51"}
    figure, axis = plt.subplots(figsize=(8, 5))
    for condition, color in colors.items():
        selected = [row for row in rows if row["condition"] == condition]
        axis.scatter(
            [float(row["vibration_mm_s"]) for row in selected],
            [float(row["temperature_c"]) for row in selected],
            label=condition,
            color=color,
            s=70,
            edgecolors="black",
        )
    axis.scatter([3.1], [66], marker="*", s=220, color="#264653", edgecolors="white", linewidths=1.2, label=f"New machine -> {new_prediction}")
    axis.set_title("Fixed-Weight Competitive Network")
    axis.set_xlabel("Vibration (mm/s)")
    axis.set_ylabel("Temperature (C)")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "competitive_map.png", dpi=160)
    plt.close(figure)


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    rows = load_data(DATA_PATH)
    limits = feature_limits(rows)
    predictions = classify_rows(rows, limits)
    save_predictions(predictions)

    correct = sum(item["actual_condition"] == item["predicted_condition"] for item in predictions)
    accuracy = correct / len(predictions)
    new_vector = normalize((3.1, 66.0), limits)
    new_prediction, new_scores = classify(new_vector)
    save_plot(rows, new_prediction)

    print("FIXED-WEIGHT COMPETITIVE NETWORK")
    print(f"Training examples evaluated: {len(rows)}")
    print(f"Prototype neurons: {', '.join(PROTOTYPES)}")
    print(f"Training-set accuracy: {accuracy:.2%} ({correct}/{len(rows)})")
    print(f"New observation: vibration=3.1 mm/s, temperature=66 C")
    print(f"Normalized vector: ({new_vector[0]:.4f}, {new_vector[1]:.4f})")
    print(f"Distances: {', '.join(f'{label}={value:.4f}' for label, value in new_scores.items())}")
    print(f"Winning neuron: {new_prediction}")
    print("Saved: results/predictions.csv and results/competitive_map.png")


if __name__ == "__main__":
    main()
