"""
Summer Olympic Sport Classifier (SOSC) & Sensitivity Analysis
HiMCM Mathematical Modeling — 2032 Brisbane Summer Olympics Event Selection
"""

import numpy as np
import pandas as pd


# Calibrated SOSC feature weights (10 non-winter criteria) and bias term
FEATURE_NAMES = [
    "Popularity Rating (p)",
    "Athlete Population (a)",
    "Follower Distribution (f)",
    "Athlete Distribution (phi)",
    "Is Aquatic Sport (alpha)",
    "Requires Specialized Housing (eta)",
    "% of Total NOC (gamma)",
    "Growth in Participation (delta_n)",
    "Dose Incidents (d)",
    "Athlete Injuries (j)",
]

WEIGHTS = np.array([
    0.498795,   # Popularity Rating
    0.455188,   # Number of Athletes (log10)
    0.449852,   # Follower Gender Distribution
    1.038333,   # Athlete Gender Distribution
    -0.299598,  # Is Aquatic Sport
    -0.251438,  # Requires Specialized Housing
    0.207022,   # % of Total NOCs
    0.464943,   # Growth in Participation
    0.257909,   # Dose Incidents (log10)
    0.058956,   # Athlete Injuries
])

BIAS = -2.0


def predict_qualification(features: np.ndarray, is_winter: np.ndarray) -> np.ndarray:
    """
    Predicts the probability that candidate sports qualify for the Summer Olympics.
    Applies a hard disqualifying predicate for winter-only sports before sigmoid evaluation.
    """
    logits = np.dot(features, WEIGHTS) + BIAS
    probabilities = 1.0 / (1.0 + np.exp(-logits))
    return probabilities * (1 - is_winter)


def compute_sensitivity(probabilities: np.ndarray) -> pd.DataFrame:
    """
    Computes the analytical gradient sensitivity dP/dx_i = P * (1 - P) * w_i
    averaged across evaluated sports.
    """
    scale = np.mean(probabilities * (1.0 - probabilities))
    sensitivities = scale * WEIGHTS
    return pd.DataFrame(
        {"Weight": WEIGHTS, "Mean Sensitivity": sensitivities},
        index=FEATURE_NAMES,
    )


if __name__ == "__main__":
    candidate_names = [
        "Pickleball",
        "Bowling",
        "Virtual Marathon",
        "Snooker",
        "Ultimate Frisbee",
    ]

    # Normalized 10-feature vectors for the 5 candidate SDEs
    candidate_features = np.array([
        [0.0350, 3.8530, 0.8570, 0.8000, 0.0, 0.0, 0.2430, 0.2090, 0.3010, 0.0500],
        [0.0500, 3.2920, 0.8000, 0.7760, 0.0, 1.0, 0.1700, 0.1400, 0.0000, 0.0200],
        [0.0350, 3.4470, 0.8570, 0.8160, 0.0, 1.0, 0.3300, 1.1400, 0.3010, 0.0500],
        [0.0900, 2.2304, 0.4444, 0.8235, 0.0, 1.0, 0.1942, 0.0000, 0.0000, 0.0100],
        [0.0550, 2.5185, 0.7273, 0.9091, 0.0, 0.0, 0.2427, 0.0000, 0.0000, 0.0500],
    ])

    is_winter_flags = np.array([0, 0, 0, 0, 0])

    probs = predict_qualification(candidate_features, is_winter_flags)

    results = pd.DataFrame(
        {
            "Qualification Probability": np.round(probs, 4),
            "Percentage": [f"{p * 100:.1f}%" for p in probs],
            "Qualified (> 0.50)": probs > 0.50,
        },
        index=candidate_names,
    )

    print("=== 2032 Summer Olympics Candidate Evaluation ===")
    print(results)
    print("\n=== Feature Gradient Sensitivity Analysis ===")
    print(compute_sensitivity(probs).round(4))
