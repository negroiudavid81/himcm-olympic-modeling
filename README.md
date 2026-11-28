# Olympic Event Selection Classifier (HiMCM Mathematical Modeling)

A machine learning and mathematical modeling project developed for the **High School Mathematical Contest in Modeling (HiMCM)** to evaluate which Sports, Disciplines, or Events (SDEs) best align with International Olympic Committee (IOC) criteria for the **2032 Brisbane Summer Olympics**[cite: 33, 36].

---

## Overview

To help the IOC determine which events should be added or removed from future Summer Games, we constructed an 11-feature quantitative framework across **74 Olympic sports** grounded in six IOC evaluation pillars[cite: 33, 38, 39]:

1. **Popularity & Accessibility**
2. **Gender Equity**
3. **Sustainability**
4. **Inclusivity** (global reach across 206 National Olympic Committees)
5. **Relevance & Innovation**
6. **Safety & Fair Play**[cite: 38, 41]

---

## Methodology & Modeling Pipeline

### 1. Feature Engineering
Raw sports participation, viewership, safety, and infrastructure data were normalized into 11 features—applying logarithmic scaling ($\log_{10}$) to skewed athlete/doping counts to prevent gradient explosion and gender-parity symmetry indices ($1 - \frac{|p_m - p_f|}{p_m + p_f}$) to measure male/female balance[cite: 39, 42, 43].

### 2. Baseline Logistic Regression & Bias Diagnosis
* Trained a binary logistic regression classifier validated with **Leave-One-Out Cross-Validation (LOOCV)**, achieving **89.19% accuracy**[cite: 33, 44].
* Diagnosed structural training-data bias: because 100% of aquatic sports in the 74-sport dataset were Summer Olympic events, the baseline model assigned an unrealistic positive weight ($+1.20$) to aquatic events while penalizing gender-balanced fanbases[cite: 47, 48].

### 3. Summer Olympic Sport Classifier (SOSC) & Sensitivity Analysis
* **Domain-Constrained Refinement:** Extracted the winter-sport indicator as a hard disqualifying predicate and re-tuned sustainability and gender-parity weights, lifting overall accuracy to **90.5%** with explainable parameters[cite: 33, 48, 49].
* **Gradient Sensitivity Analysis:** Derived the analytical gradient $\nabla P = P(1 - P)\mathbf{w}$ across all continuous features, verifying model stability with a maximum single-variable sensitivity bounded at $0.25$[cite: 52].

---

## 2032 Summer Olympics Candidate Evaluation

Evaluating five candidate events against the calibrated SOSC model produced the following qualification probabilities:

| Candidate Sport | Predicted Probability | Recommended for 2032? | Key Rationale |
| :--- | :---: | :---: | :--- |
| **Virtual Marathon** | **77.7%** | **Yes** | Strong participation growth, high gender parity, modern technological innovation[cite: 50, 51, 53] |
| **Pickleball** | **77.1%** | **Yes** | High global growth, low infrastructure footprint, strong gender balance[cite: 50, 51, 53] |
| **Ultimate Frisbee** | **62.2%** | **Yes** | High athlete gender equity ($0.91$) and zero specialized stadium requirements[cite: 50, 51] |
| **Bowling** | 62.0% | Deferred (2036) | Meets participation thresholds, but requires specialized single-use housing[cite: 50, 51] |
| **Snooker** | 47.6% | No | Below qualification threshold due to lower participation growth and fan parity[cite: 50, 51] |

---

## Repository Contents

* `olympic_classifier.py` — Leave-one-out cross-validation training script and calibrated SOSC inference model[cite: 55, 56]
* `HIMCM.pdf` — Full 27-page technical report, mathematical derivations, confusion matrices, and executive brief to the IOC[cite: 33, 44, 54]

## Tech Stack
* **Python**, **NumPy**, **Pandas**, **scikit-learn**, **Matplotlib**[cite: 44, 55, 56]
