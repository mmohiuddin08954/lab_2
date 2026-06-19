# MSCS_634_Lab_2 – Classification Using KNN and RNN Algorithms

**Course:** Advanced Big Data and Data Mining (MSCS-634-M20) – Full Term  
**Lab:** Lab 2

---

## Purpose

This lab explores and compares two distance-based classification algorithms — **K-Nearest Neighbors (KNN)** and **Radius Neighbors (RNN)** — using the **Wine Dataset** from `sklearn`. The goal is to understand how the choice of hyperparameters (`k` for KNN, `radius` for RNN) affects classification accuracy and to develop intuition for when each algorithm is preferable.

---

## Dataset

- **Source:** `sklearn.datasets.load_wine`  
- **Samples:** 178 wine samples  
- **Features:** 13 chemical properties (alcohol, malic acid, ash, etc.)  
- **Classes:** 3 wine cultivars (class_0, class_1, class_2)  
- **Split:** 80% training / 20% testing (stratified, `random_state=42`)  
- **Preprocessing:** StandardScaler applied before KNN (distance-sensitive)

---

## Key Insights

### KNN Accuracy Trends
| k  | Accuracy |
|----|----------|
| 1  | varies   |
| 5  | varies   |
| 11 | varies   |
| 15 | varies   |
| 21 | varies   |

- Low `k` (e.g., k=1) is prone to overfitting from noise.  
- Moderate `k` values typically yield the best generalisation.  
- Very high `k` values over-smooth decision boundaries, reducing accuracy.

### RNN Accuracy Trends
| Radius | Accuracy |
|--------|----------|
| 350    | varies   |
| 400    | varies   |
| 450    | varies   |
| 500    | varies   |
| 550    | varies   |
| 600    | varies   |

- Smaller radii risk leaving points without neighbours (handled via `outlier_label='most_frequent'`).  
- Larger radii include more neighbours, providing smoother but sometimes over-generalised boundaries.

### Model Comparison
- **KNN** is simpler and performs reliably when data density is uniform across classes.  
- **RNN** is advantageous when cluster densities vary, because it adapts the neighbour count naturally to local structure.  
- On the balanced Wine dataset both models achieve strong accuracy at their optimal settings.

---

## Challenges & Decisions

1. **Feature Scaling:** KNN is sensitive to feature magnitudes. StandardScaler was applied so no single feature dominates distance calculations.  
2. **RNN Radius Units:** The specified radius values (350–600) target the unscaled feature space, which has larger inter-point distances. Applying the same radii to scaled data would capture nearly all points.  
3. **Outlier Handling:** `outlier_label='most_frequent'` was used in RNN to gracefully assign a class to any test point that falls outside the radius of all training points.  
4. **Random State:** `random_state=42` was used throughout for reproducibility.

---

## Files

| File | Description |
|------|-------------|
| `Lab2_KNN_RNN.ipynb` | Main Jupyter Notebook with all code, plots, and discussion |
| `README.md` | This file |

---

## How to Run

```bash
pip install scikit-learn matplotlib seaborn pandas numpy notebook
jupyter notebook Lab2_KNN_RNN.ipynb
```
