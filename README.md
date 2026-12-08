# Project 04: First Machine Learning Classifier (Titanic Survival Prediction)

**Internship Track:** Data Science & AI — InternCircle  
**Tools Used:** Python 3, Scikit-Learn, Pandas, NumPy, Matplotlib, Seaborn, JupyterLab

## Prediction Objective
Predict whether a Titanic passenger survived (`survived`: `1` = Survived, `0` = Did not survive) from four passenger attributes: ticket class (`pclass`), biological sex (`sex`), age (`age`), and fare (`fare`).

## Model Evaluation Summary
| Metric | Value | Notes |
| :--- | :--- | :--- |
| **Dataset Size** | `714` rows (`571` train / `143` test) | `80/20` stratified split (`random_state=42`) |
| **Majority-Class Baseline** | **59.44%** | Always predicting the most frequent class (`0`) |
| **Decision Tree (`max_depth=4`) Accuracy** | **79.72%** | **+20.28%** improvement over baseline |
| **Mean Squared Error (MSE)** | **0.2028** | Binary classification error rate (`1 - Accuracy`) |

### Confusion Matrix Breakdown (`143` Test Passengers)
- **True Negatives (`72`):** Correctly predicted non-survivors.
- **False Positives (`13`):** Non-survivors incorrectly predicted to survive.
- **False Negatives (`16`):** Survivors missed by the classifier.
- **True Positives (`42`):** Correctly predicted survivors.

### Feature Importances
1. **`sex`:** **54.51%**
2. **`pclass`:** **23.50%**
3. **`age`:** **13.76%**
4. **`fare`:** **8.24%**

## Visual Results & Overfitting Analysis
![Confusion Matrix and Feature Importances](dt_confusion_matrix_and_features.png)
![Overfitting Curve](dt_overfitting_depth_curve.png)

## Limitations
- Dropping `177` rows with missing age values reduces the test split to `143` records, making accuracy sensitive to small sample fluctuations.
- A single decision tree uses axis-aligned threshold splits and omits family size (`sibsp`, `parch`) and embarkation port context.

## How to Run
1. Install dependencies: `pip install scikit-learn pandas numpy matplotlib seaborn jupyter`
2. Open `Titanic_DecisionTree_Project04.ipynb` in JupyterLab and run **Kernel > Restart Kernel and Run All Cells**.
