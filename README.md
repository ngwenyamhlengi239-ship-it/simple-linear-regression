# Linear Regression Salary Prediction

A simple linear regression project that predicts employee salary from years of work experience using scikit-learn.

## Project Files

- `formalLinearRegression.py` — Loads the dataset, trains the model, evaluates it, and creates a plot.
- `Salary_dataset.csv` — Dataset containing years of experience and salary.

## Requirements

Install the required Python libraries:

```bash
pip install pandas matplotlib scikit-learn
```

## Dataset Format

The CSV file should contain these columns:

```text
YearsExperience,Salary
```

The script removes the CSV index column automatically by using:

```python
pd.read_csv("Salary_dataset.csv", index_col=0)
```

## How It Works

1. Loads `Salary_dataset.csv`.
2. Uses `YearsExperience` as the feature.
3. Uses `Salary` as the target.
4. Splits the data into 80% training and 20% test data.
5. Trains a scikit-learn `LinearRegression` model.
6. Calculates evaluation metrics.
7. Displays a scatter plot with the regression line and prediction errors.

## Run the Project

Place `formalLinearRegression.py` and `Salary_dataset.csv` in the same folder, then run:

```bash
python formalLinearRegression.py
```

## Evaluation Metrics

The program displays:

- Training R²
- Test R²
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)
- Difference between training and test R²

## Example Model Equation

The script also prints the fitted equation:

```text
salary = coefficient × experience + intercept
```

## Visualization

The chart shows:

- Green dots for training data
- Blue dots for test data
- A red linear regression line
- Gray dashed lines representing test prediction errors
- A summary of test R² and error metrics
