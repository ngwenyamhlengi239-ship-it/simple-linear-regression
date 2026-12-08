import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error

# ---------- load ----------
df = pd.read_csv("Salary_dataset.csv", index_col=0)          # first column = index
x = df["YearsExperience"]
y = df["Salary"]
X = x.values.reshape(-1, 1)                        # sklearn needs 2D

# ---------- split: 80% train, 20% test (shuffled, reproducible) ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=True, random_state=42
)

# ---------- model: plain linear regression (no regularization) ----------
model = LinearRegression()
model.fit(X_train, y_train)

# ---------- evaluation ----------
y_pred = model.predict(X_test)
train_r2 = model.score(X_train, y_train)
test_r2 = model.score(X_test, y_test)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
mae = mean_absolute_error(y_test, y_pred)

# ---------- plot: data + regression line + error info ----------
line_x = [[x.min()], [x.max()]]                    # line spans the data range

plt.figure(figsize=(7, 5))
plt.scatter(X_train, y_train, color="green", label="Train data")
plt.scatter(X_test, y_test, color="blue", label="Test data")
plt.plot(line_x, model.predict(line_x), color="red", label="Regression line")

# vertical sticks = how far each test prediction is from the actual value
for xi, yi, pi in zip(X_test, y_test, y_pred):
    plt.plot([xi[0], xi[0]], [yi, pi], color="gray", lw=1, ls="--")

# error summary box on the chart
plt.text(
    0.02, 0.98,
    f"Test R²  = {test_r2:.3f}\nMSE     = {mse:,.0f}\nRMSE    = {rmse:,.0f}\nMAE     = {mae:,.0f}",
    transform=plt.gca().transAxes, va="top", fontsize=9,
    bbox=dict(boxstyle="round", fc="white", ec="gray"),
)

plt.xlabel("Experience (years)")
plt.ylabel("Salary")
plt.title("Salary vs Experience – Linear Regression")
plt.legend()
plt.tight_layout()
plt.show()

# ---------- basic report ----------
print("=" * 40)
print("LINEAR REGRESSION REPORT")
print("=" * 40)
print(f"Rows               : {len(df)}  (train {len(X_train)} / test {len(X_test)})")
print(f"Equation           : salary = {model.coef_[0]:,.2f} * experience + {model.intercept_:,.2f}")
print(f"Train R²           : {train_r2:.3f}")
print(f"Test  R²           : {test_r2:.3f}")
print(f"MSE                : {mse:,.2f}")
print(f"RMSE               : {rmse:,.2f}  (avg error in salary units)")
print(f"MAE                : {mae:,.2f}")
print(f"Gap train - test R²: {train_r2 - test_r2:.3f}")
print("=" * 40)