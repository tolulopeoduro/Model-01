import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes

data = load_diabetes()

def compute_model_output(x, w, b):
    """
    Computes the prediction of a linear model.

    Args:
      x (ndarray (m,)): Data, m examples
      w (ndarray (m,)): weights
      b (scalar)   : model parameter

    Returns:
      f_wb (ndarray (m,)): model prediction
    """
    m = x.shape[0]
    f_wb = np.zeros(m)
    for i in range(m):
        f_wb[i] = np.dot(x[i], w) + b
    return f_wb


def compute_cost(x, y, w, b):
    """
    Computes the cost function for linear regression.

    Args:
      x (ndarray (m,)): Data, m examples
      y (ndarray (m,)): target values
      w, b (scalar)   : model parameters

    Returns:
      total_cost (float): The cost of using w, b as the parameters for linear regression
                          to fit the data points in x and y
    """
    m = x.shape[0]
    cost_sum = 0
    for i in range(m):
        prediction = np.dot(x[i], w) + b
        cost_sum += (prediction - y[i]) ** 2
    return (1 / (2 * m)) * cost_sum


def compute_gradient(x, y, w, b):
    """Computes the gradient of the cost function with respect to w and b."""
    m = x.shape[0]
    dj_dw = 0
    dj_db = 0

    for i in range(m):
        prediction = np.dot(x[i], w) + b
        error = prediction - y[i]
        dj_dw += error * x[i]
        dj_db += error

    return dj_dw / m, dj_db / m


def gradient_descent(x, y, w_init, b_init, rate, steps):
    """Runs gradient descent to learn w and b."""
    w = np.array(w_init, dtype=float)
    b = b_init

    for _ in range(steps):
        dj_dw, dj_db = compute_gradient(x, y, w, b)
        w -= rate * dj_dw
        b -= rate * dj_db

    return w, b


if __name__ == "__main__":
    x_train = data.data
    y_train = data.target

    w_init = np.zeros(x_train.shape[1])
    b_init = 0.0

    initial_pred = compute_model_output(x_train, w_init, b_init)
    initial_cost = compute_cost(x_train, y_train, w_init, b_init)

    trained_w, trained_b = gradient_descent(x_train, y_train, w_init, b_init, 0.5, 5000)

    trained_pred = compute_model_output(x_train, trained_w, trained_b)
    final_cost = compute_cost(x_train, y_train, trained_w, trained_b)

    print(f"[Model-01] Dataset shape: X={x_train.shape}, y={y_train.shape}")
    print(f"[Model-01] Initial cost: {initial_cost:.2f} -> Final cost: {final_cost:.2f}")
    print(f"[Model-01] Learned b = {trained_b:.4f}")
    print(f"[Model-01] Learned w = {np.round(trained_w, 2)}")
    print(f"[Model-01] First 5 actual:    {y_train[:5]}")
    print(f"[Model-01] First 5 predicted: {np.round(trained_pred[:5], 1)}")

    plt.scatter(y_train, initial_pred, c="b", alpha=0.35, label="Initial Prediction")
    plt.scatter(y_train, trained_pred, c="g", alpha=0.6, label="Trained Prediction")
    min_val, max_val = y_train.min(), y_train.max()
    plt.plot([min_val, max_val], [min_val, max_val], "r--", label="Ideal Fit (Predicted = Actual)")

    plt.title("Model-01: Multi-Feature Linear Regression")
    plt.xlabel("Actual Target")
    plt.ylabel("Predicted Target")
    plt.legend()
    plt.show()
