import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes

data = load_diabetes()

def compute_model_output(x, w, b):
    """
    Computes the prediction of a linear model.

    Args:
      x (ndarray (m,)): Data, m examples
      w, b (scalar)   : model parameters

    Returns:
      f_wb (ndarray (m,)): model prediction
    """
    m = len(x)
    f_wb = np.zeros(m)
    for i in range(m):
        f_wb[i] = w * x[i] + b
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
        prediction = w * x[i] + b
        cost_sum += (prediction - y[i]) ** 2
    return (1 / (2 * m)) * cost_sum


def compute_gradient(x, y, w, b):
    """Computes the gradient of the cost function with respect to w and b."""
    m = len(x)
    dj_dw = 0
    dj_db = 0

    for i in range(m):
        prediction = w * x[i] + b
        error = prediction - y[i]
        dj_dw += error * x[i]
        dj_db += error

    return dj_dw / m, dj_db / m


def gradient_descent(x, y, w_init, b_init, rate, steps):
    """Runs gradient descent to learn w and b."""
    w = w_init
    b = b_init

    for _ in range(steps):
        dj_dw, dj_db = compute_gradient(x, y, w, b)
        w -= rate * dj_dw
        b -= rate * dj_db

    return w, b


if __name__ == "__main__":
    x_train = data.data[:, 2]
    y_train = data.target

    trained_w, trained_b = gradient_descent(x_train, y_train, 100, 100, 0.1, 2000)

    initial_pred = compute_model_output(x_train, 100, 100)
    trained_pred = compute_model_output(x_train, trained_w, trained_b)
    final_cost = compute_cost(x_train, y_train, trained_w, trained_b)

    print(f"[Model-01] Initial predictions: {initial_pred}")
    print(f"[Model-01] Trained predictions: {trained_pred}")
    print(f"[Model-01] Learned w = {trained_w:.4f}, b = {trained_b:.4f}, cost = {final_cost:.6f}")

    plt.plot(x_train, initial_pred, c="b", label="Initial Prediction (w=100, b=100)")
    plt.plot(x_train, trained_pred, c="g", label="Trained Prediction")
    plt.scatter(x_train, y_train, marker="x", c="r", label="Actual Values")

    plt.title("Model-01: Linear Regression")
    plt.ylabel("Target")
    plt.xlabel("Feature")
    plt.legend()
    plt.show()
