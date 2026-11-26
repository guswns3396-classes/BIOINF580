import numpy as np
import matplotlib.pyplot as plt

def plot_decision_boundary(model, X, y, title, ax=None):
    """
    Plot decision boundary for a trained SVM model.
    Parameters
    ----------
    model : trained SVM model (with predict)
    X, y  : data points and true labels
    title : string, plot title
    ax    : optional matplotlib axis
    """
    # Create grid
    x_min, x_max = X[:,0].min() - 1, X[:,0].max() + 1
    y_min, y_max = X[:,1].min() - 1, X[:,1].max() + 1
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 300),
        np.linspace(y_min, y_max, 300)
    )
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    # If no axis is provided, create one
    if ax is None:
        fig, ax = plt.subplots(figsize=(6,5))

    # Plot filled contour
    ax.contourf(xx, yy, Z, cmap="coolwarm", alpha=0.25)
    ax.scatter(X[:,0], X[:,1], c=y, cmap="coolwarm", edgecolors="k", s=30, alpha=0.7)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Feature 1 (standardized)")
    ax.set_ylabel("Feature 2 (standardized)")
    ax.grid(True)

    # Return axis to allow subplot use
    return ax
