# Mathematical Derivations

This document provides the foundational mathematics, objective functions, and optimization strategies implemented across the `ml_scratch` repo.

---

## Table of Contents

1. [Linear Regression](#1-linear-regression)
2. [Logistic Regression](#2-logistic-regression)

---

## 1. Linear Regression

Given input features $X \in \mathbb{R}^{n \times d}$ and continuous targets $y \in \mathbb{R}^n$, we model predictions as:

$$\hat{y} = Xw + b$$

### Objective Function (Mean Squared Error)

$$J(w, b) = \frac{1}{2n} \sum_{i=1}^n (\hat{y}^{(i)} - y^{(i)})^2 = \frac{1}{2n} \|Xw + b\mathbf{1} - y\|_2^2$$

### Analytical Gradients

$$\frac{\partial J}{\partial w} = \frac{1}{n} X^T (\hat{y} - y)$$

$$\frac{\partial J}{\partial b} = \frac{1}{n} \sum_{i=1}^n (\hat{y}^{(i)} - y^{(i)})$$

### Normal Equation (Closed-Form Solution)

Setting gradients to zero and absorbing $b$ into $w$ via an augmented feature matrix $\tilde{X} = [X \;\; \mathbf{1}]$:

$$\tilde{w} = (\tilde{X}^T \tilde{X})^{-1} \tilde{X}^T y$$

In practice we solve the linear system $\tilde{X}^T \tilde{X} \tilde{w} = \tilde{X}^T y$ using `np.linalg.solve` rather than explicitly inverting the matrix.

### Gradient Descent Update

$$w \leftarrow w - \eta \frac{\partial J}{\partial w}, \qquad b \leftarrow b - \eta \frac{\partial J}{\partial b}$$

where $\eta$ is the learning rate.

---

## 2. Logistic Regression

For binary classification labels $y \in \{0, 1\}$, linear outputs are passed through the Sigmoid activation function:

$$z = Xw + b, \quad \sigma(z) = \frac{1}{1 + e^{-z}}$$

$$\hat{y} = P(y = 1 \mid X) = \sigma(z)$$

### Objective Function (Binary Cross-Entropy Loss)

$$J(w, b) = -\frac{1}{n} \sum_{i=1}^n \left[ y^{(i)} \log(\hat{y}^{(i)}) + (1 - y^{(i)}) \log(1 - \hat{y}^{(i)}) \right]$$

### Analytical Gradients

Using the derivative property of sigmoid $\sigma'(z) = \sigma(z)(1 - \sigma(z))$:

$$\frac{\partial J}{\partial w} = \frac{1}{n} X^T (\hat{y} - y)$$

$$\frac{\partial J}{\partial b} = \frac{1}{n} \sum_{i=1}^n (\hat{y}^{(i)} - y^{(i)})$$

### Numerical Stability

To prevent overflow in $e^{-z}$ for large negative $z$, the sigmoid is implemented in a numerically stable piecewise form:

$$\sigma(z) = \begin{cases} \frac{1}{1 + e^{-z}} & z \geq 0 \\ \frac{e^{z}}{1 + e^{z}} & z < 0 \end{cases}$$

Similarly, the log-loss is computed from the logits $z$ directly using the identity:

$$\log \sigma(z) = -\,\text{softplus}(-z), \qquad \log(1 - \sigma(z)) = -\,\text{softplus}(z)$$

where $\text{softplus}(x) = \log(1 + e^{x})$, avoiding $\log(0)$.