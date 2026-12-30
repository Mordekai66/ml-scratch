# Mathematical Derivations

This document provides the foundational mathematics, objective functions, and optimization strategies implemented across the `ml_scratch` repo.

---

## Table of Contents

1. [Linear Regression](#1-linear-regression)
2. [Logistic Regression](#2-logistic-regression)
3. [K-Nearest Neighbors](#3-k-nearest-neighbors)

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

---

## 3. K-Nearest Neighbors

K-Nearest Neighbors (KNN) is a **non-parametric, instance-based** classifier. Unlike Linear/Logistic Regression, there is **no training phase** and **no loss function to minimize** — the model simply memorizes the training set and defers all computation to prediction time.

Given a training set $\{(x^{(i)}, y^{(i)})\}_{i=1}^{n}$ with $x^{(i)} \in \mathbb{R}^d$ and $y^{(i)} \in \{1, \dots, C\}$, and a query point $x \in \mathbb{R}^d$, KNN predicts:

$$\hat{y}(x) = \text{mode}\left\{ y^{(i)} : i \in \mathcal{N}_k(x) \right\}$$

where $\mathcal{N}_k(x)$ is the set of indices of the $k$ training points closest to $x$ under some distance metric.

### Distance Metric (Euclidean)

The default distance is the Euclidean norm:

$$d(x, x^{(i)}) = \|x - x^{(i)}\|_2 = \sqrt{\sum_{j=1}^{d} (x_j - x^{(i)}_j)^2}$$

### Vectorized Distance Computation

Computing all pairwise distances naively requires $O(n \cdot m \cdot d)$ operations. Using the identity:

$$\|x - x^{(i)}\|_2^2 = \|x\|_2^2 + \|x^{(i)}\|_2^2 - 2\, x^\top x^{(i)}$$

we can compute the full $m \times n$ distance matrix in a single matrix multiplication:

$$D^2 = \mathbf{a}\mathbf{1}^\top + \mathbf{1}\mathbf{b}^\top - 2 X_{\text{test}} X_{\text{train}}^\top$$

where $a_i = \|x_{\text{test}}^{(i)}\|_2^2$ and $b_j = \|x_{\text{train}}^{(j)}\|_2^2$. The square root is then applied element-wise.

### Numerical Stability

Floating-point rounding can produce tiny negative values in the squared-distance matrix (e.g., $-10^{-16}$), which would yield `NaN` under `np.sqrt`. We therefore clip at zero:

$$D = \sqrt{\max(D^2, 0)}$$

### Prediction Rule (Majority Vote)

For each query $x$, we select the $k$ training indices with the smallest distances:

$$\mathcal{N}_k(x) = \underset{S \subseteq \{1, \dots, n\},\; |S| = k}{\arg\min} \sum_{i \in S} d(x, x^{(i)})$$

Then take the **most frequent label** among the neighbors:

$$\hat{y}(x) = \arg\max_{c} \sum_{i \in \mathcal{N}_k(x)} \mathbb{1}\!\left[y^{(i)} = c\right]$$

Ties are broken by taking the smallest label (the default behavior of `np.argmax` on the `np.unique` counts).

### No Training, No Loss

KNN has **no parameters to learn** and **no gradient descent loop**. The `fit()` method merely stores `(X_train, y_train)`. All work happens during `predict()`, which costs:

- **Training:** $O(1)$ (just storage)
- **Prediction:** $O(m \cdot n \cdot d)$ for distances + $O(m \cdot n \log n)$ for sorting

This is why KNN is called a **lazy learner** — and why evaluating it requires a **held-out test set**: training accuracy is meaningless because every training point is its own nearest neighbor (distance = 0), giving $\hat{y}(x^{(i)}) = y^{(i)}$ trivially and accuracy $= 1.0$.

### Effect of $k$

- **$k = 1$**: 1-NN — high variance, low bias (overfits).
- **Large $k$**: approaches the majority class — low variance, high bias (underfits).
- **$k = \sqrt{n}$** is a common heuristic starting point.

For binary classification, choosing an **odd $k$** prevents ties in the majority vote.