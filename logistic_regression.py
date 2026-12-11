import numpy as np


class MyOwnLogisticRegression:
    def __init__(self, learning_rate=0.001, n_iters=10000):
        self.lr = learning_rate
        self.n_iters = n_iters
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0.0

        for _ in range(self.n_iters):
            # 计算属于类别 1 的概率
            linear_model = np.dot(X, self.weights) + self.bias
            y_predicted = self._sigmoid(linear_model)

            # 计算二元交叉熵对应的梯度
            error = y_predicted - y
            dw = np.dot(X.T, error) / n_samples
            db = np.sum(error) / n_samples

            # 更新权重和偏置
            self.weights -= self.lr * dw
            self.bias -= self.lr * db

    def predict(self, X):
        linear_model = np.dot(X, self.weights) + self.bias
        probabilities = self._sigmoid(linear_model)
        return (probabilities > 0.5).astype(int)

    def _sigmoid(self, z):
        return 1 / (1 + np.exp(-z))
