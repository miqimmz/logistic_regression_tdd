import numpy as np

from logistic_regression import MyOwnLogisticRegression


def test_logistic_regression_on_synthetic_data():
    # 生成两组数据，分别标记为 0 和 1
    np.random.seed(42)
    X_class0 = np.random.randn(100, 2) * 0.5 + [1, 1]
    X_class1 = np.random.randn(100, 2) * 0.5 + [3, 3]

    X = np.vstack([X_class0, X_class1])
    y = np.array([0] * 100 + [1] * 100)

    model = MyOwnLogisticRegression(
        learning_rate=0.1,
        n_iters=2000,
    )
    model.fit(X, y)
    predictions = model.predict(X)

    accuracy = np.mean(predictions == y)
    assert accuracy > 0.95


def test_predict_returns_correct_shape():
    model = MyOwnLogisticRegression()
    X = np.array([[1, 2], [2, 3], [3, 4]])
    y = np.array([0, 1, 0])

    model.fit(X, y)
    predictions = model.predict(X)

    assert predictions.shape == y.shape
