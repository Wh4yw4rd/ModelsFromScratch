import numpy as np
import matplotlib.pyplot as plt

class LogisticRegressor:

    def __init__(self, input_dim: int):
        self.weights = np.random.randn(input_dim, 1) * 0.01
        self.bias = 0
        self.costs = None

    
    def sigmoid(self, X):
        return 1 / (1 + np.exp(-X))
    

    # After testing with sigmoid and loss derivatives as separate functions, I found the loss gradient gave a divide by zero error
    # as accuracy increased and y_hat approached 0 on negative examples and 1 - y_hat approached 0 on positive examples. Thus I 
    # have combined the two to eliminate the denominator.
    """
    def delta_sigmoid(self, y_hat):
        return y_hat * (1 - y_hat)
    """
    

    def cross_entropy_cost(self, y, y_hat):
        m = y.shape[1]
        return - np.sum(y * np.log(y_hat) + (1 - y) * np.log(1 - y_hat), axis = 1) / m


    """
    def delta_cross_entropy(self, y, y_hat):
        return (y_hat - y) / (y_hat * (1 - y_hat))
    """


    def derivative(self, y, y_hat):
        return y_hat - y


    def forward(self, X: np.array):
        return self.sigmoid(np.dot(self.weights.T, X) + self.bias)
    

    def backward(self, X: np.array, derivative: np.array, learning_rate: float = 0.01):
        m = X.shape[1]
        # derivative = delta_sig * delta_loss
        self.weights -= learning_rate * np.sum(np.dot(derivative, X.T), axis = 1) / m
        self.bias -= learning_rate * np.sum(derivative, axis = 1)


    def train(self, X: np.array, y: np.array, epochs = 100, learning_rate: float = 0.01):
        self.costs = []
        for i in range(0, epochs):
            y_hat = self.forward(X)
            self.costs.append(self.cross_entropy_cost(y, y_hat))
            # loss_div = self.delta_cross_entropy(y, y_hat)
            # sig_div = self.delta_sigmoid(y_hat)
            derivative = self.derivative(y, y_hat)
            self.backward(X, derivative, learning_rate)


# Testing

np.random.seed(50)

model = LogisticRegressor(2)

# Simple data: 1 if x1 + x2 > 5, 0 otherwise

X = np.array([[1, 3], [4, 5], [2, 0], [5, 8], [12, 3], [1, 1], [2, 1], [0, 0], [1, 3], [1, 7], [0, 8], [1, 4], [2, 4], [20, 0], [4, 0]]).T

print(np.sum(X, axis = 1))

y = np.array([[0, 1, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 1, 1, 0]])

model.train(X, y, 10000, 0.001)
plt.plot(model.costs)
plt.show()

X_test = np.array([[1, 2], [5, 10]]).T
y_test = np.array([[0, 1]])

print(model.forward(X_test))