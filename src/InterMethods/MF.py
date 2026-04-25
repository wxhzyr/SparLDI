import numpy as np

class MF():
    def __init__(self, X, k, alpha, beta, iterations, decay_rate=0.95, min_alpha=1e-5):
        """
        Perform matrix factorization with learning rate decay
        """
        self.X = X
        self.num_samples, self.num_features = X.shape
        self.k = k
        self.alpha = alpha
        self.beta = beta
        self.iterations = iterations
        self.decay_rate = decay_rate
        self.min_alpha = min_alpha
        self.not_nan_index = (np.isnan(self.X) == False)
        self.b_u = np.zeros(self.num_samples)
        self.b_v = np.zeros(self.num_features)
        self.b = np.mean(self.X[np.where(self.not_nan_index)])
        self.samples = [
            (i, j, self.X[i, j])
            for i in range(self.num_samples)
            for j in range(self.num_features)
            if not np.isnan(self.X[i, j])
        ]
        self.U = np.random.normal(scale=1. / self.k, size=(self.num_samples, self.k))
        self.V = np.random.normal(scale=1. / self.k, size=(self.num_features, self.k))

    def train(self):
        training_process = []
        current_alpha = self.alpha
        for epoch in range(self.iterations):
            np.random.shuffle(self.samples)
            self.sgd(current_alpha)
            se = self.square_error()
            training_process.append((epoch, se))
            # Update learning rate with decay
            current_alpha = max(self.min_alpha, current_alpha * self.decay_rate)
            if (epoch + 1) % 10 == 0:
                print(f"Iteration: {epoch + 1} ; Error: {se:.4f} ; Alpha: {current_alpha:.6f}")
        return training_process

    def sgd(self, alpha):
        for i, j, x in self.samples:
            prediction = self.get_x(i, j)
            e = x - prediction

            # Update biases with momentum
            self.b_u[i] += alpha * (2 * e - self.beta * self.b_u[i])
            self.b_v[j] += alpha * (2 * e - self.beta * self.b_v[j])

            # Update factors with gradient clipping
            U_grad = 2 * e * self.V[j, :] - self.beta * self.U[i, :]
            self.U[i, :] += alpha * U_grad
            self.U[i, :] = np.clip(self.U[i, :], -10, 10)  # Prevent overflow

            V_grad = 2 * e * self.U[i, :] - self.beta * self.V[j, :]
            self.V[j, :] += alpha * V_grad
            self.V[j, :] = np.clip(self.V[j, :], -10, 10)

    # ... (keep the rest of the methods the same as before) ...
    def get_x(self, i, j):
        """
        Get the predicted x of sample i and feature j
        """
        prediction = self.b + self.b_u[i] + self.b_v[j] + self.U[i, :].dot(self.V[j, :].T)
        return prediction

    def square_error(self):
        """
        A function to compute the total square error
        """
        predicted = self.full_matrix()
        error = 0
        for i in range(self.num_samples):
            for j in range(self.num_features):
                if self.not_nan_index[i, j]:
                    error += pow(self.X[i, j] - predicted[i, j], 2)
        return error

    def full_matrix(self):
        """
        Computer the full matrix using the resultant biases, U and V
        """
        return self.b + self.b_u[:, np.newaxis] + self.b_v[np.newaxis, :] + self.U.dot(self.V.T)

    def replace_nan(self, X_hat):
        """
        Replace np.nan of X with the corresponding value of X_hat
        """
        X = np.copy(self.X)
        for i in range(self.num_samples):
            for j in range(self.num_features):
                if np.isnan(X[i, j]):
                    X[i, j] = X_hat[i, j]
        return X

def find_optimal_k(X, num_features, k_range=(1, 5), **kwargs):
    """
    Find optimal k value through cross-validation
    """
    best_k = k_range[0]
    best_error = float('inf')

    for k in range(k_range[0], k_range[1] + 1):
        print(f"\nTraining for k={k}...")
        model = MF(X.copy(), k, ** kwargs)
        process = model.train()
        final_error = process[-1][1]
        if final_error < best_error:
            best_error = final_error
            best_k = k
    print(f"\nBest k: {best_k} with error {best_error:.4f}")
    return best_k

if __name__ == "__main__":
    # Example usage
    X = np.array([[5, 3, np.nan, 1],
                  [4, np.nan, np.nan, 1],
                  [np.nan, 2, np.nan, 4],
                  [np.nan, np.nan, 3, 5]])
    k = find_optimal_k(X.copy(), num_features=4, k_range=(1, 5), alpha=0.05, beta=0.01, iterations=1000)
    mf = MF(X.copy(), k, alpha=0.05, beta=0.01, iterations=1000)
    mf.train()
    X_hat = mf.full_matrix()
    print("Completed Matrix:\n", X_hat)
    X_filled = mf.replace_nan(X_hat)
    print("Filled Matrix:\n", X_filled)
    print("Original Matrix:\n", X)
    print("Filled Original Matrix:\n", X_filled)
    print("Error:\n", np.sum(np.abs(X_filled - X)))
    print("Mean Absolute Error:\n", np.nanmean(np.abs(X_filled - X)))