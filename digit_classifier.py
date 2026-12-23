import os

import numpy as np
import pandas as pd
import yaml
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(BASE_DIR, "config.yaml")


def load_config(path=CONFIG_PATH):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def load_metadata():
    df = pd.read_csv(os.path.join(BASE_DIR, "dataL", "dataset.csv"), dtype={"label": str})
    symbols = ["J", "N", "9", "I", "W", "X", "8", "E", "3", "O"]

    unknown = set(df["label"]) - set(symbols)
    assert not unknown, f"Labels not in symbols: {unknown}"

    categories = pd.Categorical(df["label"], categories=symbols)
    one_hot = pd.get_dummies(categories, dtype=np.float32)
    df["class"] = list(one_hot.to_numpy())
    return df


class ImageDataset:
    def __init__(self, df):
        self.paths = df["path"].values
        self.labels = df["label"].values
        self.classes = df["class"].values

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        image_path = os.path.join(BASE_DIR, self.paths[index])
        pixels = np.concatenate(np.array(Image.open(image_path).convert("L")))
        pixels = 1 - pixels / 255.0
        one_hot_label = self.classes[index]

        return pixels, one_hot_label


def stratified_split(dataset, train_fraction=0.8, seed=42):
    rng = np.random.default_rng(seed)
    train_indices, test_indices = [], []

    for label in np.unique(dataset.labels):
        class_indices = np.flatnonzero(dataset.labels == label)
        rng.shuffle(class_indices)
        cutoff = int(round(len(class_indices) * train_fraction))
        train_indices.extend(class_indices[:cutoff])
        test_indices.extend(class_indices[cutoff:])

    def build_subset(indices):
        indices = rng.permutation(indices)
        return ImageDataset(pd.DataFrame({
            "path": dataset.paths[indices],
            "label": dataset.labels[indices],
            "class": dataset.classes[indices],
        }))

    return build_subset(train_indices), build_subset(test_indices)


def dataset_to_arrays(dataset):
    samples = [dataset[i] for i in range(len(dataset))]
    features = np.stack([s[0] for s in samples]).astype(np.float64)
    targets = np.stack([s[1] for s in samples]).astype(np.float64)
    assert features.shape[1] == 784, (
        f"expected 784 pixels, got {features.shape[1]} (is every image 28x28?)"
    )
    return features, targets


class DenseLayer:
    def __init__(self, n_inputs, n_outputs, rng):
        self.weights = rng.standard_normal((n_outputs, n_inputs))
        self.bias = np.zeros((n_outputs, 1))
        self.grad_weights = np.zeros_like(self.weights)
        self.grad_bias = np.zeros_like(self.bias)
        self.cached_input = None

    def forward(self, inputs):
        self.cached_input = inputs
        return self.weights @ inputs + self.bias

    def backward(self, grad_output):
        batch_size = grad_output.shape[1]
        self.grad_weights = grad_output @ self.cached_input.T / batch_size
        self.grad_bias = grad_output.sum(axis=1, keepdims=True) / batch_size
        return self.weights.T @ grad_output

    def step(self, learning_rate):
        self.weights -= learning_rate * self.grad_weights
        self.bias -= learning_rate * self.grad_bias


class SigmoidActivation:
    def __init__(self):
        self.output = None

    def forward(self, z):
        self.output = 1 / (1 + np.exp(-np.clip(z, -500, 500)))
        return self.output

    def backward(self, grad_output):
        return grad_output * self.output * (1 - self.output)


class SoftmaxActivation:
    def __init__(self):
        self.output = None

    def forward(self, z):
        exps = np.exp(z - z.max(axis=0, keepdims=True))
        self.output = exps / exps.sum(axis=0, keepdims=True)
        return self.output

    def backward(self, grad_output):
        weighted_sum = (grad_output * self.output).sum(axis=0, keepdims=True)
        return self.output * (grad_output - weighted_sum)


def cross_entropy_loss(probs, targets):
    per_sample_loss = -np.sum(targets * np.log(probs + 1e-12), axis=0)
    return per_sample_loss.mean()


def cross_entropy_grad(probs, targets):
    return -targets / (probs + 1e-12)


class NeuralNet:
    def __init__(self, hidden_size=64, seed=42):
        rng = np.random.default_rng(seed)
        self.hidden_layer = DenseLayer(784, hidden_size, rng)
        self.activation = SigmoidActivation()
        self.output_layer = DenseLayer(hidden_size, 10, rng)
        self.softmax = SoftmaxActivation()

    def forward(self, inputs):
        hidden = self.activation.forward(self.hidden_layer.forward(inputs))
        return self.softmax.forward(self.output_layer.forward(hidden))

    def backward(self, probs, targets):
        grad = cross_entropy_grad(probs, targets)
        grad = self.softmax.backward(grad)
        grad = self.output_layer.backward(grad)
        grad = self.activation.backward(grad)
        self.hidden_layer.backward(grad)

    def step(self, learning_rate):
        self.output_layer.step(learning_rate)
        self.hidden_layer.step(learning_rate)

    def predict(self, inputs):
        return np.argmax(self.forward(inputs.T), axis=0)


def fit(net, x_train, y_train, epochs=300, learning_rate=0.1, seed=42, verbose=True):
    rng = np.random.default_rng(seed)
    n_samples = len(x_train)
    epoch_losses = []

    for epoch in range(epochs):
        running_loss = 0.0
        for idx in rng.permutation(n_samples):
            x = x_train[idx].reshape(-1, 1)
            t = y_train[idx].reshape(-1, 1)

            probs = net.forward(x)
            running_loss += cross_entropy_loss(probs, t)

            net.backward(probs, t)
            net.step(learning_rate)

        epoch_losses.append(running_loss / n_samples)
        if verbose and (epoch == 0 or (epoch + 1) % 10 == 0):
            print(f"epoch {epoch + 1:3d}/{epochs}  loss: {epoch_losses[-1]:.4f}")

    return epoch_losses


def evaluate(net, x_eval, y_eval):
    probs = net.forward(x_eval.T)
    loss = cross_entropy_loss(probs, y_eval.T)
    accuracy = np.mean(np.argmax(probs, axis=0) == np.argmax(y_eval, axis=1))
    return accuracy, loss


def main():
    config = load_config()
    hidden_size = config["hidden_size"]
    epochs = config["epochs"]
    learning_rate = config["learning_rate"]
    seed = config["seed"]

    train_set, test_set = stratified_split(ImageDataset(load_metadata()), seed=seed)
    x_train, y_train = dataset_to_arrays(train_set)
    x_test, y_test = dataset_to_arrays(test_set)
    print(f"train: {len(x_train)}, test: {len(x_test)}")

    net = NeuralNet(hidden_size=hidden_size, seed=seed)

    losses = fit(net, x_train, y_train, epochs=epochs, learning_rate=learning_rate, seed=seed)

    train_acc, _ = evaluate(net, x_train, y_train)
    test_acc, test_loss = evaluate(net, x_test, y_test)
    print(f"train accuracy: {train_acc * 100:.2f}%")
    print(f"test accuracy:  {test_acc * 100:.2f}%  (loss {test_loss:.4f})")

    return net, losses


if __name__ == "__main__":
    main()
