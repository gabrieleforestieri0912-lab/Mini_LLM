import math
import random


def sigmoid(z):
    return 1 / (1 + math.e**(-z))


def der_sigmoid(output):
    # derivata espressa rispetto all'output già attivato
    return output * (1 - output)


def linear(z):
    return z


def der_linear(output):
    return 1.0


def softmax(logits):
    m = max(logits)
    esp = [math.exp(x - m) for x in logits]
    tot = sum(esp)
    return [e / tot for e in esp]


def mse(prediction, target):
    return (prediction - target) ** 2


def der_mse(prediction, target):
    return 2 * (prediction - target)


def cross_entropy(probs, targets):
    return -sum(t * math.log(p + 1e-12) for p, t in zip(probs, targets))


def one_hot(idx, size):
    return [1.0 if i == idx else 0.0 for i in range(size)]


class Activation:
    """Funzione di attivazione con la sua derivata (df lavora sull'output già attivato)."""

    def __init__(self, name, f, df):
        self.name = name
        self.f = f
        self.df = df

    def __repr__(self):
        return self.name


SIGMOID = Activation("sigmoid", sigmoid, der_sigmoid)
LINEAR = Activation("linear", linear, der_linear)
SOFTMAX = Activation("softmax", softmax, None)  # derivata gestita dalla rete (softmax + cross-entropy)

ACTIVATIONS = {a.name: a for a in (SIGMOID, LINEAR, SOFTMAX)}


class Loss:
    """Funzione di loss con la sua derivata (df lavora su prediction e target)."""

    def __init__(self, name, f, df):
        self.name = name
        self.f = f
        self.df = df

    def __repr__(self):
        return self.name


MSE = Loss("mse", mse, der_mse)
CROSS_ENTROPY = Loss("cross_entropy", cross_entropy, None)  # usata con softmax, gradiente = prob - target

LOSSES = {l.name: l for l in (MSE, CROSS_ENTROPY)}


def gradient(prediction, target):
    return der_mse(prediction, target) * der_sigmoid(prediction)


class Neuron:
    def __init__(self, n_input, activation=SIGMOID, dataset=None):
        self.bias = random.uniform(-1, 1)
        self.weights = [random.random() for _ in range(n_input)]
        self.datas = dataset
        self.activation = activation
        self.last_input = None
        self.last_output = None

    def forward(self, inputs):
        self.last_input = inputs
        z = sum(inp * wei for inp, wei in zip(inputs, self.weights)) + self.bias
        self.last_output = self.activation.f(z)
        return self.last_output

    def train_step(self, inputs, target, learning_rate):
        prediction = self.forward(inputs)
        grad = gradient(prediction, target)
        for n in range(len(self.weights)):
            self.weights[n] -= learning_rate * grad * inputs[n]
        self.bias -= learning_rate * grad
        return mse(prediction, target)

    def __str__(self):
        return f"Bias: {self.bias}\nWeights: {self.weights}\nDatas: {self.datas}"
