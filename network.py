import json

from neuron import ACTIVATIONS, LINEAR, LOSSES, MSE, SIGMOID, SOFTMAX, Neuron, one_hot, softmax


class Network:
    """Rete feed-forward unica: attivazione (anche per layer) e loss configurabili."""

    def __init__(self, architecture, n_input=2, activations=None, output_activation=None, loss=MSE):
        self.architecture = list(architecture)
        self.n_input = n_input

        # `activations` può essere una singola attivazione (broadcast a tutti i layer,
        # con output_activation che sostituisce quella dell'ultimo layer)
        # oppure una lista con un'attivazione per layer.
        if activations is None:
            activations = SIGMOID
        if isinstance(activations, (list, tuple)):
            if output_activation is not None:
                raise ValueError("output_activation si usa solo passando un'unica attivazione")
            self.activations = list(activations)
        else:
            self.activations = [activations] * len(self.architecture)
            if output_activation is not None:
                self.activations[-1] = output_activation

        if len(self.activations) != len(self.architecture):
            raise ValueError("activations deve avere un elemento per layer")

        self.loss = loss

        self.layers = []
        inputs = n_input
        for n, act in zip(self.architecture, self.activations):
            # il softmax è calcolato sull'intero layer: i neuroni producono logits (lineari)
            layer_act = LINEAR if act is SOFTMAX else act
            self.layers.append([Neuron(inputs, activation=layer_act) for _ in range(n)])
            inputs = n

    def forward(self, inputs):
        outputs = inputs
        for layer, act in zip(self.layers, self.activations):
            outputs = [neuron.forward(outputs) for neuron in layer]
            if act is SOFTMAX:
                outputs = softmax(outputs)
        return outputs[0] if len(outputs) == 1 else outputs

    def train_step_network(self, inputs, targets, learning_rate):
        grads, _, loss_value = self._backprop(inputs, targets)
        for layer in self.layers:
            for neuron in layer:
                g = grads[neuron]
                for k, x in enumerate(neuron.last_input):
                    neuron.weights[k] -= learning_rate * g * x
                neuron.bias -= learning_rate * g
        return loss_value

    def _backprop(self, inputs, targets):
        """Backpropagation: ritorna (gradiente per neurone, outputs, valore della loss)."""
        outputs = self.forward(inputs)
        last = len(self.layers) - 1
        grads = {}

        if self.activations[last] is SOFTMAX:
            # softmax + cross-entropy: il gradiente sull'output è (probabilità - target)
            if isinstance(targets, int):
                targets = one_hot(targets, len(self.layers[last]))
            loss_value = self.loss.f(outputs, targets)
            for j, neuron in enumerate(self.layers[last]):
                grads[neuron] = outputs[j] - targets[j]
        else:
            preds = outputs if isinstance(outputs, (list, tuple)) else [outputs]
            targs = targets if isinstance(targets, (list, tuple)) else [targets]
            loss_value = sum(self.loss.f(p, t) for p, t in zip(preds, targs))
            for neuron, p, t in zip(self.layers[last], preds, targs):
                grads[neuron] = self.loss.df(p, t) * self.activations[last].df(p)

        for i in reversed(range(last)):
            next_layer = self.layers[i + 1]
            for idx_c, neuron_c in enumerate(self.layers[i]):
                err = sum(grads[ns] * ns.weights[idx_c] for ns in next_layer)
                grads[neuron_c] = err * self.activations[i].df(neuron_c.last_output)

        return grads, outputs, loss_value

    # --- salvataggio / caricamento pesi ---

    def to_dict(self):
        return {
            "architecture": self.architecture,
            "n_input": self.n_input,
            "activations": [act.name for act in self.activations],
            "loss": self.loss.name,
            "layers": [
                [{"weights": neuron.weights, "bias": neuron.bias} for neuron in layer]
                for layer in self.layers
            ],
        }

    def save(self, path):
        with open(path, "w") as file:
            json.dump(self.to_dict(), file, indent=2)

    def _apply_state(self, data):
        for layer, states in zip(self.layers, data["layers"]):
            for neuron, state in zip(layer, states):
                neuron.weights = list(state["weights"])
                neuron.bias = state["bias"]

    @classmethod
    def from_dict(cls, data):
        net = cls(
            data["architecture"],
            n_input=data["n_input"],
            activations=[ACTIVATIONS[a] for a in data["activations"]],
            loss=LOSSES[data["loss"]],
        )
        net._apply_state(data)
        return net

    @classmethod
    def load(cls, path):
        with open(path, "r") as file:
            return cls.from_dict(json.load(file))
