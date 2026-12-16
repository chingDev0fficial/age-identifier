from .backend import array_module

class ActivationFunction:

    # sigmoid hidden activation function
    @staticmethod
    def sigmoid(z):
        xp = array_module(z)
        return 1 / (1 + xp.exp(-z))

    # softmax output activation function
    @staticmethod
    def softmax(z):
        xp = array_module(z)
        exp_z = xp.exp(z - xp.max(z, axis=1, keepdims=True))
        return exp_z / xp.sum(exp_z, axis=1, keepdims=True)
