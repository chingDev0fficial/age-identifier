from .backend import array_module

class LossFunction:

    @staticmethod
    def cross_entropy(y_pred, y_true, eps: float = 1e-12):
        xp = array_module(y_pred)
        # Number of training samples
        m = len(y_true)

        # Probability assigned to the correct class
        correct_probs = y_pred[xp.arange(m), y_true]

        # Calculate categorical cross-entropy loss
        return -xp.mean(xp.log(xp.clip(correct_probs, eps, 1.0)))
