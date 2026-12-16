
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

class TrainingPlots:

    @staticmethod
    def plot_loss(loss_history, save_dir="plots"):
        Path(save_dir).mkdir(parents=True, exist_ok=True)

        plt.figure(figsize=(9, 4))
        plt.plot(loss_history)
        plt.xlabel("Epoch")
        plt.ylabel("Mean squared error (years squared)")
        plt.title("Training Loss")
        plt.grid(True)

        plt.savefig(
            Path(save_dir) / "training_loss.png",
            dpi=300,
            bbox_inches="tight"
        )
        plt.close()

    @staticmethod
    def plot_mae(mae_history, save_dir="plots"):
        Path(save_dir).mkdir(parents=True, exist_ok=True)

        plt.figure(figsize=(9, 4))
        plt.plot(np.array(mae_history))
        plt.xlabel("Epoch")
        plt.ylabel("Mean absolute error (years)")
        plt.title("Training MAE")
        plt.ylim(bottom=0)
        plt.grid(True)

        plt.savefig(
            Path(save_dir) / "training_mae.png",
            dpi=300,
            bbox_inches="tight"
        )
        plt.close()
