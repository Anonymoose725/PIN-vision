from pathlib import Path
import matplotlib.pyplot as plt

def plot_history(history, title="Training Curves", save_dir="figs", filename=None):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(epochs, history["train_loss"], label="Train loss")
    ax1.plot(epochs, history["val_loss"], label="Val loss")
    ax1.axhline(2.3026, color="gray", linestyle="--", linewidth=1, label="Random (ln 10)")
    ax1.set_title(f"{title} — Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(epochs, history["digit_acc"], label="Digit acc (%)")
    ax2.plot(epochs, history["exact_pin"], label="Exact PIN (%)")
    ax2.plot(epochs, history["top10_pin"], label="Top-10 PIN (%)")
    ax2.axhline(10.0, color="gray", linestyle="--", linewidth=1, label="Random digit (10%)")
    ax2.set_title(f"{title} — Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()

    if save_dir is not None:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        fname = filename or f"{title.lower().replace(' ', '_')}.png"
        out_path = out_dir / fname
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"Saved plot to {out_path}")

    plt.show()
