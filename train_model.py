"""Train, compare and save the SpamGuard AI model.

Usage:  python train_model.py
Creates: models/spam_model.pkl  and  models/metrics.json
"""

from src.pipeline import train_and_save

if __name__ == "__main__":
    train_and_save(verbose=True)