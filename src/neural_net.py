"""Part 4: a small PyTorch neural network trained on the PCA components."""
import copy
import random

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from . import config


class TumorClassifier(nn.Module):
    """PCA components -> Linear(n_inputs, n_hidden) -> ReLU -> Linear(n_hidden, 1).

    The output is a logit (log-odds of malignant). Use predict_proba for probabilities.
    """

    def __init__(self, n_inputs, n_hidden=config.N_HIDDEN):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(n_inputs, n_hidden),  # hidden layer
            nn.ReLU(),
            nn.Linear(n_hidden, 1),         # output layer: 1 neuron
        )

    def forward(self, x):
        return self.network(x).squeeze(1)


def set_seed(seed=config.SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def to_tensor(X):
    return torch.tensor(X, dtype=torch.float32)


@torch.no_grad()
def predict_proba(model, X):
    """Probability of malignant for each row of X."""
    model.eval()
    return torch.sigmoid(model(to_tensor(X))).numpy()


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def validation_split(X_train, y_train, val_size=config.VAL_SIZE, seed=config.SEED):
    """Set aside part of the training data for validation. Returns X_tr, X_val, y_tr, y_val."""
    y_train = np.asarray(y_train)
    return train_test_split(X_train, y_train, test_size=val_size, random_state=seed, stratify=y_train)


def train_network(
    X_train,
    y_train,
    X_val,
    y_val,
    n_hidden=config.N_HIDDEN,
    learning_rate=config.LEARNING_RATE,
    weight_decay=config.WEIGHT_DECAY,
    batch_size=config.BATCH_SIZE,
    max_epochs=config.MAX_EPOCHS,
    patience=config.PATIENCE,
    seed=config.SEED,
    verbose=True,
):
    """Train with Adam, mini-batches and early stopping on the validation loss.

    If the validation loss does not improve for `patience` epochs, training stops and
    the weights from the best epoch are restored.

    Returns (model, history DataFrame, best_epoch).
    """
    set_seed(seed)
    model = TumorClassifier(n_inputs=X_train.shape[1], n_hidden=n_hidden)

    train_loader = DataLoader(
        TensorDataset(to_tensor(X_train), to_tensor(y_train)),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    history = []
    best_val_loss = np.inf
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(X_batch), y_batch)
            loss.backward()
            optimizer.step()

        train_proba = predict_proba(model, X_train)
        val_proba = predict_proba(model, X_val)
        history.append({
            "epoch": epoch,
            "train_loss": log_loss(y_train, train_proba),
            "val_loss": log_loss(y_val, val_proba),
            "train_accuracy": accuracy_score(y_train, train_proba >= 0.5),
            "val_accuracy": accuracy_score(y_val, val_proba >= 0.5),
        })

        if history[-1]["val_loss"] < best_val_loss - 1e-4:
            best_val_loss = history[-1]["val_loss"]
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
        elif epoch - best_epoch >= patience:
            if verbose:
                print(f"Early stopping at epoch {epoch}.")
            break

    model.load_state_dict(best_state)
    history = pd.DataFrame(history)

    if verbose:
        print("Best epoch:", best_epoch)
        print("Validation loss at best epoch:", round(best_val_loss, 4))
        print("Validation accuracy at best epoch:", round(history.loc[best_epoch - 1, "val_accuracy"], 3))

    return model, history, best_epoch
