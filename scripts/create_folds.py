"""Assign accounts to five validation folds; keep all sessions of an account together."""

import csv
from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold


def create_folds(sessions, n_splits=5, seed=42):
    """Return {account_id: validation_fold} for a list of session dictionaries."""
    labels = [int(row["label"]) for row in sessions]
    accounts = [row["account_id"] for row in sessions]
    splitter = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=seed
    )
    account_folds = {}

    # Only labels and account groups determine the split; feature values are unused.
    for fold, (train_indices, val_indices) in enumerate(
        splitter.split(sessions, labels, groups=accounts)
    ):
        train_accounts = {accounts[i] for i in train_indices}
        val_accounts = {accounts[i] for i in val_indices}
        if train_accounts & val_accounts:
            raise ValueError("An account appears in both train and validation.")
        for account in val_accounts:
            account_folds[account] = fold

    if set(account_folds) != set(accounts):
        raise ValueError("Some accounts were not assigned a fold.")
    return account_folds


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    with (project_root / "sessions_train.csv").open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        sessions = list(csv.DictReader(handle))

    account_folds = create_folds(sessions)
    output_path = project_root / "data" / "splits" / "account_folds.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["account_id", "validation_fold"])
        writer.writerows(sorted(account_folds.items()))
    print("Saved data/splits/account_folds.csv")
