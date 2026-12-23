from datetime import datetime


def stop_timestamp(value, reserve_seconds=15):
    if value is None:
        return None
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError("Stop time must include an explicit timezone")
    return parsed.timestamp() - reserve_seconds


class ValidationEarlyStopping:
    def __init__(self, patience=0, min_delta=0.0):
        if patience < 0 or min_delta < 0:
            raise ValueError("Invalid early stopping settings")
        self.patience = patience
        self.min_delta = min_delta
        self.best = float("inf")
        self.bad_epochs = 0

    def observe(self, score):
        if score < self.best - self.min_delta:
            self.best = score
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        return self.patience > 0 and self.bad_epochs >= self.patience

    def state_dict(self):
        return dict(
            best=self.best,
            bad_epochs=self.bad_epochs,
            patience=self.patience,
            min_delta=self.min_delta,
        )

    def load_state_dict(self, state):
        if (state["patience"], state["min_delta"]) != (self.patience, self.min_delta):
            raise ValueError("Early stopping settings changed")
        self.best = state["best"]
        self.bad_epochs = state["bad_epochs"]
