import numpy as np

METRICS = ("MSE", "CI", "Rm2")


def _as_array(values) -> np.ndarray:
    if hasattr(values, "detach"):
        values = values.detach().cpu().double().numpy()
    return np.asarray(values, dtype=np.float64).reshape(-1)


def _validate_inputs(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    targets = _as_array(y_true)
    predictions = _as_array(y_pred)
    if targets.size != predictions.size:
        raise ValueError("Targets and predictions must have the same length")
    if targets.size == 0:
        raise ValueError("Targets and predictions cannot be empty")
    if not np.isfinite(targets).all() or not np.isfinite(predictions).all():
        raise ValueError("Targets and predictions must be finite")
    return targets, predictions


def mse(y_true, y_pred) -> float:
    targets, predictions = _validate_inputs(y_true, y_pred)
    return float(np.mean((targets - predictions) ** 2))


class _FenwickTree:
    def __init__(self, size: int) -> None:
        self.size = size
        self.counts = [0] * (size + 1)

    def add(self, rank: int) -> None:
        while rank <= self.size:
            self.counts[rank] += 1
            rank += rank & -rank

    def count_through(self, rank: int) -> int:
        count = 0
        while rank > 0:
            count += self.counts[rank]
            rank -= rank & -rank
        return count


def concordance_index(y_true, y_pred) -> float:
    targets, predictions = _validate_inputs(y_true, y_pred)
    unique_predictions, ranks = np.unique(predictions, return_inverse=True)
    order = np.argsort(targets, kind="stable")
    sorted_targets = targets[order]
    sorted_ranks = ranks[order] + 1
    groups = np.flatnonzero(sorted_targets[1:] != sorted_targets[:-1]) + 1
    tree = _FenwickTree(unique_predictions.size)

    comparable = 0
    score_twice = 0
    start = 0
    for stop in (*groups, targets.size):
        group_ranks = sorted_ranks[start:stop]
        comparable += int(stop - start) * int(start)
        for rank in group_ranks:
            rank = int(rank)
            score_twice += tree.count_through(rank - 1) + tree.count_through(rank)
        for rank in group_ranks:
            tree.add(int(rank))
        start = stop

    return score_twice / (2 * comparable) if comparable else float("nan")


def rm2_score(y_true, y_pred) -> float:
    targets, predictions = _validate_inputs(y_true, y_pred)
    if np.all(targets == targets[0]) or np.all(predictions == predictions[0]):
        return float("nan")

    centered_targets = targets - targets.mean()
    centered_predictions = predictions - predictions.mean()
    target_ss = np.dot(centered_targets, centered_targets)
    prediction_ss = np.dot(centered_predictions, centered_predictions)
    origin_ss = np.dot(predictions, predictions)

    if target_ss == 0 or prediction_ss == 0 or origin_ss == 0:
        return float("nan")

    correlation = np.dot(centered_targets, centered_predictions) / np.sqrt(
        target_ss * prediction_ss
    )
    r2 = min(float(correlation ** 2), 1.0)

    slope = np.dot(targets, predictions) / origin_ss
    residuals = targets - slope * predictions
    r0_squared = 1.0 - np.dot(residuals, residuals) / target_ss
    return float(r2 * (1.0 - np.sqrt(abs(r2 - r0_squared))))


def compute_metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "MSE": mse(y_true, y_pred),
        "CI": concordance_index(y_true, y_pred),
        "Rm2": rm2_score(y_true, y_pred),
    }


def format_metrics(metrics: dict[str, float]) -> str:
    return " | ".join(f"{name}={metrics.get(name, float('nan')):.4f}" for name in METRICS)
