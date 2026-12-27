from src.model import evaluate_time_based_queue, generate_alert_data


def test_synthetic_alerts_are_reproducible_and_time_ordered():
    first = generate_alert_data(900, random_state=7)
    second = generate_alert_data(900, random_state=7)
    assert first.equals(second)
    assert first["event_time"].is_monotonic_increasing
    assert set(first["synthetic_fraud"].unique()) == {0, 1}


def test_queue_scores_only_later_holdout_and_obeys_review_capacity():
    data = generate_alert_data(1_200, random_state=42)
    queue, metrics = evaluate_time_based_queue(data, review_capacity=0.1)
    split_index = int(len(data) * 0.70)
    assert queue["event_time"].min() == data["event_time"].iloc[split_index]
    assert queue["selected_for_review"].sum() == metrics["alerts_reviewed"]
    assert queue["queue_rank"].is_monotonic_increasing
    assert 0 <= metrics["precision_at_capacity"] <= 1
    assert 0 <= metrics["recall_at_capacity"] <= 1
    assert 0 <= metrics["test_average_precision"] <= 1
