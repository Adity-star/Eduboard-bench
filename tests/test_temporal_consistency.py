from eduboard_bench.evaluation.temporal_consistency import (
    calculate_longest_consecutive_run,
    calculate_temporal_consistency,
)


def test_longest_consecutive_run() -> None:
    assert calculate_longest_consecutive_run([]) == 0
    assert calculate_longest_consecutive_run([0]) == 1
    assert calculate_longest_consecutive_run([0, 1, 2]) == 3
    assert calculate_longest_consecutive_run([0, 2, 3, 4]) == 3
    assert calculate_longest_consecutive_run([0, 2, 4]) == 1


def test_stable_text_is_detected() -> None:
    frame_results = [
        {"recognized_text": "2x + 3 = 11"},
        {"recognized_text": "2x + 3 = 11"},
        {"recognized_text": "2x + 3 = 11"},
    ]

    result = calculate_temporal_consistency(
        frame_results=frame_results,
        expected_text=["2x + 3 = 11"],
        minimum_consecutive_frames=2,
    )

    assert result["overall_temporal_consistency"] == 1.0
    assert result["stable_text_count"] == 1
    assert result["text_items"][0]["is_stable"] is True


def test_unstable_text_is_detected() -> None:
    frame_results = [
        {"recognized_text": "2x + 3 = 11"},
        {"recognized_text": "something else"},
        {"recognized_text": "2x + 3 = 11"},
    ]

    result = calculate_temporal_consistency(
        frame_results=frame_results,
        expected_text=["2x + 3 = 11"],
        minimum_consecutive_frames=2,
    )

    assert result["overall_temporal_consistency"] == 0.0
    assert result["stable_text_count"] == 0
    assert result["text_items"][0]["is_stable"] is False


def test_text_that_never_appears() -> None:
    frame_results = [
        {"recognized_text": "unrelated text"},
        {"recognized_text": "more unrelated text"},
    ]

    result = calculate_temporal_consistency(
        frame_results=frame_results,
        expected_text=["x = 4"],
        minimum_consecutive_frames=2,
    )

    assert result["overall_temporal_consistency"] == 0.0
    assert result["stable_text_count"] == 0
    assert result["text_items"][0]["appearance_frame_indexes"] == []