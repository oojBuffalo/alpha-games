"""Compare coordinate updates with the original 80-step Elo bisection."""

import math
import random

import pytest

from core import elo


def _reference(current, actual, opponents):
    def expected_at(rating):
        return sum(n * (1.0 / (1.0 + 10.0 ** (-(rating - r) / 400.0))) for r, n in opponents)

    lo, hi = current - 800.0, current + 800.0
    while expected_at(lo) > actual:
        lo -= 800.0
    while expected_at(hi) < actual:
        hi += 800.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if expected_at(mid) < actual:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def test_coordinate_matches_all_bisections_including_draws_and_expanded_brackets():
    rng = random.Random(4096)
    # Includes a tie at the lower endpoint, a tie at the midpoint and a
    # saturated initial prediction. Retain the last bit even close to zero.
    for current in (0.0, -800.0, 800.0, -10_000.0, 10_000.0):
        for score in (0.5, 24.5, 48.5):
            args = current, score, [(0.0, 49)]
            assert elo._coordinate_rating(*args).hex() == _reference(*args).hex()

    for _ in range(200):
        opponents = [
            (rng.uniform(-400, 1800), rng.randrange(2, 100)) for _ in range(rng.randrange(1, 16))
        ]
        total = sum(n for _, n in opponents)
        args = rng.uniform(-1200, 2000), rng.randrange(1, 2 * total) / 2.0, opponents
        assert elo._coordinate_rating(*args).hex() == _reference(*args).hex()


@pytest.mark.parametrize("guess", [-700.0, 700.0])
def test_wrong_prediction_never_selects_a_different_rating(monkeypatch, guess):
    monkeypatch.setattr(elo, "_predict_rating", lambda *args: guess)
    args = 50.0, 23.0, [(220.0, 49), (-90.0, 13)]
    assert elo._coordinate_rating(*args).hex() == _reference(*args).hex()


def test_fit_preserves_the_complete_ascent_with_duplicate_and_reversed_matchups(monkeypatch):
    matches = [
        ("b", "a", 1.5, 2),
        ("b", "c", 19.0, 24),
        ("a", "b", 0.0, 8),
        ("c", "a", 1.0, 2),
        ("b", "c", 4.0, 4),
        ("d", "a", 0.0, 48),
    ]
    for start in (None, {"a": 32.0, "c": -450.0, "b": 1250.0}):
        for sweeps in (1, 5, 10_000):
            ratings = elo.fit_elo(matches, "a", max_iter=sweeps, initial_ratings=start)
            with monkeypatch.context() as patch:
                patch.setattr(elo, "_coordinate_rating", _reference)
                expected = elo.fit_elo(matches, "a", max_iter=sweeps, initial_ratings=start)
            assert {k: v.hex() for k, v in ratings.items()} == {
                k: v.hex() for k, v in expected.items()
            }


class _CountingList(list):
    """Count sweeps through an opponent list, including the prediction."""

    passes = 0

    def __iter__(self):
        self.passes += 1
        return super().__iter__()


@pytest.mark.parametrize("rating", [-1.25, -0.5, 0.5, 1.25])
def test_small_verified_crossing_avoids_the_full_bracket(rating):
    opponents = [(rating, 49)]
    expected = _reference(0.0, 24.5, opponents)
    measured = _CountingList(opponents)
    observed = elo._coordinate_rating(0.0, 24.5, measured)
    assert observed.hex() == expected.hex()
    assert measured.passes < 30


@pytest.mark.parametrize("distance", [-1024, -512, -128, 128, 512, 1024])
def test_distant_prediction_is_checked_on_both_sides(monkeypatch, distance):
    args = 110.0, 33.5, [(200.0, 49)]
    reference = _reference(*args)
    guess = reference + distance * math.ulp(reference)
    monkeypatch.setattr(elo, "_predict_rating", lambda *args: guess)
    measured = _CountingList(args[2])
    assert elo._coordinate_rating(args[0], args[1], measured).hex() == reference.hex()
    # Within the ten-probe walk the solver can avoid the original bracket.
    # A farther prediction still has to reproduce all the original bits.
    if abs(distance) <= 512:
        assert measured.passes <= 20


def test_predictor_preserves_ordered_rounding_on_a_wide_ladder():
    # Each unanchored fixed opponent sees all 90 checkpoint forms in the full fit.
    rng = random.Random(271828)
    for count in (4, 8, 33, 90):
        opponents = [(rng.uniform(-400, 1800), 49) for _ in range(count)]
        for current in (0.0, -300.0, 800.0):
            for score in (0.5, 2.0, 128.0, 24.5 * count, 49.0 * count - 0.5):
                args = current, score, opponents
                assert elo._coordinate_rating(*args).hex() == _reference(*args).hex()


def test_verified_prediction_saves_expected_score_calls():
    opponents = _CountingList([(0.0, 49)])
    expected = _reference(100.0, 30.5, list(opponents))
    opponents.passes = 0
    assert elo._coordinate_rating(100.0, 30.5, opponents).hex() == expected.hex()
    assert 0 < opponents.passes < 40


def test_crossing_at_limits_and_power_of_two_boundaries():
    # Near zero the 80th midpoint can differ from the adjacent-float limit.
    # Exercise both sides of the shortcut's range and the spacing change at
    # a power of two, including cases where the initial bracket must grow.
    for base in (0.0, 1e-22, 0.125, 0.25, 0.5, 1.0, 2.0, 128.0, 8192.0, 10_000.0):
        for target in (base, math.nextafter(base, -math.inf), math.nextafter(base, math.inf)):
            for sign in (-1, 1):
                opponents = [(sign * target, 49)]
                for offset in (0.0, -800.0, 800.0, -1200.0, 1200.0):
                    args = sign * target + offset, 24.5, opponents
                    assert elo._coordinate_rating(*args).hex() == _reference(*args).hex()


@pytest.mark.parametrize("direction", (-1, 1))
def test_verified_adjacent_scores_need_only_two_comparisons(monkeypatch, direction):
    args = 110.0, 33.5, [(200.0, 49)]
    expected = _reference(*args)
    probed = []
    original = elo._expected_score

    def record(rating, opponents):
        probed.append(rating)
        return original(rating, opponents)

    # Start on either of the two floats bounding the true score crossing.
    lower = upper = expected
    if original(expected, args[2]) < args[1]:
        upper = math.nextafter(expected, math.inf)
    else:
        lower = math.nextafter(expected, -math.inf)
    guess = lower if direction < 0 else upper
    monkeypatch.setattr(elo, "_predict_rating", lambda *args: guess)
    monkeypatch.setattr(elo, "_expected_score", record)
    assert elo._coordinate_rating(*args).hex() == expected.hex()
    assert sorted(probed) == [lower, upper]


def test_game_weight_is_prepared_after_combining_both_directions_and_the_draw(monkeypatch):
    # Rounding after the first extra game would lose it. Once the virtual
    # draw is included the final count is exactly representable again.
    games = 2**53
    matches = [("a", "b", games / 2, games), ("b", "a", 0.0, 1)]
    seen = []
    update = elo._coordinate_rating

    def capture(current, actual, opponents):
        seen.append(opponents)
        return update(current, actual, opponents)

    monkeypatch.setattr(elo, "_coordinate_rating", capture)
    elo.fit_elo(matches, "a", max_iter=2, tol=0.0)
    assert seen == [[(0.0, games + 2)]] * 2
    assert all(isinstance(row[0][1], float) for row in seen)


@pytest.mark.parametrize("games", [1, 49, 2**53 - 1, 2**53, 2**53 + 1, 2**53 + 3])
def test_prepared_weight_matches_integer_multiplication_at_the_score_boundary(games):
    for rating in (-800.0, -0.0, 0.0, 0.25, 350.0, 8192.0):
        for other in (
            rating,
            -rating,
            math.nextafter(rating, -math.inf),
            math.nextafter(rating, math.inf),
        ):
            expected = games * (1.0 / (1.0 + 10.0 ** (-(rating - other) / 400.0)))
            result = elo._expected_score(rating, [(other, float(games))])
            assert result.hex() == expected.hex()
