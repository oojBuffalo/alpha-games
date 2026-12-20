"""Anchored-Elo scaffolding (design doc §9, §12 M1.6 pins). Pure stdlib.

Bradley–Terry/logistic ratings on the standard 400-point scale, fit by
coordinate ascent over per-matchup aggregate scores (draws already counted
0.5), with the anchor agent pinned at exactly 0 (rung 1 in the frozen ladder)
and one virtual draw per unordered matchup so extreme small samples stay
finite. This is M1.6 scaffolding — M4's pre-registered protocol adopts it
(virtual draw included) for the §1 verdict.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

from core.eval_protocol import VIRTUAL_DRAW_GAMES, VIRTUAL_DRAW_SCORE
from core.runner import PairResult

# One matchup's aggregate: (agent_a, agent_b, score_a, n_games) with score_a
# the total points A took off B over n_games (win 1, draw 0.5, loss 0).
Match = tuple[str, str, float, int]


def matches_from_pairs(name_a: str, name_b: str, pairs: Sequence[PairResult]) -> list[Match]:
    """Aggregate a ``play_pairs`` result into a single :data:`Match` entry.

    Args:
        name_a: Ladder name of agent A (the runner's ``factory_a`` side).
        name_b: Ladder name of agent B.
        pairs: The mirrored-pair results of the A-vs-B match.

    Returns:
        A one-element list, ready to concatenate into a ``fit_elo`` input.
    """
    return [(name_a, name_b, sum(p.score_a for p in pairs), 2 * len(pairs))]


def _expected_score(rating: float, opponents: list[tuple[float, float]]) -> float:
    """Evaluate the original ordered score for every bracket comparison."""
    # Multiply after the reciprocal. Dividing the game count directly can
    # round differently. Keep Python's sum and the original matchup order.
    return sum([n * (1.0 / (1.0 + 10.0 ** ((other - rating) / 400.0))) for other, n in opponents])


_BISECTIONS = 80
_ELO_SCALE = 400.0 / math.log(10.0)


def _predict_rating(
    current: float, actual: float, opponents: list[tuple[float, float]], lo: float, hi: float
) -> float:
    """Guess where the rounded expected score first reaches the target."""
    # A tie belongs on the high side. Aim half a spacing below actual,
    # using the smaller gap below a power of two. The guess is advisory.
    offset = (actual - math.nextafter(actual, -math.inf)) * 0.5
    for _ in range(5):
        residual = [-actual]
        slope = 0.0
        for other, games in opponents:
            # The faster exponential is only for the prediction. Every
            # decision about the bracket uses _expected_score.
            p = 1.0 / (1.0 + math.exp((other - current) / _ELO_SCALE))
            points = games * p
            residual.append(points)
            slope += points * (1.0 - p)
        if not slope:
            break
        # Include the target in the sum to retain small differences on
        # interpreters with compensated summation.
        step = -(sum(residual) + offset) * _ELO_SCALE / slope
        candidate = current + step
        if not lo < candidate < hi:
            break
        current = candidate
        if abs(step) < 1e-6:
            break
    return current


def _coordinate_rating(
    current: float, actual: float, opponents: list[tuple[float, float]]
) -> float:
    """Find the same final midpoint as 80 bisections of the original bracket."""
    lo, hi = current - 800.0, current + 800.0
    guess = _predict_rating(current, actual, opponents, lo, hi)

    # The predictor is usually a few representable floats from the score
    # crossing. Walk toward it, doubling the distance on each miss. Keep
    # only a bracket verified on BOTH sides by the original comparison.
    found = False
    if abs(current) <= 8192 and 0.25 <= abs(guess) <= 8192 and lo < guess < hi:
        below = _expected_score(guess, opponents) < actual
        step = math.ulp(guess) if below else -math.ulp(guess)
        for _ in range(10):
            other = guess + step
            if not lo < other < hi:
                break
            if (_expected_score(other, opponents) < actual) != below:
                lo, hi = (guess, other) if below else (other, guess)
                found = True
                break
            guess = other
            step *= 2.0

    # Inside these bounds both bisections must reach the same adjacent
    # floats before iteration 80 (docs/bench/elo-reporting.md). Near zero
    # the original can run out of iterations first. Keep its whole path
    # there, on a missed prediction, and when the bracket needs expansion.
    if not found:
        while _expected_score(lo, opponents) > actual:
            lo -= 800.0
        while _expected_score(hi, opponents) < actual:
            hi += 800.0

    for _ in range(_BISECTIONS):
        mid = (lo + hi) / 2.0
        if mid == lo or mid == hi:
            # Either update gives the same midpoint from here on.
            break
        if _expected_score(mid, opponents) < actual:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def fit_elo(
    matches: Iterable[Match],
    anchor: str,
    tol: float = 1e-9,
    max_iter: int = 10_000,
    initial_ratings: dict[str, float] | None = None,
) -> dict[str, float]:
    """Fit anchored Bradley–Terry Elo ratings from matchup aggregates.

    Coordinate ascent: each agent's rating is moved (by bisection) to the value
    equating its total expected score with its total actual score, holding the
    others fixed; the anchor never moves from 0. One virtual draw per unordered
    matchup is added before fitting (§12 M1.6 pin).

    Args:
        matches: Matchup aggregates; the matchup graph must connect every agent
            to the anchor.
        anchor: Agent name pinned at Elo 0 (the ladder's rung 1).
        tol: Convergence threshold on the largest single-rating move.
        max_iter: Hard cap on ascent sweeps.
        initial_ratings: Optional starting ratings, keyed by agent name.
            ``None`` (the default) reproduces the historical zero-start path
            bit-for-bit (equivalent to passing ``dict.fromkeys(agents, 0.0)``
            explicitly): every agent, anchor included, starts the ascent at
            0.0. When given, coordinate ascent instead starts from these
            values for every agent present in both ``initial_ratings`` and
            the matchup graph (each bisection bracket already re-centers on
            the *current* rating every sweep, so a different starting point
            never changes which fixed point the ascent converges to — the
            anchored, virtual-draw-regularized optimum is unique). An agent
            in the matchup graph but absent from ``initial_ratings`` simply
            starts at 0.0, same as the zero-start default; a key in
            ``initial_ratings`` naming an agent outside the matchup graph is
            silently ignored (nothing in the fit refers to it). ``anchor``'s
            starting value is always forced to 0.0 regardless of what (if
            anything) ``initial_ratings`` supplies for it, since the anchor
            never moves during ascent and must return pinned at 0.0.

    Returns:
        Dict of agent name to Elo rating, with ``result[anchor] == 0.0``.

    Raises:
        ValueError: If any matchup has ``n_games <= 0``; if ``anchor`` appears
            in no matchup; if some agent is not connected to the anchor
            through the matchup graph; or if ``initial_ratings`` contains a
            non-finite or non-numeric value for some *non-anchor* agent in
            the matchup graph, or a starting magnitude above 10,000 Elo
            (bounded so bracket expansion remains numerically safe and fast)
            -- a value keyed on ``anchor`` itself is never
            validated, since it is always discarded in favor of 0.0.
    """
    # Fold in the virtual draw and collapse duplicate matchups.
    totals: dict[tuple[str, str], tuple[float, int]] = {}
    for a, b, score_a, n_games in matches:
        if n_games <= 0:
            raise ValueError(
                f"matchup {(a, b)} has n_games={n_games}; a zero-game matchup "
                "would fit to a fake tie via the lone virtual draw"
            )
        key, score, n = (
            ((a, b), score_a, n_games) if a <= b else ((b, a), n_games - score_a, n_games)
        )
        prev_score, prev_n = totals.get(key, (0.0, 0))
        totals[key] = (prev_score + score, prev_n + n)
    totals = {k: (s + VIRTUAL_DRAW_SCORE, n + VIRTUAL_DRAW_GAMES) for k, (s, n) in totals.items()}

    agents = sorted({name for pair in totals for name in pair})
    if anchor not in agents:
        raise ValueError(f"anchor {anchor!r} appears in no matchup")

    # opponents[i] = list of (j, score_i_vs_j, n_games_ij)
    opponents: dict[str, list[tuple[str, float, int]]] = {name: [] for name in agents}
    for (a, b), (score_a, n) in totals.items():
        opponents[a].append((b, score_a, n))
        opponents[b].append((a, n - score_a, n))

    _assert_connected(opponents, anchor)

    ratings = dict.fromkeys(agents, 0.0)
    if initial_ratings is not None:
        for name, value in initial_ratings.items():
            if name not in ratings or name == anchor:
                # Either outside the matchup graph (nothing to warm-start) or the
                # anchor itself -- forced to 0.0 below regardless of what's supplied,
                # so an invalid anchor value is ignored rather than validated.
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"initial_ratings[{name!r}] must be a finite float, got {value!r}")
            if abs(value) > 10_000:
                raise ValueError(f"initial_ratings[{name!r}] magnitude must be at most 10,000 Elo")
            if not math.isfinite(value):
                raise ValueError(f"initial_ratings[{name!r}] must be finite, got {value!r}")
            ratings[name] = float(value)
        ratings[anchor] = 0.0  # the anchor is always pinned at 0, warm start or cold

    # Aggregate counts as integers, then do the conversion that each
    # multiplication by a probability would otherwise repeat. Resolve
    # ratings at each update so earlier moves in this sweep are visible.
    coordinates = []
    for name in agents:
        if name != anchor:
            rows = opponents[name]
            actual = sum(score for _, score, _ in rows)
            coordinates.append((name, actual, [(j, float(n)) for j, _, n in rows]))

    for _ in range(max_iter):
        biggest_move = 0.0
        for name, actual, terms in coordinates:
            fixed = [(ratings[j], n) for j, n in terms]
            new_r = _coordinate_rating(ratings[name], actual, fixed)
            biggest_move = max(biggest_move, abs(new_r - ratings[name]))
            ratings[name] = new_r
        if biggest_move < tol:
            break
    return ratings


def _assert_connected(opponents: dict[str, list[tuple[str, float, int]]], anchor: str) -> None:
    """Raise ``ValueError`` unless every agent reaches the anchor via matchups."""
    reached = {anchor}
    frontier = [anchor]
    while frontier:
        cur = frontier.pop()
        for other, _, _ in opponents[cur]:
            if other not in reached:
                reached.add(other)
                frontier.append(other)
    missing = opponents.keys() - reached
    if missing:
        raise ValueError(f"agents not connected to the anchor: {sorted(missing)}")
