"""Tests for the Music Quiz multi-artist answer strategy."""

from __future__ import annotations

import pytest
from music_assistant_models.errors import InvalidDataError

from music_assistant.providers.music_quiz.answer_types import get_answer_type
from music_assistant.providers.music_quiz.answer_types.base import QuizAnswerOutcome
from music_assistant.providers.music_quiz.answer_types.multi_artist import (
    MAX_ARTIST_ENTRY_LENGTH,
    MultiArtistAnswerType,
    MultiArtistSubmission,
    artist_points,
)
from music_assistant.providers.music_quiz.errors import (
    MusicQuizAlreadyAnsweredError,
    MusicQuizInvalidAnswerError,
    MusicQuizWrongPhaseError,
)
from music_assistant.providers.music_quiz.game import (
    add_player,
    all_active_players_complete,
    reveal_round,
    submit_answer,
)
from music_assistant.providers.music_quiz.models import (
    ArtistCredit,
    MultiArtistAnswer,
    MultiArtistRoundState,
    MusicQuizAnswerType,
    MusicQuizConfig,
    MusicQuizGame,
    MusicQuizPhase,
    MusicQuizPlayer,
    MusicQuizRound,
    QuizRoundAnswerState,
)
from music_assistant.providers.music_quiz.stats import round_fastest

ANSWER_TYPE = MultiArtistAnswerType()
ROUND_TOKEN = "round-token"


def _credits() -> list[ArtistCredit]:
    """Return the credits a test round is answered against."""
    return [
        ArtistCredit(label="Daft Punk", aliases=["Punk, Daft"]),
        ArtistCredit(label="Kanye West", aliases=["West, Kanye"]),
    ]


def _state(round_token: str = ROUND_TOKEN) -> MultiArtistRoundState:
    """Return multi-artist round state with a known token."""
    return MultiArtistRoundState(credits=_credits(), round_token=round_token)


def _player(player_id: str, name: str) -> MusicQuizPlayer:
    """Return a test player."""
    return MusicQuizPlayer(player_id=player_id, name=name, joined_at=1, active_from_round=0)


def _game() -> MusicQuizGame:
    """Return a test game with one active multi-artist round."""
    return MusicQuizGame(
        config=MusicQuizConfig(),
        quiz_type="guess_the_artist",
        answer_type=MusicQuizAnswerType.MULTI_ARTIST,
        phase=MusicQuizPhase.ANSWERING,
        current_round_index=0,
        rounds=[
            MusicQuizRound(
                round_index=0,
                track_uri="library://track/1",
                answer_label="Daft Punk, Kanye West - Stronger",
                answer_state=_state(),
            )
        ],
    )


def _submit(
    entries: list[str],
    *,
    action: str = "submit",
    round_token: str = ROUND_TOKEN,
) -> MultiArtistSubmission:
    """Return a multi-artist submission for the test round."""
    return MultiArtistSubmission(round_token=round_token, action=action, artist_entries=entries)


def _reveal_ranked_game() -> MusicQuizGame:
    """Return a revealed game whose players matched between zero and all credits."""
    game = _game()
    for player_id in ("wrong", "partial", "full", "skip", "timeout"):
        add_player(game, _player(player_id, player_id.title()))
    submit_answer(game, "wrong", _submit(["Justice"]), 10, ANSWER_TYPE)
    submit_answer(game, "partial", _submit(["Daft Punk"]), 11, ANSWER_TYPE)
    submit_answer(game, "full", _submit(["Daft Punk", "Kanye West"]), 12, ANSWER_TYPE)
    submit_answer(game, "skip", _submit([], action="skip"), 13, ANSWER_TYPE)
    reveal_round(game, ANSWER_TYPE)
    return game


def test_artist_points() -> None:
    """Scale a rank score by the matched fraction of a round's credits."""
    assert [
        artist_points(1000, m, n)
        for n, m in [(1, 1), (2, 0), (2, 1), (2, 2), (3, 1), (3, 2), (3, 3), (4, 1), (4, 4)]
    ] == [1000, 0, 750, 1000, 667, 833, 1000, 625, 1000]
    assert artist_points(500, 1, 4) == 312  # 312.5, ties to even
    assert artist_points(667, 2, 3) == 556


def test_multi_artist_strategy_is_registered() -> None:
    """Register the multi-artist strategy under its answer type."""
    assert ANSWER_TYPE.answer_type is MusicQuizAnswerType.MULTI_ARTIST
    assert get_answer_type("multi_artist") is MultiArtistAnswerType


def test_new_round_states_generate_unique_tokens() -> None:
    """Give every round state its own submission token."""
    first = MultiArtistRoundState(credits=_credits())
    second = MultiArtistRoundState(credits=_credits())

    assert first.round_token
    assert second.round_token
    assert first.round_token != second.round_token


def test_game_config_has_no_multi_artist_options() -> None:
    """The multi-artist strategy adds no per-game configuration."""
    assert ANSWER_TYPE.serialize_game_config(_game()) == {}


def test_parse_submission_returns_typed_request() -> None:
    """Parse the strict wire payload into a typed multi-artist submission."""
    submission = ANSWER_TYPE.parse_submission(
        {
            "answer_type": "multi_artist",
            "action": "submit",
            "round_token": ROUND_TOKEN,
            "artist_entries": [" Daft Punk ", "Kanye West"],
        }
    )

    assert submission == MultiArtistSubmission(
        round_token=ROUND_TOKEN,
        action="submit",
        artist_entries=["Daft Punk", "Kanye West"],
    )
    skip = ANSWER_TYPE.parse_submission(
        {
            "answer_type": "multi_artist",
            "action": "skip",
            "round_token": ROUND_TOKEN,
            "artist_entries": [],
        }
    )
    assert skip == MultiArtistSubmission(
        round_token=ROUND_TOKEN,
        action="skip",
        artist_entries=[],
    )


@pytest.mark.parametrize(
    "payload",
    [
        {"answer_type": "multi_artist", "action": "submit", "artist_entries": ["Daft Punk"]},
        {"answer_type": "multi_artist", "round_token": ROUND_TOKEN, "artist_entries": []},
        {
            "answer_type": "multi_artist",
            "action": "skip",
            "round_token": ROUND_TOKEN,
            "artist_entries": [],
            "extra": True,
        },
        {"answer_type": "timeline", "action": "skip", "round_token": "t", "artist_entries": []},
        {"answer_type": 1, "action": "skip", "round_token": "t", "artist_entries": []},
        {
            "answer_type": "multi_artist",
            "action": "guess",
            "round_token": "t",
            "artist_entries": [],
        },
        {"answer_type": "multi_artist", "action": 1, "round_token": "t", "artist_entries": []},
        {"answer_type": "multi_artist", "action": "skip", "round_token": "", "artist_entries": []},
        {"answer_type": "multi_artist", "action": "skip", "round_token": 1, "artist_entries": []},
        {
            "answer_type": "multi_artist",
            "action": "submit",
            "round_token": "t",
            "artist_entries": "Daft Punk",
        },
        {
            "answer_type": "multi_artist",
            "action": "submit",
            "round_token": "t",
            "artist_entries": ["Daft Punk", 1],
        },
        {
            "answer_type": "multi_artist",
            "action": "submit",
            "round_token": "t",
            "artist_entries": [1],
        },
        {
            "answer_type": "multi_artist",
            "action": "submit",
            "round_token": "t",
            "artist_entries": [" "],
        },
        {
            "answer_type": "multi_artist",
            "action": "submit",
            "round_token": "t",
            "artist_entries": ["x" * (MAX_ARTIST_ENTRY_LENGTH + 1)],
        },
        {
            "answer_type": "multi_artist",
            "action": "submit",
            "round_token": "t",
            "artist_entries": [],
        },
        {
            "answer_type": "multi_artist",
            "action": "skip",
            "round_token": "t",
            "artist_entries": ["Daft Punk"],
        },
    ],
)
def test_invalid_submission(payload: dict[str, object]) -> None:
    """Reject malformed, mismatched and oversized submissions without echoing them."""
    with pytest.raises(MusicQuizInvalidAnswerError):
        ANSWER_TYPE.parse_submission(payload)


def test_submit_once() -> None:
    """Lock a player's first answer and reject any changed retry."""
    game = _game()
    add_player(game, _player("p1", "Alice"))
    state = _answer_state(game.rounds[0])

    submit_answer(game, "p1", _submit(["Daft Punk", "daft punk"]), 10, ANSWER_TYPE)

    answer = state.answers["p1"]
    assert answer.artist_entries == ["Daft Punk"]
    assert answer.skipped is False
    assert answer.answered_at == 10
    assert answer.matched_artists == []
    assert ANSWER_TYPE.is_player_complete(state, "p1") is True
    with pytest.raises(MusicQuizAlreadyAnsweredError, match="already answered"):
        submit_answer(game, "p1", _submit(["Kanye West"]), 11, ANSWER_TYPE)
    assert state.answers["p1"].artist_entries == ["Daft Punk"]


def test_submit_rejects_stale_round_token() -> None:
    """Reject submissions that do not carry the current round's token."""
    game = _game()
    add_player(game, _player("p1", "Alice"))

    with pytest.raises(MusicQuizInvalidAnswerError, match="Round token"):
        submit_answer(game, "p1", _submit(["Daft Punk"], round_token="stale"), 10, ANSWER_TYPE)

    assert _answer_state(game.rounds[0]).answers == {}


def test_submit_rejects_more_entries_than_credits() -> None:
    """Reject raw entry lists longer than the round's credit count, before matching."""
    game = _game()
    add_player(game, _player("p1", "Alice"))

    for entries in (
        ["Daft Punk", "Kanye West", "Justice"],
        # a raw list longer than N is rejected even when duplicates collapse within it
        ["Daft Punk", "daft punk", "Kanye West"],
    ):
        with pytest.raises(MusicQuizInvalidAnswerError, match="exceed"):
            submit_answer(game, "p1", _submit(entries), 10, ANSWER_TYPE)

    assert _answer_state(game.rounds[0]).answers == {}


def test_skip_completes() -> None:
    """Skip locks an empty answer and completes the player like a locked choice."""
    game = _game()
    add_player(game, _player("p1", "Alice"))
    add_player(game, _player("p2", "Bob"))
    state = _answer_state(game.rounds[0])

    submit_answer(game, "p1", _submit([], action="skip"), 10, ANSWER_TYPE)

    answer = state.answers["p1"]
    assert answer.artist_entries == []
    assert answer.skipped is True
    assert answer.answered_at == 10
    assert ANSWER_TYPE.is_player_complete(state, "p1") is True
    assert ANSWER_TYPE.serialize_personal_player(state, "p1", revealed=False) == {
        "answer": {"artist_entries": [], "skipped": True, "answered_at": 10}
    }
    assert all_active_players_complete(game, ANSWER_TYPE) is False

    submit_answer(game, "p2", _submit([], action="skip"), 11, ANSWER_TYPE)

    assert all_active_players_complete(game, ANSWER_TYPE) is True


def test_rank_before_multiplier() -> None:
    """Score the answering rank before scaling it by the matched-credit fraction."""
    game = _reveal_ranked_game()
    answers = _answer_state(game.rounds[0]).answers

    assert [game.players[p].score for p in ("wrong", "partial", "full", "skip", "timeout")] == [
        0,
        750,
        500,
        0,
        0,
    ]
    assert answers["partial"].matched_artists == ["Daft Punk"]
    assert answers["full"].matched_artists == ["Daft Punk", "Kanye West"]
    assert answers["wrong"].matched_artists == []
    assert answers["skip"].matched_artists == []
    assert game.rounds[0].ended_at == 13


def test_outcomes() -> None:
    """Count a partial match as correct and time every lock within the answer window."""
    game = _reveal_ranked_game()
    state = _answer_state(game.rounds[0])

    outcomes = ANSWER_TYPE.answer_outcomes(state, 5.0, 25.0)

    assert outcomes["partial"].correct is True
    assert outcomes["wrong"].correct is False
    assert outcomes == {
        "wrong": QuizAnswerOutcome(correct=False, seconds=5.0, seconds_to_spare=15.0),
        "partial": QuizAnswerOutcome(correct=True, seconds=6.0, seconds_to_spare=14.0),
        "full": QuizAnswerOutcome(correct=True, seconds=7.0, seconds_to_spare=13.0),
        "skip": QuizAnswerOutcome(correct=False, seconds=8.0, seconds_to_spare=12.0),
    }
    assert "timeout" not in outcomes
    assert round_fastest(list(game.players.values()), outcomes) == {
        "name": "Partial",
        "seconds": 6.0,
    }


def test_tied_locks_preserve_insertion_order_in_scoring() -> None:
    """Break answered_at ties by the order the locks arrived."""
    game = _game()
    add_player(game, _player("p1", "Alice"))
    add_player(game, _player("p2", "Bob"))
    submit_answer(game, "p2", _submit(["Daft Punk"]), 10, ANSWER_TYPE)
    submit_answer(game, "p1", _submit(["Daft Punk"]), 10, ANSWER_TYPE)

    reveal_round(game, ANSWER_TYPE)

    assert game.players["p2"].score == 750
    assert game.players["p1"].score == 375


def test_all_zero_round_reveals_and_shared_guard_blocks_repeat() -> None:
    """Reveal a round nobody matched and refuse a second reveal through the shared guard."""
    game = _game()
    add_player(game, _player("wrong", "Wrong"))
    add_player(game, _player("skip", "Skip"))
    submit_answer(game, "wrong", _submit(["Justice"]), 10, ANSWER_TYPE)
    submit_answer(game, "skip", _submit([], action="skip"), 11, ANSWER_TYPE)

    reveal_round(game, ANSWER_TYPE)

    assert game.players["wrong"].score == 0
    assert game.players["skip"].score == 0
    assert game.rounds[0].ended_at == 11
    with pytest.raises(MusicQuizWrongPhaseError, match="answering phase"):
        reveal_round(game, ANSWER_TYPE)


def test_reveal_without_answers_returns_no_timestamp() -> None:
    """Fall back to the round start when nobody locked an answer."""
    game = _game()
    game.rounds[0].started_at = 5

    reveal_round(game, ANSWER_TYPE)

    assert game.rounds[0].ended_at == 5


def test_round_serialization_hides_labels_until_reveal() -> None:
    """Expose the artist count and token while answering, the labels only at reveal."""
    state = _state()

    hidden = ANSWER_TYPE.serialize_round(state, revealed=False)

    assert hidden == {"artist_count": 2, "round_token": ROUND_TOKEN}
    assert "artist_labels" not in hidden
    assert ANSWER_TYPE.serialize_round(state, revealed=True)["artist_labels"] == [
        "Daft Punk",
        "Kanye West",
    ]


def test_player_serialization_separates_public_and_personal_state() -> None:
    """Keep locked entries private until reveal, then show match results only."""
    state = _state()
    state.answers["p1"] = MultiArtistAnswer(
        player_id="p1",
        artist_entries=["Daft Punk"],
        skipped=False,
        answered_at=12,
    )

    assert ANSWER_TYPE.serialize_public_player(state, "p1", revealed=False) == {"answered": True}
    assert ANSWER_TYPE.serialize_personal_player(state, "p1", revealed=False) == {
        "answer": {"artist_entries": ["Daft Punk"], "skipped": False, "answered_at": 12}
    }
    assert ANSWER_TYPE.serialize_personal_player(state, "p2", revealed=False) == {}
    assert ANSWER_TYPE.serialize_public_player(state, "p2", revealed=False) == {"answered": False}

    answer = state.answers["p1"]
    answer.matched_artists = ["Daft Punk"]
    answer.points = 750

    assert ANSWER_TYPE.serialize_public_player(state, "p1", revealed=True) == {
        "answered": True,
        "last_answer": {
            "matched_artists": ["Daft Punk"],
            "matched_count": 1,
            "correct": True,
            "points": 750,
        },
    }
    assert ANSWER_TYPE.serialize_personal_player(state, "p1", revealed=True) == {
        "answer": {
            "artist_entries": ["Daft Punk"],
            "skipped": False,
            "answered_at": 12,
            "matched_artists": ["Daft Punk"],
            "matched_count": 1,
            "correct": True,
            "points": 750,
        }
    }


def test_host_serialization_preserves_full_flat_answer_state() -> None:
    """Serialize full multi-artist state for the host round payload."""
    state = _state()
    state.answers["p1"] = MultiArtistAnswer(
        player_id="p1",
        artist_entries=["Daft Punk"],
        skipped=False,
        answered_at=12,
        matched_artists=["Daft Punk"],
        points=750,
    )

    assert ANSWER_TYPE.serialize_host_round(state) == {
        "credits": [
            {"label": "Daft Punk", "aliases": ["Punk, Daft"]},
            {"label": "Kanye West", "aliases": ["West, Kanye"]},
        ],
        "answers": {
            "p1": {
                "player_id": "p1",
                "artist_entries": ["Daft Punk"],
                "skipped": False,
                "answered_at": 12,
                "matched_artists": ["Daft Punk"],
                "points": 750,
            }
        },
    }


def test_remove_player_discards_multi_artist_answer() -> None:
    """Remove all multi-artist state owned by a departed player."""
    state = _state()
    state.answers["p1"] = MultiArtistAnswer(
        player_id="p1",
        artist_entries=["Daft Punk"],
        skipped=False,
        answered_at=12,
    )

    ANSWER_TYPE.remove_player(state, "p1")
    ANSWER_TYPE.remove_player(state, "missing")

    assert state.answers == {}


def test_validate_round_rejects_empty_credits() -> None:
    """Reject a round that cannot be answered against any credit."""
    game = _game()
    empty_state = MultiArtistRoundState(credits=[], round_token=ROUND_TOKEN)

    with pytest.raises(InvalidDataError, match="at least one artist credit"):
        ANSWER_TYPE.validate_round(game, empty_state)


def test_strategy_rejects_matching_discriminator_on_wrong_state_class() -> None:
    """Reject state whose discriminator matches but concrete model does not."""
    state = QuizRoundAnswerState(answer_type=MusicQuizAnswerType.MULTI_ARTIST)

    with pytest.raises(InvalidDataError, match="does not match"):
        ANSWER_TYPE.serialize_round(state, revealed=False)


def _answer_state(game_round: MusicQuizRound) -> MultiArtistRoundState:
    """Return multi-artist state from a test round."""
    assert isinstance(game_round.answer_state, MultiArtistRoundState)
    return game_round.answer_state
