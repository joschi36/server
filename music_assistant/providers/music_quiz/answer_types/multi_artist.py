"""Multi-artist answer strategy for Music Quiz."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import ClassVar

from music_assistant_models.errors import InvalidDataError

from music_assistant.helpers.json import SerializableType
from music_assistant.providers.music_quiz.answer_types.base import (
    QuizAnswerOutcome,
    QuizAnswerSubmission,
    QuizAnswerType,
)
from music_assistant.providers.music_quiz.artist_credits import match_artist_credits
from music_assistant.providers.music_quiz.errors import (
    MusicQuizAlreadyAnsweredError,
    MusicQuizInvalidAnswerError,
)
from music_assistant.providers.music_quiz.matching import normalize_guess
from music_assistant.providers.music_quiz.models import (
    MultiArtistAnswer,
    MultiArtistRoundState,
    MusicQuizAnswerType,
    MusicQuizGame,
    MusicQuizPlayer,
    QuizRoundAnswerState,
)
from music_assistant.providers.music_quiz.scoring import calculate_linear_scores

# upper bound of one submitted artist entry, in Unicode code points
MAX_ARTIST_ENTRY_LENGTH = 200


def artist_points(base: int, matched: int, total: int) -> int:
    """
    Scale a player's rank score by how many of the round's credits they matched.

    A player who matched nothing scores nothing, and matching every credit
    restores the full rank score; the single rounding happens on the final
    product.

    :param base: Rank score of the player's answering speed.
    :param matched: Distinct credits the player matched.
    :param total: Credits the round is answered against.
    """
    if matched <= 0 or total <= 0:
        return 0
    return round(base * (total + matched) / (2 * total))


@dataclass(frozen=True, slots=True)
class MultiArtistSubmission(QuizAnswerSubmission):
    """A validated multi-artist submission."""

    answer_type: ClassVar[MusicQuizAnswerType] = MusicQuizAnswerType.MULTI_ARTIST
    round_token: str
    action: str
    artist_entries: list[str]


class MultiArtistAnswerType(QuizAnswerType):
    """Guess-the-artist answer strategy locking one answer per player per round."""

    answer_type = MusicQuizAnswerType.MULTI_ARTIST

    def parse_submission(self, payload: Mapping[str, object]) -> QuizAnswerSubmission:
        """
        Parse a multi-artist submission.

        :param payload: Raw JSON object submitted by a player.
        :return: A validated multi-artist submission.
        """
        expected_keys = {"answer_type", "round_token", "action", "artist_entries"}
        if payload.keys() != expected_keys:
            raise MusicQuizInvalidAnswerError(
                "Multi-artist submissions require answer_type, round_token, action "
                "and artist_entries"
            )
        answer_type = payload["answer_type"]
        if not isinstance(answer_type, str) or answer_type != self.answer_type:
            raise MusicQuizInvalidAnswerError("Answer type must be multi_artist")
        round_token = payload["round_token"]
        if not isinstance(round_token, str) or not round_token.strip():
            raise MusicQuizInvalidAnswerError("Round token must be a non-empty string")
        action = payload["action"]
        if not isinstance(action, str) or action not in ("submit", "skip"):
            raise MusicQuizInvalidAnswerError("Multi-artist action must be submit or skip")
        artist_entries = payload["artist_entries"]
        if not isinstance(artist_entries, list):
            raise MusicQuizInvalidAnswerError("Artist entries must be a list of strings")
        entries: list[str] = []
        for entry in artist_entries:
            if not isinstance(entry, str):
                raise MusicQuizInvalidAnswerError("Artist entries must be a list of strings")
            if len(entry) > MAX_ARTIST_ENTRY_LENGTH:
                raise MusicQuizInvalidAnswerError(
                    f"Artist entries cannot exceed {MAX_ARTIST_ENTRY_LENGTH} characters"
                )
            if not entry.strip():
                raise MusicQuizInvalidAnswerError("Artist entries cannot be blank")
            entries.append(entry.strip())
        if action == "skip" and entries:
            raise MusicQuizInvalidAnswerError("Skipping a round cannot submit artist entries")
        if action == "submit" and not entries:
            raise MusicQuizInvalidAnswerError("Artist submissions require at least one entry")
        return MultiArtistSubmission(round_token=round_token, action=action, artist_entries=entries)

    def validate_round(self, game: MusicQuizGame, state: QuizRoundAnswerState) -> None:
        """
        Validate a multi-artist round.

        :param game: Game the round belongs to.
        :param state: Prepared answer state to validate.
        """
        multi_artist_state = self._get_state(state)
        if not multi_artist_state.credits:
            raise InvalidDataError("Round requires at least one artist credit")

    def submit(
        self,
        game: MusicQuizGame,
        state: QuizRoundAnswerState,
        player: MusicQuizPlayer,
        submission: QuizAnswerSubmission,
        submitted_at: float,
    ) -> None:
        """
        Lock a player's first multi-artist answer or skip.

        :param game: Game receiving the submission.
        :param state: Current round answer state.
        :param player: Player submitting the answer.
        :param submission: Validated multi-artist submission.
        :param submitted_at: Server timestamp of the submission.
        """
        multi_artist_state = self._get_state(state)
        if not isinstance(submission, MultiArtistSubmission):
            raise MusicQuizInvalidAnswerError(
                "Submission does not match the multi-artist answer type"
            )
        if submission.round_token != multi_artist_state.round_token:
            raise MusicQuizInvalidAnswerError("Round token does not match the current round")
        if player.player_id in multi_artist_state.answers:
            raise MusicQuizAlreadyAnsweredError("Player already answered this round")
        if len(submission.artist_entries) > len(multi_artist_state.credits):
            raise MusicQuizInvalidAnswerError(
                "Artist entries cannot exceed the round's artist count"
            )
        entries = _collapse_entries(submission.artist_entries)
        multi_artist_state.answers[player.player_id] = MultiArtistAnswer(
            player_id=player.player_id,
            artist_entries=entries,
            skipped=submission.action == "skip",
            answered_at=submitted_at,
        )

    def remove_player(self, state: QuizRoundAnswerState, player_id: str) -> None:
        """
        Remove a player's multi-artist answer.

        :param state: Round answer state to mutate.
        :param player_id: Player whose answer should be removed.
        """
        multi_artist_state = self._get_state(state)
        multi_artist_state.answers.pop(player_id, None)

    def is_player_complete(self, state: QuizRoundAnswerState, player_id: str) -> bool:
        """
        Return whether a player locked an answer or skipped.

        :param state: Round answer state to inspect.
        :param player_id: Player to inspect.
        """
        multi_artist_state = self._get_state(state)
        return player_id in multi_artist_state.answers

    def is_round_complete(
        self,
        state: QuizRoundAnswerState,
        active_players: Collection[MusicQuizPlayer],
    ) -> bool:
        """
        Return whether every active player locked an answer or skipped.

        :param state: Round answer state to inspect.
        :param active_players: Players eligible for the round.
        """
        multi_artist_state = self._get_state(state)
        return bool(active_players) and all(
            player.player_id in multi_artist_state.answers for player in active_players
        )

    def reveal(self, game: MusicQuizGame, state: QuizRoundAnswerState) -> float | None:
        """
        Match locked answers and scale each player's rank score by their matches.

        :param game: Game being revealed.
        :param state: Round answer state being revealed.
        :return: Timestamp of the latest locked answer, if any.
        """
        multi_artist_state = self._get_state(state)
        total = len(multi_artist_state.credits)
        matched_answers = {
            answer.player_id: match_artist_credits(
                answer.artist_entries, multi_artist_state.credits
            )
            for answer in multi_artist_state.answers.values()
        }
        correct_answer_order = [
            answer.player_id
            for answer in sorted(
                (
                    answer
                    for answer in multi_artist_state.answers.values()
                    if matched_answers[answer.player_id]
                ),
                key=lambda item: item.answered_at,
            )
        ]
        rank_scores = calculate_linear_scores(correct_answer_order)
        for answer in multi_artist_state.answers.values():
            matched = matched_answers[answer.player_id]
            answer.matched_artists = matched
            answer.points = artist_points(rank_scores.get(answer.player_id, 0), len(matched), total)
            game.players[answer.player_id].score += answer.points
        return max(
            (answer.answered_at for answer in multi_artist_state.answers.values()),
            default=None,
        )

    def answer_outcomes(
        self,
        state: QuizRoundAnswerState,
        started_at: float,
        deadline: float,
    ) -> dict[str, QuizAnswerOutcome]:
        """
        Return whether each locked answer matched a credit and when it was locked.

        :param state: Answer state of a revealed round.
        :param started_at: Timestamp at which the round started.
        :param deadline: Timestamp at which the round stopped accepting answers.
        :return: Outcomes keyed by player_id.
        """
        multi_artist_state = self._get_state(state)
        return {
            player_id: QuizAnswerOutcome(
                correct=bool(answer.matched_artists),
                seconds=answer.answered_at - started_at,
                seconds_to_spare=deadline - answer.answered_at,
            )
            for player_id, answer in multi_artist_state.answers.items()
        }

    def serialize_game_config(self, game: MusicQuizGame) -> dict[str, SerializableType]:
        """
        Serialize multi-artist game configuration.

        :param game: Game whose configuration should be serialized.
        """
        return {}

    def serialize_host_round(self, state: QuizRoundAnswerState) -> dict[str, SerializableType]:
        """
        Serialize multi-artist state for the host's flat round payload.

        :param state: Round answer state to serialize.
        """
        multi_artist_state = self._get_state(state)
        return {
            "credits": [
                {"label": credit.label, "aliases": list(credit.aliases)}
                for credit in multi_artist_state.credits
            ],
            "answers": {
                player_id: {
                    "player_id": answer.player_id,
                    "artist_entries": list(answer.artist_entries),
                    "skipped": answer.skipped,
                    "answered_at": answer.answered_at,
                    "matched_artists": list(answer.matched_artists),
                    "points": answer.points,
                }
                for player_id, answer in multi_artist_state.answers.items()
            },
        }

    def serialize_round(
        self, state: QuizRoundAnswerState, *, revealed: bool
    ) -> dict[str, SerializableType]:
        """
        Serialize answer-specific round state.

        :param state: Round answer state to serialize.
        :param revealed: Whether protected answer data may be exposed.
        """
        multi_artist_state = self._get_state(state)
        serialized_state: dict[str, SerializableType] = {
            "artist_count": len(multi_artist_state.credits),
            "round_token": multi_artist_state.round_token,
        }
        if revealed:
            serialized_state["artist_labels"] = [
                credit.label for credit in multi_artist_state.credits
            ]
        return serialized_state

    def serialize_public_player(
        self,
        state: QuizRoundAnswerState | None,
        player_id: str,
        *,
        revealed: bool,
    ) -> dict[str, SerializableType]:
        """
        Serialize a player's public multi-artist progress.

        :param state: Current round answer state, if one exists.
        :param player_id: Player represented by the public entry.
        :param revealed: Whether protected answer data may be exposed.
        """
        if state is None:
            return {"answered": False}
        multi_artist_state = self._get_state(state)
        answer = multi_artist_state.answers.get(player_id)
        serialized_state: dict[str, SerializableType] = {"answered": answer is not None}
        if revealed and answer:
            serialized_state["last_answer"] = {
                "matched_artists": list(answer.matched_artists),
                "matched_count": len(answer.matched_artists),
                "correct": bool(answer.matched_artists),
                "points": answer.points,
            }
        return serialized_state

    def serialize_personal_player(
        self,
        state: QuizRoundAnswerState | None,
        player_id: str,
        *,
        revealed: bool,
    ) -> dict[str, SerializableType]:
        """
        Serialize a player's personal multi-artist answer.

        :param state: Current round answer state, if one exists.
        :param player_id: Player receiving the state.
        :param revealed: Whether protected answer data may be exposed.
        """
        if state is None:
            return {}
        multi_artist_state = self._get_state(state)
        answer = multi_artist_state.answers.get(player_id)
        if answer is None:
            return {}
        serialized_answer: dict[str, SerializableType] = {
            "artist_entries": list(answer.artist_entries),
            "skipped": answer.skipped,
            "answered_at": answer.answered_at,
        }
        if revealed:
            serialized_answer.update(
                matched_artists=list(answer.matched_artists),
                matched_count=len(answer.matched_artists),
                correct=bool(answer.matched_artists),
                points=answer.points,
            )
        return {"answer": serialized_answer}

    def _get_state(self, state: QuizRoundAnswerState) -> MultiArtistRoundState:
        """Return validated multi-artist round state."""
        if state.answer_type != self.answer_type or not isinstance(state, MultiArtistRoundState):
            raise InvalidDataError("Round state does not match the multi-artist answer type")
        return state


def _collapse_entries(entries: list[str]) -> list[str]:
    """Return stripped entries without normalized duplicates, keeping first occurrences."""
    collapsed: dict[str, str] = {}
    for entry in entries:
        collapsed.setdefault(_entry_key(entry), entry)
    return list(collapsed.values())


def _entry_key(entry: str) -> str:
    """Return the comparable key of one artist entry."""
    return normalize_guess(entry) or entry.casefold()
