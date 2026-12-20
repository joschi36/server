"""Guess the artist quiz type: name every artist credited on the playing track."""

from __future__ import annotations

import asyncio
import secrets
import unicodedata
from bisect import bisect_left
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from music_assistant_models.errors import InvalidDataError

from music_assistant.providers.music_quiz.artist_credits import build_artist_credits
from music_assistant.providers.music_quiz.errors import TRANSLATION_OWNER
from music_assistant.providers.music_quiz.models import (
    DEFAULT_TRIVIA_LANGUAGE,
    ArtistCredit,
    MultiArtistRoundState,
    MusicQuizAnswerType,
    MusicQuizDifficulty,
    MusicQuizRound,
    TimelineBonusMode,
    TitleRevealHintSpeed,
    TitleRevealTypoTolerance,
)
from music_assistant.providers.music_quiz.quiz_types.base import QuizType

if TYPE_CHECKING:
    from music_assistant_models.media_items import Track

    from music_assistant.helpers.json import SerializableType
    from music_assistant.mass import MusicAssistant
    from music_assistant.providers.music_quiz.models import (
        MusicQuizConfig,
        MusicQuizGame,
    )

MIN_ARTIST_QUERY_LENGTH = 2
MAX_ARTIST_SUGGESTIONS = 10


class GuessTheArtistQuizType(QuizType):
    """Quiz type where players name all the artists credited on the playing track."""

    answer_type = MusicQuizAnswerType.MULTI_ARTIST
    prefetch_lyrics = True

    def __init__(self, mass: MusicAssistant, config: MusicQuizConfig) -> None:
        """
        Initialize the quiz type for a single game.

        :param mass: MusicAssistant instance.
        :param config: Config of the game this quiz type generates rounds for.
        """
        super().__init__(mass, config)
        # immutable per game: built once in initialize(), never mutated afterwards
        # and left empty while suggestions are disabled
        self._artist_index: list[_ArtistIndexEntry] = []
        self._artist_index_keys: list[str] = []

    @classmethod
    def normalize_config(cls, config: MusicQuizConfig) -> MusicQuizConfig:
        """
        Remove configuration fields that do not apply to guess-the-artist.

        :param config: Raw typed game configuration.
        :return: Configuration to persist for this quiz type.
        """
        return replace(
            config,
            difficulty=MusicQuizDifficulty.NORMAL.value,
            use_ai_distractors=False,
            language=DEFAULT_TRIVIA_LANGUAGE,
            play_reveal_audio=True,
            artist_bonus_mode=TimelineBonusMode.OFF,
            title_bonus_mode=TimelineBonusMode.OFF,
            hint_speed=TitleRevealHintSpeed.NORMAL,
            typo_tolerance=TitleRevealTypoTolerance.NORMAL,
        )

    @classmethod
    def validate_config(cls, config: MusicQuizConfig) -> None:
        """
        Validate guess-the-artist configuration.

        :param config: Configuration to validate.
        """
        super().validate_config(config)
        if not isinstance(config.artist_suggestions, bool):
            raise InvalidDataError("Artist suggestions must be a boolean")
        if not config.source_uris:
            raise InvalidDataError(
                "At least one source URI is required",
                translation_key="music_quiz_source_required",
                translation_owner=TRANSLATION_OWNER,
            )

    @classmethod
    def serialize_game_config(cls, game: MusicQuizGame) -> dict[str, SerializableType]:
        """
        Serialize guess-the-artist game configuration.

        :param game: Game whose configuration should be serialized.
        """
        return {
            **super().serialize_game_config(game),
            "artist_suggestions": game.config.artist_suggestions,
        }

    async def initialize(self) -> None:
        """Load the source pool and the artist suggestion index for this game."""
        await super().initialize()
        pool = await self._get_source_track_pool()
        if not self.config.artist_suggestions:
            return
        self._artist_index = await self._build_artist_index(pool)
        self._artist_index_keys = [entry.name_key for entry in self._artist_index]

    def suggest_artists(self, query: str, selected: list[str]) -> list[dict[str, str]]:
        """
        Return the artist suggestions matching the text typed so far.

        :param query: Text typed by the player.
        :param selected: Artist names the player already locked in, never suggested again.
        :return: At most 10 alphabetically ordered game-local suggestion entries.
        """
        if not self._artist_index:
            return []
        query_key = _normalize_artist_name(query)
        if len(query_key) < MIN_ARTIST_QUERY_LENGTH:
            return []
        excluded = {_normalize_artist_name(name) for name in selected}
        suggestions: list[dict[str, str]] = []
        for entry in self._artist_index[bisect_left(self._artist_index_keys, query_key) :]:
            if not entry.name_key.startswith(query_key):
                break
            if entry.name_key in excluded:
                continue
            suggestions.append({"key": entry.key, "name": entry.name})
            if len(suggestions) >= MAX_ARTIST_SUGGESTIONS:
                break
        return suggestions

    async def prepare_round(
        self, round_index: int, previous_rounds: list[MusicQuizRound]
    ) -> MusicQuizRound:
        """
        Prepare a guess-the-artist round from the configured sources.

        :param round_index: Index of the round to prepare.
        :param previous_rounds: Rounds already prepared in earlier iterations.
        :raises InvalidDataError: If no unused source track with answerable credits remains.
        :return: The prepared (not yet started) round.
        """
        used_track_uris = {
            previous_round.track_uri
            for previous_round in previous_rounds
            if previous_round.track_uri
        }
        track, track_credits = await self._get_next_source_track(used_track_uris)
        assert track.uri is not None  # guaranteed by _get_next_source_track
        return MusicQuizRound(
            round_index=round_index,
            track_uri=track.uri,
            # naming the artists is the task, so the round is labelled with the song only
            answer_label=track.name,
            answer_state=MultiArtistRoundState(credits=track_credits),
            image_url=await self.mass.metadata.get_image_url_for_item(track),
            duration=track.duration,
        )

    async def _get_next_source_track(
        self, used_track_uris: set[str]
    ) -> tuple[Track, list[ArtistCredit]]:
        """Return a random unused source track that carries answerable artist credits."""
        pool = await self._get_source_track_pool()
        available: list[Track] = []
        track_credits_by_uri: dict[str, list[ArtistCredit]] = {}
        for uri, track in pool.items():
            if uri in used_track_uris:
                continue
            # a track without answerable credits cannot become a round, so it is
            # skipped like a rejected track and counts against the pool
            track_credits = build_artist_credits(track)
            if track_credits:
                available.append(track)
                track_credits_by_uri[uri] = track_credits
        if not available:
            raise InvalidDataError(
                "No unused source tracks are available",
                translation_key="music_quiz_no_unused_source_tracks",
                translation_owner=TRANSLATION_OWNER,
            )
        track = secrets.choice(self._recency_candidates(available))
        assert track.uri is not None  # pool entries are keyed by their URI
        return track, track_credits_by_uri[track.uri]

    async def _build_artist_index(self, pool: dict[str, Track]) -> list[_ArtistIndexEntry]:
        """Build the sorted, immutable artist suggestion index of this game."""
        names_by_key: dict[str, str] = {}
        for track in pool.values():
            # the pool is a listing that can grow large, so yield to the loop each round
            await asyncio.sleep(0)
            for credit in build_artist_credits(track):
                name_key = _normalize_artist_name(credit.label)
                if name_key:
                    names_by_key.setdefault(name_key, credit.label)
        # ordered by the normalized name, then by the original display name
        return [
            _ArtistIndexEntry(key=secrets.token_urlsafe(8), name=name, name_key=name_key)
            for name_key, name in sorted(names_by_key.items())
        ]


def _normalize_artist_name(name: str) -> str:
    """Return the case- and diacritic-insensitive comparison key of an artist name."""
    decomposed = unicodedata.normalize("NFD", name.strip().casefold())
    return "".join(char for char in decomposed if not unicodedata.combining(char))


@dataclass(frozen=True)
class _ArtistIndexEntry:
    """One artist name in a game's immutable suggestion index."""

    # opaque game-local id, unrelated to any provider item id
    key: str
    name: str
    name_key: str
