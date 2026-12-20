"""Tests for the guess-the-artist quiz type: round preparation and artist suggestions."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Collection, Iterator, Mapping
from contextlib import contextmanager
from typing import TYPE_CHECKING, NoReturn, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from music_assistant_models.enums import MediaType
from music_assistant_models.errors import InvalidDataError
from music_assistant_models.media_items import (
    ItemMapping,
    Playlist,
    ProviderMapping,
    Track,
)
from music_assistant_models.unique_list import UniqueList

from music_assistant.controllers.music.recency import RecencySnapshot
from music_assistant.providers.music_quiz.models import (
    DEFAULT_TRIVIA_LANGUAGE,
    MultiArtistRoundState,
    MusicQuizAnswerType,
    MusicQuizConfig,
    MusicQuizDifficulty,
    MusicQuizGame,
    TimelineBonusMode,
    TitleRevealHintSpeed,
    TitleRevealTypoTolerance,
)
from music_assistant.providers.music_quiz.quiz_types.guess_the_artist import (
    GuessTheArtistQuizType,
)

if TYPE_CHECKING:
    from music_assistant_models.media_items import Album, Artist, Genre, MediaItemType

PROVIDER = "prov"
SOURCE_URI = f"{PROVIDER}://playlist/playlist"
MULTI_ARTISTS = ["Daft Punk", "Kanye West", "The Weeknd", "Justice"]


def _track(item_id: str, name: str, artists: list[str]) -> Track:
    """Return a minimal Track with one mapping per given artist name."""
    return Track(
        item_id=item_id,
        provider=PROVIDER,
        name=name,
        duration=180,
        artists=UniqueList(
            [
                ItemMapping(
                    media_type=MediaType.ARTIST,
                    item_id=f"artist-{item_id}-{index}",
                    provider=PROVIDER,
                    name=artist,
                )
                for index, artist in enumerate(artists)
            ]
        ),
        provider_mappings={
            ProviderMapping(
                item_id=item_id,
                provider_domain=PROVIDER,
                provider_instance=PROVIDER,
            )
        },
    )


def _pool_tracks() -> list[Track]:
    """Return the shared source-pool fixture tracks in selection order."""
    return [
        _track("multi", "One More Time", MULTI_ARTISTS),
        _track("bjork", "Jóga", ["Björk"]),
        _track("bjorn", "Dansevals", ["Bjørn"]),
        *(_track(f"al{index:02d}", f"Song {index:02d}", [f"Al{index:02d}"]) for index in range(12)),
        # stays in the pool but is never selected: no answerable credits
        _track("no-credits", "Instrumental", []),
        # on a music source not shared with guests, never enters the pool
        _track("unavailable", "Unplayable", ["Hidden Artist"]),
    ]


def _expanded_track() -> Track:
    """Return a track added by similar-music expansion."""
    return _track("expanded", "Expanded Song", ["Expanded Artist"])


def _pool_dict(tracks: list[Track]) -> dict[str, Track]:
    """Return a source-track pool keyed by URI."""
    pool: dict[str, Track] = {}
    for track in tracks:
        assert track.uri is not None
        pool[track.uri] = track
    return pool


def _mass(sources: Mapping[str, object]) -> MagicMock:
    """Return a Music Assistant mock resolving the given source URIs."""
    mass = MagicMock()

    async def _get_item(
        *,
        media_type: MediaType,
        item_id: str,
        provider_instance_id_or_domain: str,
        allow_update_metadata: bool,
    ) -> object:
        assert allow_update_metadata is False
        return sources[f"{provider_instance_id_or_domain}://{media_type.value}/{item_id}"]

    mass.music.get_item = AsyncMock(side_effect=_get_item)
    mass.music.is_item_playable_for_user = MagicMock(return_value=True)
    mass.music.recency.snapshot = AsyncMock(return_value=RecencySnapshot(now=0))
    mass.metadata.get_image_url_for_item = AsyncMock(return_value=None)
    return mass


def _quiz(
    tracks: list[Track],
    *,
    expanded: list[Track] | None = None,
    unshared_ids: Collection[str] = (),
    artist_suggestions: bool = True,
) -> tuple[GuessTheArtistQuizType, MagicMock]:
    """Return a quiz type with source iteration and similar-music expansion stubbed."""
    playlist = Playlist(
        item_id="playlist",
        provider=PROVIDER,
        name="Playlist",
        provider_mappings=set(),
    )
    mass = _mass({SOURCE_URI: playlist})
    mass.music.is_item_playable_for_user = MagicMock(
        side_effect=lambda track, _user: track.item_id not in unshared_ids
    )
    config = MusicQuizConfig(
        source_uris=[SOURCE_URI],
        include_similar_music=True,
        artist_suggestions=artist_suggestions,
    )
    quiz = GuessTheArtistQuizType(mass, config)

    async def _iter_source_tracks(
        _media_item: Track | Playlist | Album | Artist | Genre,
    ) -> AsyncGenerator[Track]:
        for track in tracks:
            yield track

    async def _expand_source_track_pool(
        pool: dict[str, Track],
        _seeds: list[MediaItemType],
    ) -> None:
        for track in expanded or []:
            assert track.uri is not None
            pool.setdefault(track.uri, track)

    quiz._iter_source_tracks = _iter_source_tracks  # type: ignore[assignment]
    quiz._expand_source_track_pool = _expand_source_track_pool  # type: ignore[assignment]
    return quiz, mass


@contextmanager
def _deterministic_choice() -> Iterator[None]:
    """Patch track selection to always take the first candidate."""
    with patch(
        "music_assistant.providers.music_quiz.quiz_types.guess_the_artist.secrets.choice",
        side_effect=lambda candidates: candidates[0],
    ):
        yield


@pytest.mark.asyncio
async def test_source_pool() -> None:
    """Build the pool and the rounds from shared, credited and expanded tracks only."""
    tracks = _pool_tracks()
    multi, bjork, bjorn, *al_tracks, no_credits, unavailable = tracks
    expanded = _expanded_track()
    quiz, mass = _quiz(
        tracks,
        expanded=[expanded],
        unshared_ids={unavailable.item_id},
    )
    await quiz.initialize()

    pool = await quiz._get_source_track_pool()
    assert pool == _pool_dict([multi, bjork, bjorn, *al_tracks, no_credits, expanded])
    # one source resolution per game: preparing rounds makes no extra provider calls
    mass.music.get_item.assert_awaited_once()

    with _deterministic_choice():
        first = await quiz.prepare_round(0, [])
        second = await quiz.prepare_round(1, [first])

    assert first.track_uri != second.track_uri
    assert first.track_uri == multi.uri
    assert isinstance(first.answer_state, MultiArtistRoundState)
    assert len(first.answer_state.credits) == 4
    assert first.answer_label == "One More Time"
    assert first.duration == 180
    assert first.image_url is None
    assert [credit.label for credit in first.answer_state.credits] == MULTI_ARTISTS
    assert isinstance(second.answer_state, MultiArtistRoundState)
    assert first.answer_state.round_token != second.answer_state.round_token
    mass.music.get_item.assert_awaited_once()

    # the index covers every authorized track, including expansion, but never
    # the artist of a track that is not playable for guests
    assert quiz.suggest_artists("exp", [])[0]["name"] == "Expanded Artist"
    assert quiz.suggest_artists("hid", []) == []
    assert quiz.suggest_artists("ins", []) == []

    # only the 16 credited tracks can become rounds; the empty-credit track
    # stays in the pool but is never selected
    rounds = [first, second]
    for round_index in range(2, 16):
        rounds.append(await quiz.prepare_round(round_index, rounds))
    with pytest.raises(InvalidDataError) as err:
        await quiz.prepare_round(16, rounds)
    assert err.value.translation_key == "music_quiz_no_unused_source_tracks"
    used_uris = {game_round.track_uri for game_round in rounds}
    assert len(used_uris) == 16
    assert no_credits.uri not in used_uris
    mass.music.get_item.assert_awaited_once()

    # the base source errors are preserved
    empty_quiz, _ = _quiz([])
    with pytest.raises(InvalidDataError) as unavailable_err:
        await empty_quiz.initialize()
    assert unavailable_err.value.translation_key == "music_quiz_sources_unavailable"

    unshared_quiz, _ = _quiz([unavailable], unshared_ids={unavailable.item_id})
    with pytest.raises(InvalidDataError) as unshared_err:
        await unshared_quiz.initialize()
    assert unshared_err.value.translation_key == "music_quiz_sources_not_shared"


@pytest.mark.asyncio
async def test_replacement() -> None:
    """Serve the playback replacement from the current pool and keep the index untouched."""
    tracks = _pool_tracks()
    multi, bjork, *_rest = tracks
    quiz, _ = _quiz(tracks, expanded=[_expanded_track()], unshared_ids={"unavailable"})
    await quiz.initialize()

    with _deterministic_choice():
        first = await quiz.prepare_round(0, [])
    assert first.track_uri == multi.uri
    daft_punk_suggestions = quiz.suggest_artists("daf", [])

    assert first.track_uri is not None
    quiz.reject_track(first.track_uri)

    with _deterministic_choice():
        second = await quiz.prepare_round(1, [first])
    assert second.track_uri == bjork.uri

    # rejecting a track never mutates the suggestion index
    assert quiz.suggest_artists("daf", []) == daft_punk_suggestions

    # once the current pool has nothing left to serve, the localized error remains
    for uri in list(await quiz._get_source_track_pool()):
        quiz.reject_track(uri)
    with pytest.raises(InvalidDataError) as err:
        await quiz.prepare_round(2, [first, second])
    assert err.value.translation_key == "music_quiz_no_unused_source_tracks"
    assert [entry["name"] for entry in quiz.suggest_artists("bj", [])] == ["Björk", "Bjørn"]


@pytest.mark.asyncio
async def test_stable_index() -> None:
    """Serve one source-wide suggestion index for the whole game."""
    quiz, _ = _quiz(_pool_tracks(), expanded=[_expanded_track()], unshared_ids={"unavailable"})
    await quiz.initialize()

    before = quiz.suggest_artists("BJ", [])
    assert [entry["name"] for entry in before] == ["Björk", "Bjørn"]
    assert {tuple(sorted(entry)) for entry in before} == {("key", "name")}

    with _deterministic_choice():
        first = await quiz.prepare_round(0, [])
        second = await quiz.prepare_round(1, [first])
    assert second.track_uri is not None
    quiz.reject_track(second.track_uri)

    # advancing rounds and rejecting a track changed nothing
    assert before == quiz.suggest_artists("BJ", [])
    # the current answer is neither marked nor prioritized
    assert quiz.suggest_artists("da", [])[0]["name"] == "Daft Punk"

    al_suggestions = quiz.suggest_artists("al", ["Al00"])
    assert len(al_suggestions) == 10
    assert [entry["name"] for entry in al_suggestions] == [
        f"Al{index:02d}" for index in range(1, 11)
    ]

    # short queries and disabled suggestions leave plain typing
    assert quiz.suggest_artists("b", []) == []
    assert quiz.suggest_artists("", []) == []

    async def _unexpected_index(_pool: dict[str, Track]) -> NoReturn:
        raise AssertionError("the artist index must not be built while suggestions are off")

    disabled_quiz, _ = _quiz(
        _pool_tracks(),
        unshared_ids={"unavailable"},
        artist_suggestions=False,
    )
    disabled_quiz._build_artist_index = _unexpected_index  # type: ignore[assignment]
    await disabled_quiz.initialize()
    assert quiz.suggest_artists("b", []) == disabled_quiz.suggest_artists("bj", []) == []

    # a reset constructs a fresh index: same names, new opaque keys
    reset_quiz, _ = _quiz(
        _pool_tracks(),
        expanded=[_expanded_track()],
        unshared_ids={"unavailable"},
    )
    await reset_quiz.initialize()
    after = reset_quiz.suggest_artists("BJ", [])
    assert [entry["name"] for entry in after] == ["Björk", "Bjørn"]
    assert {entry["key"] for entry in after}.isdisjoint({entry["key"] for entry in before})


def test_config_defaults() -> None:
    """Default the artist switch on and normalize away irrelevant game settings."""
    assert MusicQuizConfig.from_dict({}).artist_suggestions is True

    config = MusicQuizConfig(
        source_uris=[SOURCE_URI],
        include_similar_music=True,
        artist_suggestions=False,
        difficulty=MusicQuizDifficulty.HARD.value,
        use_ai_distractors=True,
        language="de",
        play_reveal_audio=False,
        artist_bonus_mode=TimelineBonusMode.FREE_TEXT,
        title_bonus_mode=TimelineBonusMode.FREE_TEXT,
        hint_speed=TitleRevealHintSpeed.FAST,
        typo_tolerance=TitleRevealTypoTolerance.STRICT,
    )

    normalized = GuessTheArtistQuizType.normalize_config(config)

    assert normalized.artist_suggestions is False
    assert normalized.include_similar_music is True
    assert normalized.source_uris == [SOURCE_URI]
    assert normalized.difficulty == MusicQuizDifficulty.NORMAL.value
    assert normalized.use_ai_distractors is False
    assert normalized.language == DEFAULT_TRIVIA_LANGUAGE
    assert normalized.play_reveal_audio is True
    assert normalized.artist_bonus_mode is TimelineBonusMode.OFF
    assert normalized.title_bonus_mode is TimelineBonusMode.OFF
    assert normalized.hint_speed is TitleRevealHintSpeed.NORMAL
    assert normalized.typo_tolerance is TitleRevealTypoTolerance.NORMAL

    # sources are required, the artist switch must be a boolean and the common
    # limits keep applying
    with pytest.raises(InvalidDataError) as err:
        GuessTheArtistQuizType.validate_config(MusicQuizConfig())
    assert err.value.translation_key == "music_quiz_source_required"

    with pytest.raises(InvalidDataError) as boolean_err:
        GuessTheArtistQuizType.validate_config(
            MusicQuizConfig(
                source_uris=[SOURCE_URI],
                artist_suggestions=cast("bool", "yes"),
            )
        )
    assert "boolean" in str(boolean_err.value)

    with pytest.raises(InvalidDataError) as common_err:
        GuessTheArtistQuizType.validate_config(
            MusicQuizConfig(source_uris=[SOURCE_URI], round_count=0)
        )
    assert common_err.value.translation_key == "music_quiz_round_count_min"

    game = MusicQuizGame(
        config=MusicQuizConfig(artist_suggestions=False),
        quiz_type="guess_the_artist",
        answer_type=MusicQuizAnswerType.MULTI_ARTIST,
    )
    assert GuessTheArtistQuizType.serialize_game_config(game) == {
        "include_similar_music": False,
        "artist_suggestions": False,
    }

    # audio plays while answering and lyrics are prefetched, like Guess the Song
    assert GuessTheArtistQuizType.answer_type == MusicQuizAnswerType.MULTI_ARTIST
    assert GuessTheArtistQuizType.prefetch_lyrics is True
