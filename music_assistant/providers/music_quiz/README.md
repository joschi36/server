# Music Quiz provider

Plugin provider that hosts a multiplayer music quiz. A host creates a game from
the Music Assistant library, guests join with a QR code on their own device, and
the rounds play through a shared playback session (out loud on a real player in
venue mode, on every guest's own device in remote mode).

## Layout

- `__init__.py`: the plugin. API commands, game lifecycle (create, start,
  reveal, next, reset, delete), playback staging and every state serialization
  a client sees.
- `game.py`: state mutations on `MusicQuizGame` (join, submit, reveal, advance),
  kept free of I/O.
- `models.py`: the persisted data model (config, game, rounds, players, the
  per-type round and answer states).
- `quiz_types/`: one strategy per quiz type; each generates rounds from the
  configured sources and owns quiz-specific config normalization.
- `answer_types/`: one strategy per answer type; each parses and scores a
  submission shape and serializes its part of the round state.
- `artist_credits.py`, `matching.py`, `scoring.py`, `stats.py`: artist credit
  resolution, free-text matching, score calculation and end-of-game statistics.
- `hints.py`, `suggestions.py`, `ai_distractors.py`, `ai_guards.py`: Title
  Reveal hint scheduling, multiple-choice distractor building and the AI
  guards around it.

## Data model

A game holds a `MusicQuizConfig`, its players keyed by an opaque `player_id`,
and its rounds. Each round carries the track it plays, its answer state (the
quiz type's question material) and timing anchors: `started_at`,
`audio_started_at`, `ended_at` and the authoritative `auto_advance_at`.
A quiz type (how rounds are generated) pairs with exactly one answer type
(how answers are submitted and scored): guess-the-song and Trivia use
multiple choice, Music Timeline the shared timeline, Title Reveal masked
free text, and Guess the Artist multi-artist submissions.

Guess the Artist names the artists of the playing track, so its rounds are
labelled with the song title only, and its `MultiArtistRoundState` holds the
resolved `ArtistCredit`s and a per-round `round_token`. A submission carries
that token, which scopes it to the round, and locks on first submit or skip;
at the reveal every locked entry is matched against the credits and the
player's rank score is scaled by how many credits they matched.

## Lifecycle

The plugin keeps at most one game. `create` resolves the playback target,
initializes the quiz type (Guess the Artist also builds its per-game artist
index there) and stages the first round's track while the lobby is open.
`start` opens the answering phase, schedules the authoritative answer deadline
and prefetches the next round. A round reveals when its deadline timer fires,
or earlier once every active player locked an answer; a player who joined
mid-round plays from the next one. Players refresh their reconnect grace with
`heartbeat`/`state`/`ready`/submissions and are removed once it lapses.
`reset` clears the rounds for a new run with the same players.

The answer window of a round is the shorter of the configured answer duration
and the track's own duration. The server rejects artist submissions and
autocomplete lookups that arrive at or after `started_at + window`, even when
the reveal timer runs late; the multiple-choice compatibility command keeps
its original timing.

## Privacy boundaries

Everything a guest can see is built from one guest-safe projection:

- The public state (and the `game_updated` broadcast built from it) exposes
  only safe progress: names, scores, readiness, per-answer flags like
  `answered`, and for artist rounds the `artist_count` and opaque
  `round_token`. A player's own submission text appears only in their
  personalized state, never in any broadcast or public result.
- `player_id` values are per-player credentials: they appear in no public,
  host or event payload. The API log redactor treats them (and the free-text
  `artist_query`/`artist_entries` a player typed) as secrets for Music Quiz
  command envelopes, while ordinary playback commands keep their speaker
  ids readable.
- Protected round data joins a payload only once the round is revealed. This
  covers the song title, track URI, image, correct answers, artist credits and
  every locked guess. This includes the host display: an unrevealed artist round is
  serialized through the guest-safe projection in the host state too, so the
  screen in the room cannot spoil the answer; revealed history is fully
  available to the host again.

## Artist autocomplete

`music_quiz/artist_suggestions` serves Guess the Artist's name completion from
the per-game index built at creation, capped to one accepted request per player
per 200 ms. It validates its bounds like a submission (query and entries at
200 code points, nonblank entries), answers `[]` for too-short queries,
disabled suggestions or already-locked players, and otherwise performs a pure
memory read: no broadcast, no draft storage, no presence refresh and no
library access.
