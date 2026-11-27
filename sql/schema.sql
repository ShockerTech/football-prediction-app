-- Run once in the Supabase SQL editor.

create table if not exists matches (
    id                     bigint generated always as identity primary key,
    provider               text        not null,           -- 'api_football', later 'sportmonks'
    provider_match_id      text        not null,
    league                 text        not null,           -- canonical key, e.g. 'premier_league'
    season                 smallint    not null,           -- start year: 2024 = 2024/25
    kickoff_at             timestamptz not null,
    status                 text        not null,           -- scheduled | live | finished | other
    home_team              text        not null,
    away_team              text        not null,
    home_team_provider_id  text,
    away_team_provider_id  text,
    home_goals             smallint,
    away_goals             smallint,
    odds_home              numeric(7,3),
    odds_draw              numeric(7,3),
    odds_away              numeric(7,3),
    odds_bookmaker         text,
    odds_updated_at        timestamptz,
    created_at             timestamptz not null default now(),
    updated_at             timestamptz not null default now(),
    unique (provider, provider_match_id)
);

create index if not exists matches_league_season_idx on matches (league, season, kickoff_at);
create index if not exists matches_kickoff_idx       on matches (kickoff_at);

-- Lets backfills resume across days when the free-tier daily quota runs out.
create table if not exists ingestion_progress (
    provider     text        not null,
    league       text        not null,
    season       smallint    not null,
    stage        text        not null,                     -- 'matches' | 'odds'
    completed_at timestamptz not null default now(),
    primary key (provider, league, season, stage)
);

-- Keep these tables out of Supabase's public REST API; the pipeline connects as a
-- privileged Postgres role directly, which bypasses RLS.
alter table matches            enable row level security;
alter table ingestion_progress enable row level security;
