-- Run once in the Supabase SQL editor (after schema.sql).

-- One row per (run, match, outcome). Append-only: every run is a snapshot of the odds and
-- probabilities at evaluation time, which is what you need to backtest EV claims later.
create table if not exists value_bets (
    id                 bigint generated always as identity primary key,
    run_id             uuid        not null,
    provider           text        not null,
    provider_match_id  text        not null,
    outcome            text        not null check (outcome in ('home', 'draw', 'away')),
    model_prob         numeric(6,5) not null,
    odds               numeric(7,3) not null,
    implied_prob       numeric(6,5) not null,   -- 1 / odds (includes bookmaker margin)
    fair_prob          numeric(6,5) not null,   -- implied prob with margin removed
    edge               numeric(6,5) not null,   -- model_prob - fair_prob
    ev                 numeric(8,4) not null,   -- model_prob * odds - 1
    is_value           boolean     not null,    -- ev > ev_threshold
    ev_threshold       numeric(5,4) not null,
    odds_bookmaker     text,
    odds_updated_at    timestamptz,
    model_trained_at   timestamptz,
    context            jsonb       not null default '{}',  -- teams + form features used for the write-up
    evaluated_at       timestamptz not null default now(),
    unique (run_id, provider, provider_match_id, outcome),
    foreign key (provider, provider_match_id)
        references matches (provider, provider_match_id) on delete cascade
);
create index if not exists value_bets_flagged_idx on value_bets (evaluated_at desc) where is_value;

-- One write-up per (run, match) for matches with at least one flagged outcome.
create table if not exists value_analyses (
    id                 bigint generated always as identity primary key,
    run_id             uuid        not null,
    provider           text        not null,
    provider_match_id  text        not null,
    analysis           text        not null,
    word_count         smallint    not null,
    llm_model          text        not null,
    created_at         timestamptz not null default now(),
    unique (run_id, provider, provider_match_id),
    foreign key (provider, provider_match_id)
        references matches (provider, provider_match_id) on delete cascade
);

alter table value_bets     enable row level security;
alter table value_analyses enable row level security;
