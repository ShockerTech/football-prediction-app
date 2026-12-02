-- Run once in the Supabase SQL editor (after schema.sql and value_bets.sql).
-- The Hugging Face Space cannot open Postgres connections, so it calls this function over HTTPS.

create or replace function public.fixtures_board(p_start timestamptz, p_end timestamptz)
returns jsonb
language sql
stable
as $$
  select coalesce(jsonb_agg(to_jsonb(f) order by f.kickoff_at, f.id), '[]'::jsonb)
  from (
    select
      m.provider || ':' || m.provider_match_id as id,
      m.league, m.kickoff_at, m.status, m.home_team, m.away_team, m.home_goals, m.away_goals,
      case when m.odds_home is not null then jsonb_build_object(
        'home', m.odds_home, 'draw', m.odds_draw, 'away', m.odds_away,
        'bookmaker', m.odds_bookmaker, 'updated_at', m.odds_updated_at) end as odds,
      lr.evaluated_at,
      (select jsonb_agg(jsonb_build_object(
                'outcome', vb.outcome, 'model_prob', vb.model_prob, 'odds', vb.odds,
                'fair_prob', vb.fair_prob, 'edge', vb.edge, 'ev', vb.ev, 'is_value', vb.is_value)
              order by case vb.outcome when 'home' then 1 when 'draw' then 2 else 3 end)
         from value_bets vb
        where vb.run_id = lr.run_id and vb.provider = m.provider
          and vb.provider_match_id = m.provider_match_id) as outcomes,
      (select va.analysis from value_analyses va
        where va.run_id = lr.run_id and va.provider = m.provider
          and va.provider_match_id = m.provider_match_id) as analysis
    from matches m
    left join lateral (            -- latest value run for this match
      select v.run_id, v.evaluated_at from value_bets v
      where v.provider = m.provider and v.provider_match_id = m.provider_match_id
      order by v.evaluated_at desc limit 1
    ) lr on true
    where m.kickoff_at >= p_start and m.kickoff_at < p_end and m.status <> 'other'
  ) f;
$$;

-- Only the server-side secret key (service_role) may call it; keep it off the public anon API.
revoke execute on function public.fixtures_board(timestamptz, timestamptz) from public, anon, authenticated;
grant  execute on function public.fixtures_board(timestamptz, timestamptz) to service_role;
