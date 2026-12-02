"use client";

import { useCallback, useEffect, useState } from "react";
import FixtureCard from "@/components/FixtureCard";
import { fmtDay } from "@/lib/format";
import type { BoardData } from "@/lib/types";

const REFRESH_MS = 60_000;

export default function Board() {
  const [data, setData] = useState<BoardData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [valueOnly, setValueOnly] = useState(false);

  const load = useCallback(async (signal?: AbortSignal) => {
    try {
      const tz = Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC";
      const res = await fetch(`/api/board?tz=${encodeURIComponent(tz)}`, { signal });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.error ?? `HTTP ${res.status}`);
      }
      setData((await res.json()) as BoardData);
      setError(null);
    } catch (e) {
      if ((e as Error).name === "AbortError") return;
      setError((e as Error).message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    const ctrl = new AbortController();
    load(ctrl.signal);
    const id = setInterval(() => load(), REFRESH_MS);
    return () => {
      ctrl.abort();
      clearInterval(id);
    };
  }, [load]);

  if (loading && !data) return <p className="muted status">Loading fixtures…</p>;

  if (!data) {
    return (
      <div className="status error" role="alert">
        <p>Could not load fixtures: {error}</p>
        <button
          onClick={() => {
            setLoading(true);
            load();
          }}
        >
          Retry
        </button>
      </div>
    );
  }

  return (
    <>
      <div className="toolbar">
        <label>
          <input type="checkbox" checked={valueOnly} onChange={(e) => setValueOnly(e.target.checked)} />
          Potential value only
        </label>
        <span className="muted small">
          Updated {new Date(data.generated_at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}
          {error ? " · refresh failed, showing last data" : ""}
        </span>
      </div>

      {data.days.map((day) => {
        const fixtures = valueOnly
          ? day.fixtures.filter((f) => f.outcomes.some((o) => o.is_value))
          : day.fixtures;
        return (
          <section key={day.date} className="day">
            <h2>
              {day.label === "today" ? "Today" : "Tomorrow"} <span className="muted">{fmtDay(day.date)}</span>
            </h2>
            {fixtures.length === 0 ? (
              <p className="muted">
                {valueOnly
                  ? "No potential value bets for this day."
                  : "No fixtures yet. They appear after the daily sync."}
              </p>
            ) : (
              <div className="grid">
                {fixtures.map((f) => (
                  <FixtureCard key={f.id} f={f} />
                ))}
              </div>
            )}
          </section>
        );
      })}
    </>
  );
}
