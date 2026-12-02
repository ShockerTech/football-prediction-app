import { NextRequest, NextResponse } from "next/server";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";
export const maxDuration = 30; // a sleeping Hugging Face Space can take a while to wake

/**
 * Server-side proxy to the FastAPI backend. The backend URL and API key stay on the server,
 * and the CDN caches successful responses so most visitors never reach the backend.
 */
export async function GET(req: NextRequest) {
  const base = process.env.BACKEND_URL;
  if (!base) {
    return NextResponse.json({ error: "BACKEND_URL is not configured" }, { status: 500 });
  }

  const tz = req.nextUrl.searchParams.get("tz") || process.env.DISPLAY_TIMEZONE || "UTC";
  const url = new URL("/fixtures/board", base);
  url.searchParams.set("tz", tz);

  const headers: Record<string, string> = { accept: "application/json" };
  if (process.env.BACKEND_API_KEY) headers["x-api-key"] = process.env.BACKEND_API_KEY;

  try {
    const res = await fetch(url, { headers, cache: "no-store", signal: AbortSignal.timeout(25_000) });
    if (!res.ok) {
      return NextResponse.json({ error: `Backend responded with ${res.status}` }, { status: 502 });
    }
    return NextResponse.json(await res.json(), {
      headers: { "Cache-Control": "public, s-maxage=60, stale-while-revalidate=300" },
    });
  } catch {
    return NextResponse.json({ error: "Backend unreachable (it may be waking up; retry shortly)" }, { status: 502 });
  }
}
