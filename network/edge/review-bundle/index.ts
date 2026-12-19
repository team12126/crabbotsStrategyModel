// DEPLOYED to the Supabase project as the Edge Function "review-bundle" (verify_jwt off), 2026-12-18.
// Checks one uploaded bundle and accepts or rejects it, through the database function review_bundle().
// Anyone may call this (no JWT) but it takes only a storage path and decides purely from facts it fetches itself:
// the bundle row, the stored file's real hash, and the teams written inside the file. Calling it again changes nothing
// once a bundle is decided, so it is safe to call repeatedly.
import { unzipSync } from "npm:fflate@0.8.2";

const URL_ = Deno.env.get("SUPABASE_URL")!;
const KEY = Deno.env.get("SUPABASE_SERVICE_ROLE_KEY")!;
const H = { apikey: KEY, Authorization: `Bearer ${KEY}` };
const PATH = /^20\d\d\/[A-Za-z0-9]+\/20\d\d[A-Za-z0-9]+_[a-z]+[0-9_a-z]*\/[0-9a-f-]{36}\.zip$/;
const MAX_BYTES = 20_000_000, MAX_META = 5_000_000;

const json = (o: unknown, status = 200) => new Response(JSON.stringify(o), { status, headers: { "Content-Type": "application/json" } });
const ints = (v: unknown) => (Array.isArray(v) ? v.map(Number).filter(Number.isInteger) : []);

Deno.serve(async (req) => {
  let path = "";
  try { path = String((await req.json()).path ?? ""); } catch { /* falls through to the check below */ }
  if (!PATH.test(path)) return json({ error: "not a bundle path" }, 400);

  const rows = await (await fetch(`${URL_}/rest/v1/bundles?storage_path=eq.${encodeURIComponent(path)}&select=id,match_key,status,sha256`, { headers: H })).json();
  const b = rows?.[0];
  if (!b) return json({ result: "no bundle row yet" }, 404);       // the file came before its row: the sweep will retry
  if (b.status !== "pending") return json({ result: b.status });

  const f = await fetch(`${URL_}/storage/v1/object/bundles/${path}`, { headers: H });
  if (!f.ok) return json({ result: "file not there yet" }, 404);
  const data = new Uint8Array(await f.arrayBuffer());
  const sha = [...new Uint8Array(await crypto.subtle.digest("SHA-256", data))].map((x) => x.toString(16).padStart(2, "0")).join("");

  // Read only run_meta.json, and only if it is small: nothing else in the zip is ever inflated here.
  let red: number[] = [], blue: number[] = [];
  let note = "";                                                      // why no teams were read; written onto a rejection so it is not a mystery
  if (data.length > MAX_BYTES) note = "the file is over the size limit";
  else {
    try {
      const files = unzipSync(data, { filter: (e) => e.name === "run_meta.json" && e.originalSize <= MAX_META });
      if (!files["run_meta.json"]) note = "run_meta.json is missing from the zip or over 5 MB";
      else {
        const meta = JSON.parse(new TextDecoder().decode(files["run_meta.json"]).replace(/\b(-?Infinity|NaN)\b/g, "null"));  // older bundles hold bare NaN, which Python writes but JSON forbids
        if (meta.match_key !== b.match_key) note = `run_meta.json is for match ${meta.match_key}, not ${b.match_key}`;  // a file for another match gets no teams, so it is rejected
        else { red = ints(meta.schedule?.red); blue = ints(meta.schedule?.blue); }
      }
    } catch (e) { note = `the zip could not be read (${e})`; }       // an unreadable zip: no teams, so it is rejected
  }

  const r = await fetch(`${URL_}/rest/v1/rpc/review_bundle`, {
    method: "POST", headers: { ...H, "Content-Type": "application/json" },
    body: JSON.stringify({ bundle: b.id, file_sha: sha, red, blue }),
  });
  const result = r.ok ? await r.json() : null;
  if (result === "rejected" && note && !red.length && !blue.length) {
    await fetch(`${URL_}/rest/v1/bundles?id=eq.${b.id}`, {
      method: "PATCH", headers: { ...H, "Content-Type": "application/json" },
      body: JSON.stringify({ reject_reason: `no teams read: ${note}`.slice(0, 300) }),
    });
  }
  return json({ result: r.ok ? result : `review failed: ${r.status}` }, r.ok ? 200 : 500);
});
