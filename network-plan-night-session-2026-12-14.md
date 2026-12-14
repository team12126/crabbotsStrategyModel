# Network: night session plan, 2026-12-14

Written so the plan survives a lost context: if you are the agent resuming this, read this file, then `network.md`
("Start here" and "Decisions already made"), then continue at the first unchecked item below.

## Rules for tonight (from Sam)
- Branch `network-sharing`. **Do not commit or push.** Leave everything uncommitted for review.
- **Do not apply anything to the live Supabase project.** SQL goes in `network/sql/` only.
- No new dependencies (`requests` only). Only the public key ever appears in code. No service key.
- Don't touch tracker output formats or `frctrack/run.py`.
- App must behave exactly as today when signed out or offline.
- Update `network.md` status and tick the boxes below after each piece. Final summary goes in
  `network-night-summary-2026-12-14.md`.
- Run `python -m pytest` (repo root) after each piece. A failing piece gets reverted to the last green state or
  left clearly marked broken in the summary.

## Order of work and checks

Status key: `[x]` todo, `[x]` done and checks passed, `[!]` blocked or failed (reason noted).

### 1. `app/sync.py` (pull, push, outbox)  [x]
Config comes from settings (url, anon key, tokens, share on/off, last sync). `requests` only.
Sanity checks (in `app/test_sync.py`, against a fake local HTTP server, no real Supabase):
- [x] Signed out or sync off: no HTTP request is made.
- [x] Network error or 500: swallowed, nothing raised, run folders untouched.
- [x] Pull: a bundle listed by the fake server is downloaded, sha256 checked, unpacked into `runs/<key>/`, and
      `Library.has_run(key)` becomes true.
- [x] Pull never overwrites an existing local run.
- [x] Bad sha256 download is discarded, nothing written.
- [x] Pulled run carries `"source": "network"` and is never pushed.
- [x] Push: a real-key run builds a bundle and is uploaded with only the public key header + user token.
- [x] Push skips uploads (`2026u...` keys) and pulled runs.
- [x] Failed push lands in `<data>/app/outbox/` and is retried on the next cycle.
- [x] No local path, video path or Blue Alliance key appears in anything sent (grep the captured requests).

### 2. Hooks into jobs  [x]
Push after a job finishes (`Jobs._run`), skip-already-have in `Jobs.add`.
- [x] Existing job tests still pass unchanged.
- [x] With sync off, `Jobs` makes zero sync calls.
- [x] A sync exception inside the hook never changes job state.
- [x] `Jobs.add` drops a match that already has a run (pulled or local).

### 3. Sign-in on the app side  [x]
PKCE start URL, `/auth/callback` route on the local server, token refresh, tokens in `settings.json`.
- [x] PKCE verifier/challenge pair is valid (S256 of verifier equals challenge).
- [x] (Changed: no `state`, PKCE is the protection, see network.md.) A callback with no started sign-in, a wrong code, or a replayed code is rejected and stores nothing.
- [x] Callback with a good code (fake auth server) stores tokens; settings file round trips.
- [x] Expired access token triggers a refresh; failed refresh signs the user out cleanly, no crash.
- [x] Tokens are never written to logs or returned by any GET route.

### 4. UI  [x]
Three-state match list (done here / downloadable / nobody has it), "pulled" badge, hide video and camera check for
pulled runs, Settings account + share toggle + last sync, wording changes (placeholder usage note).
- [x] `info()` for a pulled run reports no video and no camera check.
- [x] `Library.matches()` gains `online` and `pulled` without changing existing keys. The three-state list itself is NOT drawn: the UI has no match directory page.
- [x] Old wording ("Nothing is uploaded") gone from `app/ui.html`, `app/README.md`, `README.md`,
      `packaging/README-WINDOWS.txt`; footer says VIDEOS NEVER LEAVE THIS COMPUTER.
- [x] Sharing defaults off.
- [x] Existing `app/test_app.py` still passes.

### 5. Server check as SQL (file only, not applied)  [x]  (`network/sql/005_review_bundle.sql`; the Edge Function that calls it is not written)
`network/sql/005_*.sql`, tested like 001 to 004 in `tests/test_network_sql.py`.
- [x] Bundle with unknown schema_version -> `rejected` with a reason.
- [x] Oversize or zero-byte bundle -> `rejected`.
- [x] Schedule not equal to the stored teams for that match -> `rejected`.
- [x] Good bundle -> `accepted`.
- [x] A normal (non-admin) user cannot set status themselves.
- [x] Existing SQL tests still pass.

### 6. Admin page  [x]
Static page under `network/admin/`, public key only, admin signs in, lists pending teams, approves the team.
- [x] No service key anywhere in the file (grep).
- [x] Approve is a single update on `teams.status`, relying on row-level security (admins only).
- [x] Page loads with no errors in a headless browser against a stubbed API (checked with a scratch script, not kept in the repo: Playwright is not a project dependency). Also: a name containing HTML is shown as text.

### 7. Docs  [x]
- [x] `network.md` "Done so far", status line and build order reflect reality.
- [x] `network-night-summary-2026-12-14.md` written: done, not done, decisions made, things for Sam.

## Left for Sam (not tonight)
Enable sign-in in the Supabase dashboard (and add the localhost redirect URL), co-founder signs up and is set to
admin, final usage-note text, paid plan, apply `005` to Supabase after review.

## Result
All seven pieces done; full suite 288 passed. Nothing committed. See `network-night-summary-2026-12-14.md`.
