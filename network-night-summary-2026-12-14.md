# Night session summary, 2026-12-14

**Short version:** everything on the overnight list is built and tested. The full test suite passes (288 passed; it was
245 passed and 1 skipped before, and the skip was the SQL tests, which now run because I installed `pgserver` and
`psycopg2-binary` into the venv). **Nothing is committed or pushed**, and **nothing was applied to your Supabase project.**
It has only been tested against fakes, not against the real Supabase.

Plan and checklist: `network-plan-night-session-2026-12-14.md`. Status for the next agent: `network.md` ("Start here").

## What got built
| Piece | Where | Checked by |
|---|---|---|
| Sync: sign-in (PKCE), pull, push, outbox, background thread (every 15 min) | `app/sync.py` | `app/test_sync.py` (22 tests, fake Supabase on localhost) |
| Hooks: push when a job finishes, skip matches someone already shared | `app/jobs.py`, `app/library.py` | `app/test_network_app.py` |
| Local server: `/api/network`, `/auth/callback`; started from `app/__main__.py` | `app/server.py` | same |
| UI: Settings "Sharing" box, "shared" tag, no Annotated video or Camera tab for shared matches, new wording, Guide paragraph | `app/ui.html`, READMEs | headless browser check (scratch, not kept) plus a wording test |
| Server check, database half (`review_bundle`, service key only) | `network/sql/005_review_bundle.sql` | `tests/test_network_sql.py` (13 tests, real Postgres) |
| Admin page: approve or block teams, accept or reject pending bundles | `network/admin/index.html` | headless browser check with stubbed API |
| `bundle.unpack` hardened: refuses a match key that is not a real key (a path trick) and zip bombs | `app/bundle.py` | `test_sync.py` |

## Behaviour worth knowing
- Both switches (get shared matches, share my matches) start **off**; signing in does not turn them on.
- A pulled match is never overwritten if you have a local run, and a pulled match is never pushed back.
- Only matches with a real Blue Alliance key whose six teams equal the manifest's are pushed; uploaded videos never are.
  A quality below 0.2 is not pushed (flat floor, easy to tune in `MIN_QUALITY`).
- Pull asks for the whole `best_bundles` list each time (one row per match), so a bundle accepted later is never missed.
- Queue: "Process" on a shared match is skipped; the **thorough** option processes it anyway (taken to mean "redo it better").
- Sync does nothing and the app is unchanged when signed out or offline (tested).
- Tokens live in `settings.json` as plain text (as the Blue Alliance key already does); the status route never returns them.

## Decisions I made without you
1. No `state` parameter in the sign-in redirect (PKCE already protects it; extra query text can break Supabase's redirect allow-list).
2. Publishable key (`sb_publishable_...`) is in `app/sync.py` and the admin page. It is public by design.
3. `review_bundle` leaves a bundle `pending` (not rejected) when the match is not in the `matches` table, so nothing is wrongly rejected before the match list is filled.
4. No three-state match list: the app has no match directory screen today. `Library.matches()` returns `online` and `pulled` so it can be added.

## Not done / still needs you
1. **Supabase dashboard:** turn on Email sign-in (and Google if you want it). Add redirect URLs `http://localhost:*/auth/callback`
   (the app uses a free port each start) and the address you serve the admin page from.
2. **Co-founder** signs up (team 12126), then set `profiles.role = 'admin'` for them. (You are already an admin; team 12126 is approved.)
3. **Review and apply `005`** to Supabase (not applied). Fill the `matches` table or `review_bundle` leaves bundles pending.
4. **Edge Function** that downloads the file, hashes it, reads the schedule and calls `review_bundle` is **not written** (needs the
   Supabase CLI and Deno, which are not on this machine). Until then accept bundles on the admin page.
5. **Real end-to-end try:** nothing has run against the live project. Most likely places to need a fix: the sign-in email link
   behaviour and the storage upload request. Sign in, turn both switches on, process one real match, look at the admin page.
6. Usage-note text (placeholder in Settings, Sharing); sponsor for the paid plan; rollout to Copperheads.
7. Not checked: the running desktop window itself (I used a headless browser against a stubbed server), and the installer build.

## How to look at it
`git status` shows the changes (all uncommitted). `python -m pytest app/test_sync.py app/test_network_app.py tests/test_network_sql.py`
runs the new checks in about 30 seconds.
