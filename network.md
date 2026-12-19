# Network: sharing match reads between Crabbots Scout users

## Start here (for the agent picking this up)

**Who and why.** Sam Moen founded FRC rookie team Crabbots (12126) and is aiming for Rookie All-Star, so reach and
impact matter more than revenue. Co-founder and Sam both administer. FRC 401 Copperheads is the first outside team.

**Where things stand.** Decisions in "Decisions already made" are settled with Sam: don't re-argue them. The rest is
a design nobody has built. Everything under "What the code looks like today" was checked against the code on
2026-12-12 (branch `main`, last commit `6f35da9`); re-check a line number before relying on it.

**Done so far (branch `network-sharing`):** step 1 (`app/bundle.py`, sizes measured: about 1.1 MB a bundle) and step 3
(`network/sql/001-004`, tested against a real Postgres by `tests/test_network_sql.py`, which needs
`pip install pgserver psycopg2-binary`). **The SQL is applied to Sam's Supabase project**
(`https://ncfkxqxltzqreplpjbch.supabase.co`, 2026-12-13, as migrations `network_001` to `network_004`) and smoke-tested there
(sign-up, approval, visibility, no member status change; rolled back). The tables are empty: no teams, no admins yet.
The public (anon) key is the one the app carries; get it with the Supabase MCP `get_publishable_keys` or the dashboard.
Step 2's stamp is derived at export from `run_meta.json` (not written by the tracker, so `frctrack` need not import `app`).
**Night session 2026-12-14 (uncommitted, branch `network-sharing`; plan and checks in
`network-plan-night-session-2026-12-14.md`, results in `network-night-summary-2026-12-14.md`):**
- Step 4 built: `app/sync.py` (sign-in with PKCE, pull, push, outbox, background thread), hooked into `Jobs`
  (`on_done`, skip of shared matches in `Jobs.add`), `Library` (`pulled`, `online_keys`, `info()` flags `pulled`/`camera`),
  `app/server.py` (`/api/network`, `/auth/callback`) and `app/__main__.py`. Tested against a fake Supabase
  (`app/test_sync.py`, `app/test_network_app.py`).
- Step 5 built, except the match list: Settings has a Sharing box; shared matches get a tag, no Annotated video, no Camera tab;
  wording changed. The UI has no match directory page today (`/api/matches` has no screen), so the three-state list is
  not drawn; `Library.matches()` returns `online` and `pulled` for when it is.
- Step 6 built: `network/admin/index.html` (static page: approve or block teams, accept or reject pending bundles).
- Server check, database half: `network/sql/005_review_bundle.sql`, tested, **not applied to Supabase**. The Edge Function
  that calls it (download the file, hash it, read the schedule, call `review_bundle`) is not written; until then an
  admin accepts bundles by hand (the admin page does it).
- Decision: no `state` parameter in the sign-in redirect. PKCE already ties the code to this app's verifier, and a
  query string on the redirect can break Supabase's redirect allow-list match.

**Needs Sam (in this order):** (1) Supabase dashboard, Authentication: turn on Email (magic link) and Google if wanted;
under URL Configuration add redirect URLs `http://localhost:*/auth/callback` (the app picks a free port) and, for the admin
page, the address you serve it from (`python -m http.server 8800` in `network/admin`, then `http://localhost:8800/`).
(2) Co-founder signs up in the app (team 12126) and is set to admin by hand. (3) Review and apply `005`. (4) Usage-note text
(a placeholder is in Settings, Sharing). (5) Try it for real: sign in, turn both switches on, process or pull one match.
Not yet checked against the real Supabase (only a fake): the exact sign-in link behaviour, the storage upload call.

**Ground rules**
- Work on a branch, not `main`. Commit only when Sam asks.
- Don't touch tracker output formats or `frctrack/run.py` beyond adding the extra `run_meta.json` fields. The app
  and tracker must behave exactly as today when signed out or offline.
- Never put a Supabase service or admin key in the repo, the app or the installer. Only the public (anon) key.
- Never upload or log video, local paths or the Blue Alliance key.
- Don't add `supabase-py` or other new dependencies; use `requests` against Supabase's REST endpoints.
- Create the Supabase project only with Sam: it needs their account. Write SQL as files under `network/sql/` so it can be reviewed and run by hand.
- Existing tests: `python -m pytest` from the repo root (tests live in `tests/` and `app/`). The virtualenv was
  not present on the machine this was written on (`.venv` missing), so set it up per `README.md` first.
- Match the repo's style: short modules, plain docstrings, no frameworks.

**Needs Sam's input before it is done:** the Supabase account and project, a sponsor or card for the paid plan,
the exact usage-note text, and who the first admins' accounts are.

Status: bundle export, the database, sync, the Settings and results UI and the admin page are built and tested against fakes (not yet against the real project); the Edge Function is not. Written after reading `app/library.py`, `app/jobs.py`, `app/server.py`,
`app/settings.py`, `frctrack/run.py`, `frctrack/output/{writer,corrections,recording}.py`,
`frctrack/analytics/{report,scouting}.py`, `frctrack/identity/schedule.py` and `frctrack/eval/sanity.py`.

## Goal

A match that anyone has already processed should never be processed again. Each user's app pulls reads
other users made and pushes its own, so a team profile can be built from hundreds of matches
without anyone running the tracker hundreds of times (about 7 minutes a match).

Shared: the tracking results only. Never the video. Closed beta: invited teams first (Crabbots, FRC 401
Copperheads), then a waitlist where one sign-up from a team lets the whole team in.

## Decisions already made

- Backend: **Supabase** (Postgres, Auth, Storage, row-level security). Bundle files may move to Cloudflare R2 later if storage costs bite.
- **Accounts**, team-based, with a waitlist. Admins (you and your co-founder) approve whole teams.
- **Auto-sync** (pull on start, push after a match finishes), with an off switch. Must work offline.
- The admin / service key never ships in the app. The app carries only the public key, so row-level security must be right.
- A short usage note: tracking data is shared, videos are not.
- Hosting is free for users. Pro plan is about $25/month with 100 GB: a sponsor can cover it.

## What the code looks like today (the facts this design rests on)

1. **A processed match is a folder**: `runs/<match_key>/`. `Library.has_run(key)` is true when `tracks.parquet`
   and `run_meta.json` exist (`app/library.py:251`). Everything that decides "done" (the match list's `done` flag,
   Results, Teams, Rankings, Autonomous) goes through that folder. So **a pull is "write the bundle into
   `runs/<key>/`"** and the whole app treats the match as processed with no other change.
2. **Which files the app actually reads**:
   - `tracks.parquet`: `Library.samples`, `match_summary`, rankings, autonomous, `scouting.py`.
   - `run_meta.json`: schedule (six teams), `space`, `clock.auto_s`, `calibrated_frac`.
   - `scores.csv`: the score page, the score CSV export, scoring attribution.
   - `analytics/recording.json`: the 3D replay (`app/server.py:105`).
   - `analytics/roles.csv`, `analytics/interactions.csv`: team profiles (`scouting.py:140-142`); optional, treated as empty if missing.
   - `corrections.json`: swaps applied at read time.
   - Not needed for sharing: `annotated.mp4` (big, made from the video), `homography.json`, `tracklog.npz`,
     `crops.parquet`, `funnel.parquet`, `identity_events.jsonl`, `field_map.mp4`, the PNGs.
3. **Consequence**: a pulled match has no annotated video and no camera check (both need the video and `homography.json`).
   The UI must hide those buttons for pulled matches instead of showing a broken one. `info()` already
   computes `video` and `replay` flags from file existence, so this is mostly free; the camera check needs the same flag.
4. **Match identity**: real matches use Blue Alliance keys (`2026casj_qm12`), which `MATCH_KEY` accepts. Uploaded
   videos get a random local key `2026u<hex>_qm1` with its own made-up event (`Library.new_upload`). **That key means
   nothing to anyone else**, so an upload can't be shared until it is tied to a real event and match.
5. **Privacy leaks in `run_meta.json`**: it stores `video` (a full local path with the user's folder names) and `git`.
   These must be stripped before upload. It does not record the app version or any schema version. That must be added.
6. **Corrections are local**: "Fix numbers" writes `corrections.json` beside the run and applies it at read time
   (`corrections.apply`, `apply_recording`). A fix a user made is exactly the kind of improvement others would want.
7. **The app has no network code except the Blue Alliance client** (`requests` is already a dependency). The server
   is plain `http.server` on localhost (default port 8770). Settings live in `<data>/app/settings.json`
   (`app/settings.py`). The text "nothing is uploaded" appears in `ui.html` (guide, footer, drop zone), `app/README.md`,
   `README.md` and `packaging/README-WINDOWS.txt`.
8. **Jobs run one at a time** (`app/jobs.py`). `Jobs._run` ends with `job.state = "done"`: that is the one place a push can hook in.
   `Jobs.add` takes a list of match keys: that is where "already pulled, skip it" belongs.
9. **A sanity check already exists** (`frctrack/eval/sanity.py`: share of positions on the field, max and p99 speed, jumps).
   The upload check can reuse it, but it needs `vx`, `vy`, `video_t_s`, `frame`, so it runs on the full tracks table
   before slimming (client side) and, on the server, only on whatever columns the bundle keeps. See open question 3.

## The bundle (the unit of sharing)

One bundle per (match key, contributor). Files, zipped or as separate objects:

| File | From | Notes |
|---|---|---|
| `tracks.parquet` | `runs/<key>/tracks.parquet` | Slimmed to the columns the app reads (team, alliance, x_m, y_m, vx, vy, match_time_s, frame, track_id, identity_confidence, is_coasting, pos_source, period). Drop the pixel boxes and tracklet columns, which only the video render uses. |
| `scores.csv` | same name | Small. |
| `run_meta.json` | same name | Strip `video` and `git`. Keep `schedule`, `space`, `clock`, `calibrated_frac`, `frames`, `fps`, `detector_tta`. Add `schema_version`, `app_version`, `pipeline` (see below). |
| `analytics/recording.json` | same | The 3D replay. Optional if it is cheap to rebuild locally (`frctrack` has a rebuild command at `__main__.py:994`), but that needs the field model and config, so ship it. |
| `analytics/roles.csv`, `interactions.csv` | same | Needed for team profiles. Small. |

Corrections are **baked in at upload** (apply `corrections.apply` and `apply_recording`, then write `fixed: true` in
the manifest) instead of shipping `corrections.json`. Then a bundle is always what it claims to be, and nobody has
to merge a stranger's swaps with their own.

**Measured (2026-12-13, step 1 done):** 10 real runs (each a 2.5 minute match, all uploads) give bundles of
**1.08 to 1.18 MB** each (about 1.1 MB), against about 19 MB for the whole run folder. `tracks.parquet`
(unslimmed columns dropped, floats not rounded) is most of it. At 1.1 MB a bundle, 100 GB holds about 90,000
bundles, so the Supabase Pro plan's storage is not the constraint. Bundle code: `app/bundle.py`
(`export`, `unpack`); sizes: `scripts/bundle_sizes.py <runs>`. A bundle unpacked into a fresh `runs/` gives
identical `Library.samples` and `score`. Not yet checked in the running app window.

### Version and quality stamp (needed so "best wins" works)

`run_meta.json` gains: `schema_version` (integer, bump when the bundle layout changes), `app_version` (`app.__version__`),
`pipeline` (a string that changes when the tracker's results would change: detector, bumper reader, tta on/off;
git sha alone is not enough because installed copies have no git), and a `quality` number made from
`calibrated_frac`, the share of robot-time with a named team, and whether the score was read.

"Best bundle per match" ranks by: higher `pipeline` generation, then `quality`, then newer. Rule is in the database, not the app.

## Data model (Supabase)

- `teams(number pk, name, status: pending|approved|blocked, requested_at, approved_by)`
- `profiles(user_id pk → auth.users, team_number → teams, display_name, role: member|admin)`
- `matches(match_key pk, event_key, season, red int[], blue int[])`: optional, only to list gaps; can be filled from the Blue Alliance data the app already has in `manifest.db`.
- `bundles(id pk, match_key, user_id, team_number, pipeline, schema_version, app_version, quality, fixed bool, bytes, sha256, storage_path, status: pending|accepted|rejected, created_at)`
- `best_bundles` view: one accepted row per match key by the ranking rule above. The app only ever pulls from this.
- Storage bucket `bundles/` with path `<season>/<event>/<match_key>/<bundle id>.zip`.

Row-level security: only users whose team is `approved` can `select` from `best_bundles` and read from the bucket; users
can `insert` only rows with their own `user_id`; nobody but admins can change `teams.status` or `bundles.status`.

## Accounts and the waitlist

1. Sign-up asks for email and team number. A `teams` row is created or reused as `pending`; the user is held out of data access.
2. The more members a team has requesting, the stronger the signal; an admin sees a queue of teams with their requesters and approves **the team**, which approves every member present and future.
3. Sign-in uses magic link or Google. For the desktop app: the app opens the browser to Supabase's sign-in with a PKCE redirect to `http://localhost:<app port>/auth/callback`. The app's own local server already exists, so there is no new listener to add. The native window (WebView2) can also host it.
4. The refresh token is kept in `settings.json` in the data folder (the existing mechanism, same as the Blue Alliance key). Plain text on disk is acceptable for a low-value token but should be noted; Windows Credential Manager is the upgrade.
5. The admin page: a small web page (not in the app) that lists pending teams. Both of you are admins in `profiles.role`; either can approve (the "and / or" question: **either** can approve, and every approval is logged with who did it).

## Sync behaviour in the app

New module `app/sync.py`, a background thread started with the server, nothing on the critical path. All network failures are swallowed and retried later; the app behaves exactly as today when offline or signed out.

**Pull** (on start, then every ~15 minutes, and when the match list opens):
1. Ask for `best_bundles` newer than the last sync time (stored in settings).
2. For each match the user does **not** have, or has with a lower-ranked bundle, download and unpack into `runs/<key>/`.
3. Never overwrite a run the user made themselves unless the downloaded bundle ranks higher and the user has agreed (default: never overwrite; keep the local one).
4. Mark pulled runs with `"source": "network"` and the bundle id inside `run_meta.json`, so they are never pushed back.

**Push** (when a job finishes in `Jobs._run`): if sync and "share my matches" are on, the match has a real Blue Alliance key, and passes the local sanity check, build the bundle and upload it. Retries are queued in `<data>/app/outbox/`.

**Gaps in the match list**: `Library.matches()` already returns `done`; add `available_online` from the index so the UI can show three states: done here, downloadable, nobody has it (needs processing).

**Skip the work**: `Jobs.add` drops any match that was just pulled; the Match directory page offers "get shared matches" before "process".

## Uploaded videos (the hard case)

An upload has the key `2026u<hex>_qm1` and no event. Options, in order of effort:
1. **v1**: not shared. Only matches processed from a real Blue Alliance key are pushed.
2. **v2**: after processing, the app proposes the real match: look in `manifest.db` for matches of that year whose six teams equal `run_meta.schedule` (it already has the teams read from the scoreboard). One match found: offer "Is this 2026casj Qual 12?" and, on yes, push under that key. Several or none: don't share.

Both keep the user in control. Never publish an upload under a guessed key silently, because a wrong key would poison the real match.

## Trust, quality and abuse

- **Client check** before upload: `eval/sanity.py` metrics, a minimum share of identified robot-time, six teams equal to the real match's six teams from the manifest, positions inside the field, and the bundle's `season` matching the key's year.
- **Server check** when a bundle arrives (a Supabase Edge Function or a database function): schema version known, file sizes in range, `run_meta.schedule` equals the stored teams for that match key, parquet readable, positions inside the field, hash matches. Fails go to `rejected` with a reason; passes go to `accepted`.
- **Ranking** keeps only the best bundle visible as the "best"; older ones are kept (so a bad new bundle can be rolled back by an admin).
- **Abuse**: rate limit per user; only approved teams can write; admins can block a team and hide all its bundles.
- Closed beta limits the damage a bad actor can do, because every account is a known team.

## Terms and wording to change

- Usage note shown at sign-up and in Settings: *You share the tracking data (robot positions, team numbers, score as read, analytics). You do not share videos. Data comes with no guarantee of accuracy.* Add that Blue Alliance data is used under its terms.
- Remove or soften "Nothing is uploaded" in: `app/ui.html` (guide, footer, drop zone), `app/README.md`, `README.md`, `packaging/README-WINDOWS.txt`. Footer becomes "VIDEOS NEVER LEAVE THIS COMPUTER". Sharing starts **off** until the user signs in and chooses it.

## Build order

1. **Measure**: build a bundle from 10 real runs; record sizes and confirm the app shows a pulled folder correctly (copy a bundle into a fresh data folder and open it). No network needed. This also confirms what is hidden for pulled matches (video, camera check).
2. Add `schema_version`, `app_version`, `pipeline`, `quality` to `run_meta.json`; strip `video` and `git` at export.
3. Supabase project: tables, `best_bundles` view, row-level security, storage bucket. Test with SQL before any app code.
4. `app/sync.py` with sign-in, pull, push. Settings page: account, share toggle, last sync.
5. UI: three-state match list, "pulled" badge, hide video and camera check for pulled matches, wording changes.
6. Admin page for approving teams.
7. Invite Crabbots and Copperheads; watch for a month; then open the waitlist.
8. Later: uploaded-video matching (v2), Windows Credential Manager for tokens, moving bundles to R2 if costs require it.

## Tests to write with it

- Bundle round trip: export a run, import into a fresh `runs/`, and `Library.samples`, `score`, `match_summary` match the original.
- A bundle with a local path in `run_meta.json` is rejected or cleaned.
- Ranking: higher pipeline beats higher quality; ties go to newer.
- Offline: with no network, every `Library` and server route behaves exactly as before.
- Pulled run is never pushed.

## Open questions

1. **Bundle size**: answered, about 1.1 MB. No further slimming needed.
2. **Re-processing**: when the tracker improves, how do users learn their old reads are outdated? Probably a "newer version of this match is available" badge from the `pipeline` ranking, never automatic.
3. **Sanity check on the server**: `eval/sanity.py` needs columns the slimmed bundle drops (`video_t_s`, `reacquired`). Either keep those few columns, or compute the speed check from `match_time_s` (it is there). Decide after the size measurement.
4. **Event coverage**: `Library.events()` lists only events in the local `manifest.db`. A pulled match from an event the user's manifest lacks still appears under Results but not in the event lists. Probably acceptable; the manifest can also be shared later.
5. **Which season fields exist locally**: a bundle for a season with no `config/fields/<year>.yaml` can't be displayed (`on_field` is false). Sync should only pull seasons the installed app supports.
6. **Windows packaging**: no new library is required if the Supabase REST endpoints are called with `requests` (already shipped). Avoid `supabase-py` to keep the installer unchanged.
7. **Who is liable for what is uploaded**: the usage note covers tracking data; confirm no Blue Alliance or FIRST terms are broken by republishing derived positions. Low risk, but check the Blue Alliance API terms once.

## Update 2026-12-19: Upload now picks a real match (settles the "uploads have no real key" problem)

Decision (Sam, 2026-12-19): the Upload page asks for the competition and the match, so every upload gets a real Blue Alliance key and can be shared.

What changed
- `app/ui.html` Upload page: step 3 is a searchable competition box (a `<datalist>` of `Event name (2026xxxx)`), step 4 a match `<select>` (Qual 1.., then Eighth/Quarter/Semi/Final). The Name field and the six-team grid are gone; "match starts at" stays for videos with no scoreboard clock. Submitting calls the existing `/api/import` with the chosen match key.
- `app/library.py` `events(year, every=False)`: with `every` it lists all events that have matches, not only those with a stream video. `app/server.py` passes it from `/api/events?year=..&all=1`.
- `app/jobs.py` `add_own`: a match with a real key skips the "teams" (read from scoreboard) step; its teams come from the schedule. Made-up `2026uXXXXXX_qm1` uploads still read them.
- Test added in `app/test_app.py`. The old `/api/upload` route and `Library.new_upload` are now unused (still tested); delete when sure they are not wanted.

Resulting flow
Upload with a picked match -> process -> `Sync.shareable` accepts it (real key, in the match list, teams match the schedule, placed on the field) -> pushed -> auto-check Edge Function `review-bundle` -> others see it as "online" for that key and pull it.

Known gaps
- Events have no week/district column; the list shows name and key only.
- A picked match uses the event's shared camera setup, not one of its own; a different angle at an already-set-up event reuses it.
- Re-uploading to a match that already has results re-processes it with no warning.
- Not yet exercised end to end in the real app (first real share test still pending).
