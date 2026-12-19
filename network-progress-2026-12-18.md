# Progress, 2026-12-18

Branch `network-sharing`. **Nothing from today is committed.** Follows `network-night-summary-2026-12-14.md`; the standing status for
the next agent is still `network.md` ("Start here"), which does not yet mention today's changes.

## Done today

### App
- **Network page** (`app/ui.html`): its own sidebar entry under a "Share" heading, below Review. It replaces the Sharing box in Settings.
  - Signed out: team number, email and one button, "Email me a sign-in link".
  - Signed in: six counters (matches saved, teams seen, on the network, received, shared by you, waiting to send), account details,
    the two switches ("Get matches other teams shared", "Share my matches"), Sign out, and a Sync now button.
  - First visit shows a short pop-up (what the network is; videos never leave the computer, only results). Remembered in the browser's
    local storage under `scout-net-intro`. It replaces the grey note text.
  - The page asks the server again every 2 seconds, but only while it waits for the sign-in link or a sync, only while the page is open,
    and it stops after about 5 minutes. This fixes "I had to click to another tab before it updated".
- **Google sign-in removed** (`app/sync.py`, `app/server.py`, UI). Only the email link works; asking for a provider is refused.
- **Counters** (`app/sync.py`): `status()` now returns `got_total`, `sent_total` (kept in settings as `net_got` / `net_sent`, cleared on
  sign-out, counted from now on) and `available` (matches in the last pull's index).
- Tests: `test_google_sign_in...` became `test_only_the_email_link_signs_in_and_bad_input_is_refused`. The 43 network tests passed
  before the pop-up change; the 30 in `app/` passed after it.

### Supabase (project `ncfkxqxltzqreplpjbch`), applied through the Supabase tools
- **`network_005_review_bundle`**: `review_bundle()`, callable by the service key only (checked: not `anon`, not `authenticated`).
- **`matches` table filled**: 36,239 rows (seasons 2025 and 2026, all three a side), loaded from the local `manifest.db` using Sam's own
  admin session (only admins can write that table). So bundles no longer sit pending for want of a schedule.
- **`network_006_auto_review`** (`network/sql/006_auto_review.sql`): `pg_net` and `pg_cron` on; a trigger on `storage.objects`
  (bucket `bundles`) calls the Edge Function the moment a file arrives; `sweep_pending_bundles()` runs every 5 minutes and retries
  anything pending for over 3 minutes (up to 7 days old, 50 at a time). The helper functions are not callable through the API.
- **Edge Function `review-bundle`** (`network/edge/review-bundle/index.ts`, no JWT): finds the bundle by storage path, downloads the file,
  hashes it, reads only `run_meta.json` (size-capped) and calls `review_bundle`. A file for a different match, or an unreadable zip,
  gets no teams and so is rejected. It decides from facts it fetches itself, so calling it again is harmless. No Supabase CLI or Deno was needed.
- Security advisors: `review_bundle` is not flagged. The six "signed-in users can run a SECURITY DEFINER function" warnings are the
  functions the app and the row-level security rules use on purpose (`is_admin`, `is_approved`, `my_team`, `request_access`,
  `set_team_status`, `team_ok`). The leaked-password warning does not apply (email link only). Performance notes are minor.

### Checked
- Sign-in by email link works; the team 12126 account is approved and is admin; the dashboard shows.
- Wiring test of the auto-check: a fake bundle row and a fake storage entry made the trigger fire and the function run and look up the
  row (it answered "file not there yet", as it should). The fake row was deleted.
- **Not tested: the file-reading step with a real bundle.** The sign-in session in `C:\Users\Sam\frctrack_test` was gone when I tried
  to upload a synthetic bundle.

## Found today: sharing has no way in from the app
Sharing only uploads matches with a **real Blue Alliance match key** (such as `2026alhu_qm1`). Uploaded videos get keys like
`2026u249521_qm1` and are never shared. The only way to get a keyed match was the **match directory** (season, event, tick matches,
process), and commit `dfb2b1c` (by bournechoi4353, 2026-12-12, "one Upload page ...") removed it. That commit gives no reason, and its
README still lists the directory. The server routes `/api/events`, `/api/matches` and job adding (`jobs.add`) are still there, and
`manifest.db` has video ids for 17,849 of 18,372 matches of 2026 (none downloaded).

I told Sam to go to Results and pick an event, which was wrong: Results only lists processed matches.

**Decision pending** (Sam is asking the friend, and they meet 2026-12-19 around 10 a.m.):
1. Restore a small match picker (season, event, tick, Process). Recommended.
2. Optional real-match fields on Upload, so a recording of a real match gets its real key (teams must be checked against the schedule).
3. A one-command test that queues a real key, only to prove upload and auto-check end to end.

## Data folders, to avoid confusion
- `C:\Users\Sam\Crabbots Scout data`: the installed app's data. 10 processed matches (all uploaded, `2026u...` keys), the models and `manifest.db`.
- `C:\Users\Sam\frctrack_test`: a scratch folder from running from source with `FRCTRACK_DATA` set. Where the sign-in was kept.
- `config.yaml` points at `Y:\crabbotsAI\...`, which does not exist on this computer. From source, set `$env:FRCTRACK_DATA` first.

## Still to do
- Real share test once a keyed match can be processed (then check `bundles.status` flips to `accepted` by itself, and the Shared-by-you counter).
- Co-founder: pull the repo, sign up with team 12126, then Sam or I set `profiles.role = 'admin'` for them.
- Commit the uncommitted work (Sam is doing this): `network/sql/006_auto_review.sql`, `network/edge/`, this file, and the changes to
  `app/ui.html`, `app/sync.py`, `app/server.py`, `app/test_sync.py`, `app/README.md`.
- Optional: delete the fake empty object `2025/2025alhu/2025alhu_f1m1/00000000-0000-4000-8000-000000000001.zip` in Supabase Storage,
  bucket `bundles` (SQL cannot delete from storage).
- Later: update `network.md` "Start here"; a rebuilt `.exe` for other teams; sponsor for the paid plan and the Copperheads rollout (set aside for now).
