-- APPLIED to the Supabase project as migration network_007_open_teams (2026-12-19).
-- Every team that signs up is approved at once. Blocking still works: set_team_status(team, 'blocked') hides its data,
-- and request_access never un-blocks it.
alter table teams alter column status set default 'approved';
update teams set status = 'approved' where status = 'pending';
