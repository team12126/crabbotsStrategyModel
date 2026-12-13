-- Who may do what. The app only ever carries the public (anon) key, so this file IS the security.
-- Rules: only users of an approved team read shared data; users write only their own pending bundles;
-- only admins (and the service key used by the server check) change a status.

-- ---- helpers (security definer, so a policy can ask about profiles and teams without recursing) -------------------
create function is_admin() returns boolean language sql stable security definer set search_path = public as $$
  select exists (select 1 from profiles where user_id = auth.uid() and role = 'admin') $$;

create function my_team() returns int language sql stable security definer set search_path = public as $$
  select team_number from profiles where user_id = auth.uid() $$;

create function team_ok(n int) returns boolean language sql stable security definer set search_path = public as $$
  select exists (select 1 from teams where number = n and status = 'approved') $$;

create function is_approved() returns boolean language sql stable security definer set search_path = public as $$
  select coalesce(team_ok(my_team()), false) $$;

-- ---- sign-up and admin actions (the only way to write teams and profiles) ------------------------------------------
-- A person asks for a team. A new team starts as pending; a team that exists keeps its status. Whoever signs up
-- first stays on the team they chose: changing team is an admin job.
create function request_access(team int, display_name text default null) returns text
language plpgsql security definer set search_path = public as $$
begin
  if auth.uid() is null then raise exception 'sign in first'; end if;
  insert into teams (number) values (team) on conflict do nothing;
  insert into profiles (user_id, team_number, display_name) values (auth.uid(), team, display_name)
    on conflict (user_id) do update set display_name = excluded.display_name;
  return (select status from teams where number = my_team());
end $$;

create function set_team_status(team int, new_status text) returns void
language plpgsql security definer set search_path = public as $$
begin
  if not is_admin() then raise exception 'admins only'; end if;
  if new_status not in ('pending', 'approved', 'blocked') then raise exception 'unknown status'; end if;
  update teams set status = new_status, approved_by = case when new_status = 'approved' then auth.uid() end
    where number = team;
  if not found then raise exception 'no such team'; end if;
  insert into audit (actor, action, detail) values (auth.uid(), 'team_' || new_status, jsonb_build_object('team', team));
end $$;

-- A user may not upload more than 200 bundles an hour.
create function bundles_rate_limit() returns trigger language plpgsql security definer set search_path = public as $$
begin
  if (select count(*) from bundles where user_id = new.user_id and created_at > now() - interval '1 hour') >= 200 then
    raise exception 'too many uploads, try again later';
  end if;
  return new;
end $$;
create trigger bundles_rate_limit before insert on bundles for each row execute function bundles_rate_limit();

-- ---- grants: nothing by default; row-level security then narrows what is granted ------------------------------------
revoke all on teams, profiles, matches, pipelines, bundles, audit from anon, authenticated;
revoke execute on all functions in schema public from public, anon;
grant select on teams, profiles, matches, pipelines, audit to authenticated;
grant insert, update, delete on matches, pipelines to authenticated;          -- admins only, by policy
grant select on bundles to authenticated;
grant insert (id, match_key, team_number, pipeline, schema_version, app_version, quality, fixed, bytes, sha256, storage_path)
  on bundles to authenticated;                                                -- never status: it starts as pending; the app picks the id, as the file path contains it
grant update (status, reject_reason) on bundles to authenticated;             -- admins only, by policy
grant execute on function request_access(int, text), set_team_status(int, text), is_admin(), my_team(), is_approved(),
  team_ok(int) to authenticated;

-- ---- row-level security --------------------------------------------------------------------------------------------
alter table teams     enable row level security;
alter table profiles  enable row level security;
alter table matches   enable row level security;
alter table pipelines enable row level security;
alter table bundles   enable row level security;
alter table audit     enable row level security;

create policy teams_read    on teams    for select to authenticated using (is_admin() or number = my_team());
create policy profiles_read on profiles for select to authenticated using (is_admin() or user_id = auth.uid());
create policy audit_read    on audit    for select to authenticated using (is_admin());

create policy matches_read    on matches   for select to authenticated using (is_admin() or is_approved());
create policy matches_write   on matches   for all    to authenticated using (is_admin()) with check (is_admin());
create policy pipelines_read  on pipelines for select to authenticated using (is_admin() or is_approved());
create policy pipelines_write on pipelines for all    to authenticated using (is_admin()) with check (is_admin());

-- Shared data: accepted bundles of approved teams (blocking a team hides all of its bundles at once, unblocking
-- brings them back). Everyone also sees their own; admins see all.
create policy bundles_read on bundles for select to authenticated using (
  is_admin() or user_id = auth.uid() or (status = 'accepted' and is_approved() and team_ok(team_number)));
create policy bundles_insert on bundles for insert to authenticated with check (
  user_id = auth.uid() and team_number = my_team() and is_approved() and status = 'pending');
create policy bundles_review on bundles for update to authenticated using (is_admin()) with check (is_admin());

-- ---- storage: a private bucket, files tied to their bundle row -----------------------------------------------------
insert into storage.buckets (id, name, public) values ('bundles', 'bundles', false) on conflict do nothing;

create policy bundle_files_read on storage.objects for select to authenticated using (
  bucket_id = 'bundles' and (is_admin() or exists (
    select 1 from bundles b where b.storage_path = objects.name and (b.user_id = auth.uid()
      or (b.status = 'accepted' and is_approved() and team_ok(b.team_number))))));
-- Upload only after your own pending row exists for that exact path, so nobody can write anywhere else.
create policy bundle_files_write on storage.objects for insert to authenticated with check (
  bucket_id = 'bundles' and exists (
    select 1 from bundles b where b.storage_path = objects.name and b.user_id = auth.uid() and b.status = 'pending'));
