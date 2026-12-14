-- The server check, database half (run after 001-004). NOT applied to the Supabase project yet: review it first.
--
-- An Edge Function (not written yet) runs when a bundle's file arrives. It downloads the file with the service key,
-- computes its sha256, opens it, reads run_meta.json's schedule, and calls review_bundle() with what it found. This
-- function then decides, in one place, whether the bundle is accepted or rejected, and writes why. Until the Edge
-- Function exists an admin accepts bundles by hand (update bundles set status = 'accepted' where id = ...).
-- Only the service key may call it: signed-in users cannot, so nobody can accept their own bundle.

create function review_bundle(bundle uuid, file_sha text, red int[], blue int[]) returns text
language plpgsql security definer set search_path = public as $$
declare
  b   bundles;
  m   matches;
  why text;
begin
  select * into b from bundles where id = bundle for update;
  if not found then raise exception 'no such bundle'; end if;
  if b.status <> 'pending' then return b.status; end if;          -- decided already (an admin may have done it)

  select * into m from matches where match_key = b.match_key;
  if b.schema_version <> 1 then
    why := 'unknown schema version';
  elsif file_sha is distinct from b.sha256 then
    why := 'the file does not match its recorded hash';
  elsif cardinality(red) <> 3 or cardinality(blue) <> 3 then
    why := 'the bundle does not list three teams a side';
  elsif not found then
    return 'pending';                                              -- the match is not in `matches`: cannot be checked yet; an admin adds it, then it is run again
  elsif (select array_agg(t order by t) from unnest(red) t) is distinct from (select array_agg(t order by t) from unnest(m.red) t)
     or (select array_agg(t order by t) from unnest(blue) t) is distinct from (select array_agg(t order by t) from unnest(m.blue) t) then
    why := 'the teams are not the real match''s teams';
  end if;

  update bundles set status = case when why is null then 'accepted' else 'rejected' end, reject_reason = why where id = bundle;
  insert into audit (actor, action, detail)
    values (null, 'bundle_' || case when why is null then 'accepted' else 'rejected' end, jsonb_build_object('bundle', bundle, 'why', why));
  return case when why is null then 'accepted' else 'rejected' end;
end $$;

-- New functions in Supabase are callable by everyone by default: take that away, give it to the service key only.
revoke execute on function review_bundle(uuid, text, int[], int[]) from public, anon, authenticated;
grant execute on function review_bundle(uuid, text, int[], int[]) to service_role;
