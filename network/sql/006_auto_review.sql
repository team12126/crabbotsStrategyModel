-- APPLIED to the Supabase project as migration network_006_auto_review (2026-12-18).
-- A file arriving in the bundles bucket calls the review-bundle Edge Function (network/edge/review-bundle/index.ts),
-- which calls review_bundle() from 005. A job every 5 minutes retries bundles still pending after 3 minutes.
create extension if not exists pg_net with schema extensions;
create extension if not exists pg_cron;

create function call_review_bundle(p text) returns void
language plpgsql security definer set search_path = public, extensions as $$
begin
  perform net.http_post(
    url := 'https://ncfkxqxltzqreplpjbch.supabase.co/functions/v1/review-bundle',
    headers := '{"Content-Type": "application/json"}'::jsonb,
    body := jsonb_build_object('path', p),
    timeout_milliseconds := 20000);
end $$;
revoke execute on function call_review_bundle(text) from public, anon, authenticated;

create function on_bundle_file() returns trigger
language plpgsql security definer set search_path = public, extensions as $$
begin
  if new.bucket_id = 'bundles' then
    perform call_review_bundle(new.name);
  end if;
  return new;
end $$;
revoke execute on function on_bundle_file() from public, anon, authenticated;

create trigger bundle_file_arrived after insert on storage.objects
  for each row execute function on_bundle_file();

create function sweep_pending_bundles() returns void
language plpgsql security definer set search_path = public, extensions as $$
declare r record;
begin
  for r in select storage_path from bundles
           where status = 'pending' and created_at < now() - interval '3 minutes' and created_at > now() - interval '7 days'
           limit 50 loop
    perform call_review_bundle(r.storage_path);
  end loop;
end $$;
revoke execute on function sweep_pending_bundles() from public, anon, authenticated;

select cron.schedule('sweep-pending-bundles', '*/5 * * * *', 'select public.sweep_pending_bundles()');
