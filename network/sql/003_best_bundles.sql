-- The app only ever pulls from this: one accepted bundle per match. Ranking: higher pipeline generation, then
-- quality, then newer. Older bundles stay in `bundles`, so an admin can roll a bad one back by rejecting it.
-- security_invoker: the view obeys the caller's row-level security, so a user outside an approved team sees nothing.
create view best_bundles with (security_invoker = true) as
select distinct on (b.match_key) b.*, coalesce(p.generation, 0) as generation
from bundles b left join pipelines p on p.name = b.pipeline
where b.status = 'accepted'
order by b.match_key, coalesce(p.generation, 0) desc, b.quality desc, b.created_at desc;

revoke all on best_bundles from anon, authenticated;
grant select on best_bundles to authenticated;
