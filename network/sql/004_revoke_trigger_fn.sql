-- Found by Supabase's security advisor after 001-003: the rate-limit trigger function was callable through the API.
-- (Run after 003. The other SECURITY DEFINER functions are meant to be callable by signed-in users.)
revoke execute on function bundles_rate_limit() from authenticated, anon, public;
