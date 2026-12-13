-- Crabbots Scout network: tables. Run 001, 002, 003 in order in the Supabase SQL editor.
-- Row-level security and who may do what is in 002; the ranking view is in 003.

create table teams (
  number       int primary key check (number between 1 and 99999),
  status       text not null default 'pending' check (status in ('pending', 'approved', 'blocked')),
  requested_at timestamptz not null default now(),
  approved_by  uuid references auth.users
);

create table profiles (
  user_id      uuid primary key references auth.users on delete cascade,
  team_number  int not null references teams,
  display_name text,
  role         text not null default 'member' check (role in ('member', 'admin'))
);

-- Optional: the six teams of each real match, to list gaps and to check an upload against.
create table matches (
  match_key text primary key,
  event_key text not null,
  season    int not null,
  red       int[] not null,
  blue      int[] not null,
  check (cardinality(red) = 3 and cardinality(blue) = 3)
);

-- "Higher pipeline generation wins". The pipeline string (detector, bumper reader, tta) has no order of its own, so
-- an admin lists the ones that exist and gives each a generation. An unlisted pipeline counts as generation 0.
create table pipelines (
  name       text primary key,
  generation int not null
);

create table bundles (
  id             uuid primary key default gen_random_uuid(),
  match_key      text not null,
  user_id        uuid not null default auth.uid() references auth.users,
  team_number    int not null references teams,
  pipeline       text not null,
  schema_version int not null check (schema_version >= 1),
  app_version    text not null,
  quality        real not null check (quality between 0 and 1),
  fixed          boolean not null default false,
  bytes          int not null check (bytes between 1000 and 20000000),
  sha256         text not null check (sha256 ~ '^[0-9a-f]{64}$'),
  storage_path   text not null unique,
  status         text not null default 'pending' check (status in ('pending', 'accepted', 'rejected')),
  reject_reason  text,
  created_at     timestamptz not null default now(),
  unique (match_key, sha256),
  -- <season>/<event>/<match_key>/<id>.zip: a row can only ever point at its own file
  check (storage_path like '%/' || match_key || '/' || id || '.zip' and storage_path !~ '\.\.')
);
create index on bundles (match_key);
create index on bundles (user_id, created_at);

-- Who approved or blocked what.
create table audit (
  id     bigint generated always as identity primary key,
  at     timestamptz not null default now(),
  actor  uuid,
  action text not null,
  detail jsonb not null default '{}'
);
