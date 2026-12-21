-- Validation platform schema. Mirrors eval-app/src/lib/store/schema.ts, which a test checks.
-- Run in the Supabase SQL editor (or `supabase db push`). Safe to run once on an empty project.
--
-- Access model: the Next.js server talks to Postgres with the service-role key, which bypasses
-- row level security, and applies the app's own role checks. RLS below exists so that the public
-- anon key, which ships to browsers, can read or write almost nothing directly.

create table public.profiles (
  id text not null,
  rater_id text not null,
  email text not null,
  full_name text not null,
  role text not null,
  engineer_view boolean not null default false,
  created_at text not null,
  primary key (id),
  unique (rater_id),
  unique (email)
);

alter table public.profiles enable row level security;

create table public.patients (
  patient_id text not null,
  cohort text not null,
  name text not null,
  age integer,
  sex text,
  nationality text,
  tier text,
  data jsonb not null,
  imported_at text not null,
  primary key (patient_id)
);

alter table public.patients enable row level security;

create table public.encounters (
  patient_id text not null,
  event_index integer not null,
  offset_days double precision,
  setting text,
  severity text,
  linked_condition text,
  data jsonb not null,
  primary key (patient_id, event_index)
);

alter table public.encounters enable row level security;

create table public.conversations (
  session_key text not null,
  patient_id text not null,
  session_id text not null,
  is_fixture boolean not null default false,
  turn_count integer not null,
  segment_count integer not null,
  themes jsonb not null,
  record jsonb not null,
  imported_at text not null,
  primary key (session_key)
);

create index conversations_patient_id_idx on public.conversations (patient_id);

alter table public.conversations enable row level security;

create table public.record_edits (
  id text not null,
  scope text not null,
  entity_type text not null,
  entity_key text not null,
  field text not null,
  original jsonb not null,
  edited jsonb not null,
  reason text not null,
  user_id text not null,
  rater_id text not null,
  created_at text not null,
  primary key (id)
);

create index record_edits_scope_idx on public.record_edits (scope);
create index record_edits_entity_type_entity_key_idx on public.record_edits (entity_type, entity_key);
create index record_edits_user_id_idx on public.record_edits (user_id);

alter table public.record_edits enable row level security;

create table public.validations (
  scope text not null,
  entity_type text not null,
  entity_key text not null,
  user_id text not null,
  rater_id text not null,
  status text not null,
  comment text not null,
  updated_at text not null,
  primary key (entity_type, entity_key, user_id)
);

create index validations_scope_idx on public.validations (scope);
create index validations_entity_type_entity_key_idx on public.validations (entity_type, entity_key);

alter table public.validations enable row level security;

create table public.assignments (
  session_key text not null,
  user_id text not null,
  assigned_by text,
  assigned_at text not null,
  primary key (session_key, user_id)
);

create index assignments_user_id_idx on public.assignments (user_id);

alter table public.assignments enable row level security;

create table public.turn_ratings (
  session_key text not null,
  user_id text not null,
  turn_index integer not null,
  criterion_id text not null,
  rater_id text not null,
  side text not null,
  weight integer not null,
  verdict text not null,
  comment text not null,
  created_at text not null,
  updated_at text not null,
  primary key (session_key, user_id, turn_index, criterion_id)
);

create index turn_ratings_session_key_idx on public.turn_ratings (session_key);

alter table public.turn_ratings enable row level security;

create table public.submissions (
  session_key text not null,
  user_id text not null,
  rater_id text not null,
  submitted_at text not null,
  primary key (session_key, user_id)
);

alter table public.submissions enable row level security;

create table public.custom_criteria (
  id text not null,
  session_key text not null,
  seq integer not null,
  turn_index integer not null,
  segment_id text not null,
  side text not null,
  category text not null,
  title text not null,
  match_criteria text not null,
  weight integer not null,
  user_id text not null,
  rater_id text not null,
  created_at text not null,
  updated_at text not null,
  primary key (id)
);

create index custom_criteria_session_key_idx on public.custom_criteria (session_key);

alter table public.custom_criteria enable row level security;

create table public.counters (
  name text not null,
  value integer not null,
  primary key (name)
);

alter table public.counters enable row level security;

-- Atomic counter used for rater ids and custom-criterion numbers.
create function public.next_sequence(sequence_name text) returns integer
language sql
security definer
set search_path = public
as $$
  insert into public.counters (name, value) values (sequence_name, 1)
  on conflict (name) do update set value = public.counters.value + 1
  returning value;
$$;

revoke all on function public.next_sequence(text) from public, anon, authenticated;
grant execute on function public.next_sequence(text) to service_role;

-- Policies. Signed-in users (JWTs from Supabase Auth) may read the shared clinical record and
-- their own working data. Nothing is writable with the anon key. `conversations` has no policy
-- on purpose: its records contain engineer-only criteria, so only the server may read them.
create policy "read patients" on public.patients for select to authenticated using (true);
create policy "read encounters" on public.encounters for select to authenticated using (true);
create policy "read edits" on public.record_edits for select to authenticated using (true);
create policy "read own profile" on public.profiles for select to authenticated using (id = auth.uid()::text);
create policy "read own validations" on public.validations for select to authenticated using (user_id = auth.uid()::text);
create policy "read own assignments" on public.assignments for select to authenticated using (user_id = auth.uid()::text);
create policy "read own ratings" on public.turn_ratings for select to authenticated using (user_id = auth.uid()::text);
create policy "read own submissions" on public.submissions for select to authenticated using (user_id = auth.uid()::text);
create policy "read own criteria" on public.custom_criteria for select to authenticated using (user_id = auth.uid()::text);
