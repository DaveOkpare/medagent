-- Everything a doctor writes is tagged with how it came to exist (`origin`), and a doctor can now
-- add messages to a conversation. Run once, after 0001, in the Supabase SQL editor.
--
--   clinician_edit   a correction linked to an original (record_edits.entity_type + entity_key)
--   clinician_added  something new with no original: a criterion, a message

alter table public.record_edits add column origin text not null default 'clinician_edit';
alter table public.custom_criteria add column origin text not null default 'clinician_added';

create table public.added_turns (
  id text not null,
  session_key text not null,
  seq integer not null,
  turn_index integer not null,
  after_turn_index integer not null,
  segment_id text not null,
  role text not null,
  content text not null,
  reason text not null,
  origin text not null default 'clinician_added',
  user_id text not null,
  rater_id text not null,
  created_at text not null,
  updated_at text not null,
  primary key (id)
);

create index added_turns_session_key_idx on public.added_turns (session_key);

alter table public.added_turns enable row level security;
