create table if not exists public.chat_messages (
  id bigint generated always as identity primary key,
  channel text not null check (channel in ('web', 'telegram')),
  session_id text not null,
  role text not null check (role in ('user', 'assistant')),
  content text not null,
  created_at timestamptz not null default now()
);

create index if not exists idx_chat_messages_session
  on public.chat_messages (channel, session_id, created_at desc, id desc);

alter table public.chat_messages enable row level security;
grant usage on schema public to service_role;
grant all on table public.chat_messages to service_role;
grant usage, select on all sequences in schema public to service_role;