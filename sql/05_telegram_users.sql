create table if not exists public.telegram_users (
  chat_id text primary key,
  role text not null check (role in ('admin', 'user')),
  label text,
  added_by text,
  created_at timestamptz not null default now()
);

create index if not exists idx_telegram_users_role
  on public.telegram_users (role, created_at desc);

alter table public.telegram_users enable row level security;
grant usage on schema public to service_role;
grant all on table public.telegram_users to service_role;
