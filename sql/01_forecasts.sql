-- Langkah 1: Jalankan file ini lebih dulu sebelum 02_forecast_items.sql.
-- Catatan: `cascade` membersihkan skema lama / child bila reset ulang.
drop table if exists public.forecasts cascade;

create table public.forecasts (
  id bigint generated always as identity primary key,
  origin_date date not null unique,
  as_of_date date not null,
  horizon_days integer not null default 7,
  model_version text not null,
  generated_at timestamptz not null default now()
);

create index idx_forecasts_origin on public.forecasts (origin_date desc);

alter table public.forecasts enable row level security;
grant usage on schema public to service_role;
grant all on table public.forecasts to service_role;
grant usage, select on all sequences in schema public to service_role;
-- Tidak ada policy publik anon: akses dilakukan server-to-server via SUPABASE_SERVICE_ROLE_KEY.
