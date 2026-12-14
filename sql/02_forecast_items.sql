-- Langkah 2: Jalankan setelah 01_forecasts.sql selesai dibuat.
drop table if exists public.forecast_items;

create table public.forecast_items (
  forecast_id bigint not null references public.forecasts (id) on delete cascade,
  sku_id text not null,
  item_name text null,
  category text null,
  tier text not null check (tier in ('A', 'B', 'C')),
  demand_class text not null,
  status text not null check (status in ('ok', 'tidak_menentu', 'riwayat_kurang', 'tidak_laku_30_hari')),
  forecast_7d double precision null,
  sold_days_56 integer not null,
  qty_56 double precision not null,
  max_weekly_qty_8w double precision not null,
  last_sale_date date null,
  primary key (forecast_id, sku_id)
);

create index idx_forecast_items_filter on public.forecast_items (forecast_id, tier, status);
create index idx_forecast_items_sku on public.forecast_items (forecast_id, sku_id);

alter table public.forecast_items enable row level security;
grant all on table public.forecast_items to service_role;
-- Tidak ada policy publik anon: akses dilakukan server-to-server via SUPABASE_SERVICE_ROLE_KEY.
