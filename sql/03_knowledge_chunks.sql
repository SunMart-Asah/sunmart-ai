create extension if not exists vector;

create table if not exists public.knowledge_chunks (
  id bigint generated always as identity primary key,
  source_file text not null,
  section_title text not null,
  chunk_index integer not null default 0,
  content text not null,
  embedding vector(768) not null,
  updated_at timestamptz not null default now()
);

create index if not exists idx_knowledge_chunks_source on public.knowledge_chunks (source_file);
create index if not exists idx_knowledge_chunks_embedding
  on public.knowledge_chunks using hnsw (embedding vector_cosine_ops);

alter table public.knowledge_chunks enable row level security;
grant usage on schema public to service_role;
grant all on table public.knowledge_chunks to service_role;
grant usage, select on all sequences in schema public to service_role;

create or replace function public.match_knowledge(
  query_embedding vector(768),
  match_count integer default 4,
  match_threshold double precision default 0.35
)
returns table (
  id bigint,
  source_file text,
  section_title text,
  content text,
  similarity double precision
)
language sql
stable
as $$
  select
    kc.id,
    kc.source_file,
    kc.section_title,
    kc.content,
    1 - (kc.embedding <=> query_embedding) as similarity
  from public.knowledge_chunks kc
  where 1 - (kc.embedding <=> query_embedding) >= match_threshold
  order by kc.embedding <=> query_embedding
  limit match_count;
$$;

grant execute on function public.match_knowledge(vector(768), integer, double precision) to service_role;