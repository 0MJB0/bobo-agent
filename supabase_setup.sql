-- Run this once in the Supabase SQL Editor before loading the data.

create extension if not exists vector;

create table if not exists public.documents2 (
  id        bigserial primary key,
  content   text,
  metadata  jsonb,
  embedding vector(768)
);

-- Block access via the public (anon) key; the app uses the service_role key, which bypasses RLS.
alter table public.documents2 enable row level security;

-- New Supabase projects don't auto-grant table privileges to the API roles.
grant select, insert, update, delete on public.documents2 to service_role;
grant usage, select on sequence public.documents2_id_seq to service_role;

create or replace function public.match_documents_2(
  query_embedding vector(768),
  filter jsonb default '{}'
)
returns table (
  id         bigint,
  content    text,
  metadata   jsonb,
  embedding  vector(768),
  similarity double precision
)
language sql stable
as $$
  select
    id,
    content,
    metadata,
    embedding,
    1 - (embedding <=> query_embedding) as similarity
  from public.documents2
  where metadata @> filter
  order by embedding <=> query_embedding
  limit 10;
$$;

grant execute on function public.match_documents_2(vector, jsonb) to anon, authenticated, service_role;
