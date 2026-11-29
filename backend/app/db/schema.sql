create extension if not exists vector;

create table if not exists chunks (
    id              text primary key,
    source          text not null,          -- docs page, e.g. tutorial/path-params.md
    url             text not null,          -- citation link with heading anchor
    heading_path    text[] not null,
    content         text not null,
    content_hash    text not null,
    has_code        boolean not null default false,
    position        int not null default 0,   -- order of the chunk within its page
    embedding       vector(768) not null,
    embedding_model text not null,          -- provider/model@dims: never mix models in one index
    tsv             tsvector generated always as (to_tsvector('english', content)) stored
);

create index if not exists chunks_embedding_hnsw on chunks using hnsw (embedding vector_cosine_ops);
create index if not exists chunks_tsv_gin on chunks using gin (tsv);
create index if not exists chunks_source_idx on chunks (source);

-- Added after the first load; safe to rerun.
alter table chunks add column if not exists position int not null default 0;
create index if not exists chunks_source_position_idx on chunks (source, position);

