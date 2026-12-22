-- Run once as the project database owner. Fail without altering an existing schema.
begin;
create table public.profiles (
  id uuid primary key references auth.users(id) on delete cascade,
  full_name text not null default '',
  email text,
  avatar_url text,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);
alter table public.profiles enable row level security;
revoke all on public.profiles from public, anon, authenticated;
grant select on public.profiles to authenticated;
create policy read_own_profile on public.profiles for select to authenticated
  using ((select auth.uid()) = id);

-- Only Supabase Auth writes. Never use editable metadata for authorization.
create function public.analyst_sync_profile() returns trigger
language plpgsql security definer set search_path = '' as $$
begin
  insert into public.profiles(id, full_name, email, avatar_url, created_at)
  values (new.id, left(coalesce(new.raw_user_meta_data->>'full_name',
    new.raw_user_meta_data->>'name',''),100), new.email,
    coalesce(new.raw_user_meta_data->>'avatar_url',new.raw_user_meta_data->>'picture'),
    coalesce(new.created_at,now()))
  on conflict(id) do update set full_name=excluded.full_name,
    email=excluded.email, avatar_url=excluded.avatar_url, updated_at=now();
  return new;
end;
$$;
revoke execute on function public.analyst_sync_profile() from public, anon, authenticated;
create trigger analyst_sync_profile after insert or update of email, raw_user_meta_data
on auth.users for each row execute function public.analyst_sync_profile();

insert into public.profiles(id, full_name, email, avatar_url, created_at)
select id, left(coalesce(raw_user_meta_data->>'full_name',raw_user_meta_data->>'name',''),100),
 email, coalesce(raw_user_meta_data->>'avatar_url',raw_user_meta_data->>'picture'),
 coalesce(created_at,now()) from auth.users on conflict(id) do nothing;
commit;
