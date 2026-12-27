-- InjuryIndex play-money markets: run this once in Supabase (SQL Editor -> New query -> Run).
--
-- Money: 1 coin = 1 cent of contract value. A winning contract pays 100 coins.
-- Prices are stored for the YES / OVER side:  buy YES at ask, sell YES at bid;
--                                              buy NO  at 100 - bid, sell NO at 100 - ask.
-- Every change to money goes through the functions at the bottom, which run with the
-- database's own rights and check everything; users can only READ their own rows.

-- ---------------------------------------------------------------------------------------
-- Tables
-- ---------------------------------------------------------------------------------------
create table if not exists public.profiles (
  user_id    uuid primary key references auth.users (id) on delete cascade,
  username   text unique not null check (username ~ '^[A-Za-z0-9_]{3,20}$'),
  balance    numeric(12, 2) not null default 1000 check (balance >= 0),
  refills    int not null default 0,
  created_at timestamptz not null default now()
);

create table if not exists public.markets (
  id          text primary key,                 -- e.g. 7d-1629029-2026-12-27, gm-2026-1629029-16.5
  kind        text not null check (kind in ('injured_7d', 'games_missed', 'new_injuries')),
  player_id   bigint not null,
  player_name text not null,
  team        text not null,
  line        numeric,                          -- null for the 7-day Yes market
  fair        numeric(5, 2) not null,           -- model probability, in cents
  bid         numeric(5, 2) not null check (bid >= 0 and bid <= 100),
  ask         numeric(5, 2) not null check (ask >= 0 and ask <= 100 and ask >= bid),
  allow_no    boolean not null default true,    -- false: Yes-only special
  status      text not null default 'open' check (status in ('open', 'closed', 'settled')),
  outcome     smallint check (outcome in (0, 1)),   -- 1 = YES / OVER won
  opened_on   date not null,
  settles_on  date,                             -- when the result is known (approx.)
  updated_at  timestamptz not null default now()
);
create index if not exists markets_open on public.markets (status, kind);

create table if not exists public.positions (
  user_id   uuid not null references public.profiles (user_id) on delete cascade,
  market_id text not null references public.markets (id) on delete cascade,
  side      text not null check (side in ('yes', 'no')),
  qty       int not null default 0 check (qty >= 0),
  cost      numeric(12, 2) not null default 0,  -- coins paid for the contracts still held
  payout    numeric(12, 2),                     -- set when the market settles
  primary key (user_id, market_id, side)
);

create table if not exists public.trades (
  id         bigint generated always as identity primary key,
  user_id    uuid not null references public.profiles (user_id) on delete cascade,
  market_id  text not null references public.markets (id) on delete cascade,
  side       text not null check (side in ('yes', 'no')),
  qty        int not null,                      -- > 0 bought, < 0 sold
  price      numeric(5, 2) not null,
  created_at timestamptz not null default now()
);

-- ---------------------------------------------------------------------------------------
-- Row-level security: read-only access from the browser
-- ---------------------------------------------------------------------------------------
alter table public.profiles  enable row level security;
alter table public.markets   enable row level security;
alter table public.positions enable row level security;
alter table public.trades    enable row level security;

drop policy if exists "markets are public" on public.markets;
create policy "markets are public" on public.markets for select using (true);
drop policy if exists "own profile" on public.profiles;
create policy "own profile" on public.profiles for select using (auth.uid() = user_id);
drop policy if exists "own positions" on public.positions;
create policy "own positions" on public.positions for select using (auth.uid() = user_id);
drop policy if exists "own trades" on public.trades;
create policy "own trades" on public.trades for select using (auth.uid() = user_id);

revoke insert, update, delete on public.profiles, public.markets, public.positions, public.trades
  from anon, authenticated;

-- ---------------------------------------------------------------------------------------
-- New sign-up -> profile with 1,000 coins (username from the sign-up form)
-- ---------------------------------------------------------------------------------------
create or replace function public.handle_new_user() returns trigger
language plpgsql security definer set search_path = public as $$
declare
  wanted text := coalesce(new.raw_user_meta_data ->> 'username', '');
begin
  if wanted !~ '^[A-Za-z0-9_]{3,20}$' or exists (select 1 from profiles where username = wanted) then
    wanted := 'player_' || substr(replace(new.id::text, '-', ''), 1, 8);
  end if;
  insert into profiles (user_id, username) values (new.id, wanted);
  return new;
end $$;

drop trigger if exists on_auth_user_created on auth.users;
create trigger on_auth_user_created after insert on auth.users
  for each row execute function public.handle_new_user();

-- ---------------------------------------------------------------------------------------
-- Trading functions (called from the browser as RPCs)
-- ---------------------------------------------------------------------------------------
create or replace function public.trade(p_market text, p_side text, p_qty int)
returns numeric                                -- the new balance
language plpgsql security definer set search_path = public as $$
declare
  uid  uuid := auth.uid();
  m    markets%rowtype;
  pos  positions%rowtype;
  price numeric;
  bal  numeric;
  max_position constant int := 200;
begin
  if uid is null then raise exception 'Sign in to trade'; end if;
  if p_side not in ('yes', 'no') then raise exception 'Unknown side'; end if;
  if p_qty = 0 or abs(p_qty) > 100 then raise exception 'Trade between 1 and 100 contracts'; end if;

  select * into m from markets where id = p_market for share;
  if not found then raise exception 'Unknown market'; end if;
  if m.status <> 'open' then raise exception 'This market is closed'; end if;
  if p_side = 'no' and not m.allow_no then raise exception 'Only Yes is offered on this market'; end if;

  select * into pos from positions where user_id = uid and market_id = p_market and side = p_side for update;
  select balance into bal from profiles where user_id = uid for update;

  if p_qty > 0 then                                   -- BUY at our ask (or 100 - bid for NO)
    price := case when p_side = 'yes' then m.ask else 100 - m.bid end;
    if coalesce(pos.qty, 0) + p_qty > max_position then
      raise exception 'Position limit is % contracts per side', max_position;
    end if;
    if bal < price * p_qty then raise exception 'Not enough coins'; end if;
    update profiles set balance = balance - price * p_qty where user_id = uid;
    insert into positions (user_id, market_id, side, qty, cost)
      values (uid, p_market, p_side, p_qty, price * p_qty)
      on conflict (user_id, market_id, side)
      do update set qty = positions.qty + p_qty, cost = positions.cost + price * p_qty;
  else                                                -- SELL back at our bid (or 100 - ask for NO)
    price := case when p_side = 'yes' then m.bid else 100 - m.ask end;
    if coalesce(pos.qty, 0) < -p_qty then raise exception 'You only hold % contracts', coalesce(pos.qty, 0); end if;
    update profiles set balance = balance + price * (-p_qty) where user_id = uid;
    update positions set
      cost = case when qty = -p_qty then 0 else cost * (qty + p_qty)::numeric / qty end,
      qty  = qty + p_qty
      where user_id = uid and market_id = p_market and side = p_side;
  end if;

  insert into trades (user_id, market_id, side, qty, price) values (uid, p_market, p_side, p_qty, price);
  select balance into bal from profiles where user_id = uid;
  return bal;
end $$;

-- Broke? Below 10 coins with nothing open -> back to 500.
create or replace function public.claim_refill() returns numeric
language plpgsql security definer set search_path = public as $$
declare
  uid uuid := auth.uid();
  bal numeric;
begin
  if uid is null then raise exception 'Sign in first'; end if;
  select balance into bal from profiles where user_id = uid for update;
  if bal >= 10 then raise exception 'Refills are for balances under 10 coins'; end if;
  if exists (select 1 from positions p join markets m on m.id = p.market_id
             where p.user_id = uid and p.qty > 0 and m.status <> 'settled') then
    raise exception 'Wait for your open positions to settle first';
  end if;
  update profiles set balance = 500, refills = refills + 1 where user_id = uid returning balance into bal;
  return bal;
end $$;

create or replace function public.set_username(p_username text) returns text
language plpgsql security definer set search_path = public as $$
begin
  if auth.uid() is null then raise exception 'Sign in first'; end if;
  if p_username !~ '^[A-Za-z0-9_]{3,20}$' then
    raise exception 'Usernames are 3-20 letters, numbers or _';
  end if;
  update profiles set username = p_username where user_id = auth.uid();
  return p_username;
exception when unique_violation then
  raise exception 'That username is taken';
end $$;

-- Top 50 by net worth: balance + open contracts valued at what we'd pay for them now.
create or replace function public.leaderboard()
returns table (username text, net_worth numeric, refills int)
language sql security definer set search_path = public stable as $$
  select pr.username,
         round(pr.balance + coalesce(sum(case
           when m.status = 'settled' then 0
           when p.side = 'yes' then p.qty * m.bid
           else p.qty * (100 - m.ask) end), 0), 2) as net_worth,
         pr.refills
  from profiles pr
  left join positions p on p.user_id = pr.user_id and p.qty > 0
  left join markets m on m.id = p.market_id
  group by pr.user_id
  order by net_worth desc
  limit 50
$$;

-- ---------------------------------------------------------------------------------------
-- Settlement: called by the daily job with the service key only
-- ---------------------------------------------------------------------------------------
create or replace function public.settle_market(p_market text, p_outcome smallint) returns int
language plpgsql security definer set search_path = public as $$
declare
  n int;
begin
  update markets set status = 'settled', outcome = p_outcome, updated_at = now()
    where id = p_market and status <> 'settled';
  if not found then return 0; end if;
  update positions set payout = case when (side = 'yes') = (p_outcome = 1) then qty * 100 else 0 end
    where market_id = p_market and qty > 0;
  update profiles pr set balance = pr.balance + s.total
    from (select user_id, sum(payout) as total from positions
          where market_id = p_market and qty > 0 group by user_id) s
    where pr.user_id = s.user_id;
  get diagnostics n = row_count;
  return n;                                          -- accounts paid
end $$;

-- Each morning: yesterday's prices stop trading, and closed markets nobody traded are removed.
create or replace function public.roll_markets(p_today date) returns int
language plpgsql security definer set search_path = public as $$
declare
  n int;
begin
  update markets set status = 'closed', updated_at = now() where status = 'open' and opened_on < p_today;
  delete from markets m where m.status = 'closed'
    and not exists (select 1 from trades t where t.market_id = m.id)
    and not exists (select 1 from positions p where p.market_id = m.id);
  get diagnostics n = row_count;
  return n;                                          -- untraded markets removed
end $$;

revoke execute on function public.settle_market(text, smallint) from public, anon, authenticated;
revoke execute on function public.roll_markets(date) from public, anon, authenticated;
grant execute on function public.trade(text, text, int), public.claim_refill(),
  public.set_username(text) to authenticated;
grant execute on function public.leaderboard() to anon, authenticated;

-- The daily job's secret (service_role) key runs settlement and the morning roll.
grant execute on function public.settle_market(text, smallint), public.roll_markets(date) to service_role;
grant select, insert, update, delete on public.markets, public.positions, public.trades, public.profiles to service_role;

-- Read access for the website (row-level security above still limits which rows).
grant usage on schema public to anon, authenticated;
grant select on public.markets to anon, authenticated;
grant select on public.profiles, public.positions, public.trades to authenticated;

-- Tell the API to pick up the new tables straight away.
notify pgrst, 'reload schema';
