-- Restricted J835 scenario reset. Only used by a dedicated, admitted Mod session.
-- 1/2: paired pickups, 3..5: locked chest, 6: backpack, 7/8: combat,
-- 9: one coin, 10..12: the same three locked chests behind a rock.
local function parse(line)
    local seed, kind, sign, dist, x, y, ticks = line:match(
        "^PREP (%w%w%w%w %w%w%w%w) (%d%d?) (%-?%d) (%d) (%d%d%d) (%d%d%d) (%d%d%d?)$"
    )
    assert(seed and not seed:find("[^A-HJ-NP-TV-Z0-46-9 ]"), "bad scenario seed")
    kind, sign, dist = tonumber(kind), tonumber(sign), tonumber(dist)
    assert(kind >= 1 and kind <= 12)
    x, y, ticks = tonumber(x), tonumber(y), tonumber(ticks)
    assert(x >= 240 and x <= 400 and x % 40 == 0)
    assert(y >= 200 and y <= 360 and y % 40 == 0)
    assert(ticks >= 70 and ticks <= 150)
    if kind == 6 then
        assert(sign == 0 and dist == 0)
    else
        assert(math.abs(sign) == 1 and dist >= 3 and dist <= 5)
        assert(math.abs(x - 320) + dist * 40 <= 200)
    end
    local key = table.concat({kind, sign, dist, x, y, ticks}, " ")
    assert(line == "PREP " .. seed .. " " .. key)
    return {seed=seed, code=key, kind=kind, dx=sign*dist*40, x=x, y=y, ticks=ticks, events={}}
end

local function check_cell(room, x, y)
    local i = room:GetGridIndex(Vector(x,y))
    local p = room:GetGridPosition(i)
    assert(p.X == x and p.Y == y and room:GetGridCollision(i) == 0)
    assert(not room:GetGridEntity(i))
    return i
end

-- Game:Spawn has an explicit last seed argument (0082fd50, 00851de0);
-- Isaac.Spawn instead draws from a process-wide stream (0080b8d0).
local function spawn(game, room, kind, variant, subtype, x, y, vy, parent)
    check_cell(room, x, y)
    local seed = (room:GetSpawnSeed() + kind*256 + variant) % 2147483646 + 1
    local e = assert(game:Spawn(kind, variant, Vector(x,y), Vector(0,vy), parent, subtype, seed))
    assert(e.Type == kind and e.Variant == variant and e.SubType == subtype)
    return e
end

local function arrange(s, game, room, player)
    local x, y, dx = s.x, s.y, s.dx
    check_cell(room, x, y)
    player.Position = Vector(x,y)
    player.Velocity = Vector(0,0)
    if s.kind <= 2 or s.kind == 9 then
        spawn(game, room, 5, 20, 1, x + dx, y, 0)
        if s.kind ~= 9 then spawn(game, room, 5, 30, 1, x - dx, y, 0) end
        if s.kind == 2 then
            -- Both sides use identical obstacles independently of the public goal.
            for _, offset in ipairs({-80, 80}) do
                local i = check_cell(room, x + offset, y)
                assert(room:SpawnGridEntity(i, 2, 0, room:GetSpawnSeed(), 0))
            end
        end
    elseif s.kind <= 5 or s.kind >= 10 then
        -- Contact: 006bef40:1219-1245 and 00726070:14-43. Also rule out
        -- the coin substitution (006b6e70) and explosion bypass (006c3060).
        assert(not player:HasGoldenKey() and player:GetNumKeys() == 0)
        assert(not player:HasTrinket(19, false) and player:GetNumCoins() == 0)
        assert(not player:HasTrinket(136, false) and not player:HasCollectible(380, false))
        assert(player:GetNumBombs() == 1 and player:GetActiveItem(0) == 105)
        assert(player:GetCollectibleCount() == 1 and player:GetActiveItem(1) == 0)
        assert(player:GetCard(0) == 0 and player:GetPill(0) == 0)
        spawn(game, room, 5, 60, 1, x + dx, y, 0)
        if s.kind == 3 or s.kind == 10 then player:AddKeys(1) end
        if s.kind == 5 or s.kind == 12 then player:AddGoldenKey() end
        if s.kind >= 10 then
            local i = check_cell(room, x + (dx < 0 and -80 or 80), y)
            assert(room:SpawnGridEntity(i, 2, 0, room:GetSpawnSeed(), 0))
        end
    elseif s.kind == 6 then
        -- 0072b260:256-277 moves the original active to the free second slot.
        assert(player:GetActiveItem(0) == 105 and player:GetActiveItem(1) == 0)
        player:AddCollectible(534, 0, true, 0, 0)
        player:AddCollectible(34, 3, true, 0, 0)
        player:SetCard(0, 2)
    else
        local npc = assert(spawn(game, room, 12, 0, 0, x + dx, y, 0):ToNPC())
        assert(not npc:IsChampion())
        -- The native Horf may attack after its initial cooldown (00500fa0).
        -- Give both conditions the same quiet opening, without replacing its AI.
        npc.ProjectileCooldown = s.ticks + 50
        s.npc = npc
    end
end

local function prepare(s, game, player, run)
    local room, level, tick = game:GetRoom(), game:GetLevel(), game:GetFrameCount()
    assert(not s.locked and game:GetSeeds():GetStartSeedString() == s.seed)
    assert(game:GetNumPlayers() == 1 and player:GetPlayerType() == 0 and game.Difficulty == 1)
    assert(not game:IsGreedMode() and game.Challenge == 0 and player:AreControlsEnabled())
    assert(level:GetCurrentRoomIndex() == level:GetStartingRoomIndex())
    if not s.begin then
        assert(room:GetRoomShape() == 1 and room:IsClear() and room:GetAliveEnemiesCount() == 0)
        s.begin, s.run = tick, run
        arrange(s, game, room, player)
    end
    assert(s.run == run and tick == (s.last or tick - 1) + 1)
    s.last = tick
    if s.kind == 8 and tick == s.begin + s.ticks - 2 then
        -- A single incoming shot is already moving before step zero. J835
        -- 0062f6f0 integrates a +0.1 vertical acceleration each update.
        local dir = s.y < 280 and -1 or 1
        local shot = assert(spawn(game, room, 9, 0, 0, s.x, s.y - dir*120, dir*5, s.npc):ToProjectile())
        shot.Height, shot.FallingSpeed, shot.FallingAccel = -23, 0, -0.1
    end
    if tick < s.begin + s.ticks then return false end
    assert(tick == s.begin + s.ticks)
    s.npc, s.locked = nil, tick
    return true
end

local function records(rows)
    if #rows == 0 then return "-" end
    table.sort(rows)
    return table.concat(rows, ";")
end

local function layout(room)
    local grid, doors = {}, {}
    local size = room:GetGridSize()
    assert(size > 0 and size <= 1024)
    for i=0,size-1 do
        local g = room:GetGridEntity(i)
        local c = room:GetGridCollision(i)
        if g or c ~= 0 then
            local xy = room:GetGridPosition(i)
            grid[#grid+1] = table.concat({i, xy.X, xy.Y, g and g:GetType() or -1,
                g and g:GetVariant() or -1, c}, ",")
        end
    end
    for i=0,7 do
        local d = room:GetDoor(i)
        if d then
            doors[#doors+1] = table.concat({i, d.Direction, d:IsOpen() and 1 or 0,
                d:IsLocked() and 1 or 0, d:GetVariant()}, ",")
        end
    end
    return records(grid), records(doors)
end

-- J835 006bef40, 006bd410: an attempted contact and a successful
-- collection/opening are separate events. Encode only the relevant states.
local anim = {Idle=1, Collect=2, Open=3, Opened=4, Appear=5}
local function entities()
    local rows = {}
    for _, e in ipairs(Isaac.GetRoomEntities()) do
        if e.Type ~= 1 and e.Type < 1000 then
            assert(#rows < 64)
            local p, v, pick = e.Position, e.Velocity, e:ToPickup()
            local npc, shot = e:ToNPC(), e:ToProjectile()
            local off = e.PositionOffset
            local a = Isaac.WorldToRenderPosition(Vector(p.X + off.X, p.Y + off.Y))
            rows[#rows+1] = table.concat({e.Type, e.Variant, e.SubType, e.InitSeed, e.FrameCount,
                p.X, p.Y, v.X, v.Y, a.X, a.Y, e.HitPoints, e.MaxHitPoints, e:IsDead() and 1 or 0,
                e.Visible and 1 or 0, e.SpawnerType, pick and pick.State or -1,
                pick and pick.Price or 0, e.EntityCollisionClass, e.CollisionDamage,
                npc and npc:IsChampion() and 1 or 0, npc and npc:IsActiveEnemy(false) and 1 or 0,
                npc and npc:IsVulnerableEnemy() and 1 or 0, npc and npc.State or -1,
                npc and npc.StateFrame or -1, npc and npc.ProjectileCooldown or -1,
                shot and shot.Height or 0, shot and shot.FallingSpeed or 0,
                shot and shot.FallingAccel or 0, anim[e:GetSprite():GetAnimation()] or 0}, ",")
        end
    end
    return records(rows)
end

-- 007ff940 and 00800e30 are pre-effect callbacks. Preserve order without
-- retaining engine userdata or returning a decision to the game.
local function notice(s, game, run, step, kind, target, source, amount)
    if not s or not s.locked or step == 0 or s.run ~= run then return end
    if kind == 38 and (not source or source.Type ~= 1) then return end
    local n = #s.events + 1
    assert(n <= 64)
    s.events[n] = table.concat({n, game:GetFrameCount(), step, kind,
        target.Type, target.Variant, target.InitSeed,
        source and source.Type or 0, source and source.InitSeed or 0,
        source and source.SpawnerType or 0, amount or 0}, ",")
end

-- Private review evidence, bound to this present and never part of PublicView.
local function snapshot(s, game, run, step, tick, present)
    assert(s and s.locked and s.run == run and tick == game:GetFrameCount())
    local room, level, player = game:GetRoom(), game:GetLevel(), Isaac.GetPlayer(0)
    local grid, doors = "-", "-"
    if step == 0 then grid, doors = layout(room) end
    local pos, off = player.Position, player.PositionOffset
    local a = Isaac.WorldToRenderPosition(Vector(pos.X + off.X, pos.Y + off.Y))
    local result = table.concat({
        "SCENE2", table.concat({run, step, tick, present, s.begin, s.locked}, ","), s.code,
        table.concat({room:GetRoomShape(), room:GetType(), room:GetGridWidth(), room:GetGridHeight(),
            room:GetSpawnSeed(), room:GetDecorationSeed(), room:GetBackdropType(), level:GetStageType(),
            room:GetFrameCount(), room:GetAliveEnemiesCount()}, ","),
        table.concat({a.X, a.Y, player:GetNumCoins(), player:GetNumKeys(),
            player:HasGoldenKey() and 1 or 0, player:HasGoldenBomb() and 1 or 0,
            player:GetActiveItem(1), player:GetActiveCharge(1), player:GetCard(1), player:GetPill(1),
            player:GetTrinket(0), player:GetTrinket(1), player:HasTrinket(19,false) and 1 or 0,
            player:HasCollectible(534,false) and 1 or 0, player:GetCollectibleCount(),
            player.MoveSpeed, player.MaxFireDelay, player.FireDelay, player:GetDamageCooldown(),
            player:HasTrinket(136,false) and 1 or 0, player:HasCollectible(380,false) and 1 or 0}, ","),
        grid, doors, entities(), #s.events > 0 and table.concat(s.events, ";") or "-"
    }, ":")
    s.events = {}
    assert(#result <= 24576)
    return result
end

return {parse=parse, prepare=prepare, snapshot=snapshot, notice=notice}
