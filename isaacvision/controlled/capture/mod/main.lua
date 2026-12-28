-- Native bindings: 008033f0. Use only the game's mod-data API (no --luadebug).
local mod = {}
Isaac.RegisterMod(mod, "ivcontrol", 1)

-- 006cdcf0 -> 007fccf0; 006ce770 -> 007ffe10.
local MC_POST_UPDATE, MC_POST_RENDER, MC_POST_CURSE_EVAL = 1, 2, 12
local ready, job, previous

-- Only encode observed scalar fields, records and dense lists.
local function encode(value)
    if type(value) == "string" then
        local text = value:gsub('[%c"\\]', function(c)
            return string.format("\\u%04x", string.byte(c))
        end)
        return '"' .. text .. '"'
    end
    if type(value) ~= "table" then
        assert(type(value) == "boolean" or type(value) == "number")
        return tostring(value)
    end
    local parts = {}
    if value[1] ~= nil or next(value) == nil then
        for i, item in ipairs(value) do parts[i] = encode(item) end
        return "[" .. table.concat(parts, ",") .. "]"
    end
    for key, item in pairs(value) do
        parts[#parts+1] = encode(key) .. ":" .. encode(item)
    end
    return "{" .. table.concat(parts, ",") .. "}"
end

-- pilot_start.request(270..276). Check the wire order and the complete
-- grid before starting a new run, even when the mailbox is truncated.
local function check_door_grid()
    local count = #job.commands
    local sizes = {[1]=true, [6]=true, [13]=true, [22]=true, [35]=true, [57]=true, [81]=true}
    assert(sizes[count], "invalid door batch size")
    local index = 0
    local function point(x, y)
        index = index + 1
        if index <= count then
            assert(job.commands[index] == string.format("spawn 9.0.0 %d %d 0 0", x, y),
                   "invalid door batch member")
        end
    end
    for _, y in ipairs({175, 196, 342, 364}) do
        for x = 0, 20 do
            if y < 300 or x < 9 or x > 11 then point(110 + 21*x, y) end
        end
    end
    for _, y in ipairs({232, 260, 288}) do point(192, y) end
end

-- Each control has exactly one native trigger and a small set of measured
-- positions. The two cutscene positions share one paused world update.
local impact_ticks = {
    {12}, {6,18}, {3,4}, {10,12}, {28}, {43,50,56}, {56,58,60}, {0}, {0}
}
local frozen = {[8]=99, [9]=119}
local active_items = {{33,4}, {441,12}, {483,1}}

local function check_impact(id)
    assert(job.gl and #job.commands == 0 and job.seed <= 2147483516, "invalid impact setup")
    for k in pairs(job.controls) do assert(k == "impact", "mixed impact controls") end
    if job.room == "-" then
        assert(job.stage == "-" and job.seed == 1234567, "invalid impact start")
    else
        assert(job.stage ~= "-" and not frozen[id], "invalid impact destination")
    end
    for _, tick in ipairs(assert(impact_ticks[id], "unknown impact control")) do
        if tick == job.tick then return end
    end
    error("invalid impact phase")
end

local function read_request()
    local raw = Isaac.LoadModData(mod)
    if raw:sub(1, 2) ~= "Q " then return end
    local header, commands = raw:match("^([^\n]+)\n(.*)$")
    local token, seed, stage, room, tick, gl = header:match(
        "^Q ([0-9a-f]+) (%d+) ([%da-d%-]+) ([a-z%d%.%-]+) (%d+) ([0123])$")
    assert(token and #token == 64 and token ~= previous)
    previous = token
    job = {token=token, seed=tonumber(seed), stage=stage, room=room, tick=tonumber(tick),
           gl=gl~="0", track=gl=="2", scan=gl=="3", commands={}, controls={}, phase="seed", spawned={}}
    job.protect = {}
    for command in commands:gmatch("[^\n]+") do
        if command:match("^impact") then
            assert(command:match("^impact [1-9]$"), "invalid impact command")
        end
        local key, value = command:match("^(%a+%d*) (%d+)$")
        local source = tonumber(command:match("^!(%d+)$") or "")
        if source then
            assert(job.track and source >= 1 and source <= 5120 and not job.protect[source])
            job.protect[source] = true
        elseif key then
            assert(job.controls[key] == nil, "duplicate scene control")
            if key == "closedoor" then assert(#job.commands == 0, "late door control") end
            if key == "volley" then job.volley_start = #job.commands + 1 end
            job.controls[key] = tonumber(value)
        else
            assert(not job.controls.closedoor or not job.controls.render, "early render control")
            assert(not job.volley_start or command:match("^spawn 9%.0%.0 "), "invalid volley member")
            job.commands[#job.commands+1] = command
        end
    end
    if job.controls.impact then check_impact(job.controls.impact) end
    if job.volley_start then
        local count = job.controls.volley
        assert(not job.scan and job.room ~= "-" and job.stage ~= "-" and job.tick >= 9 and job.tick <= 40
               and count >= 1 and count <= 108 and #job.commands == job.volley_start + count - 1,
               "invalid volley setup")
    end
    if job.controls.closedoor ~= nil then
        local slot = job.controls.closedoor
        assert((slot == 0 or slot == 2 or slot == 3) and job.seed == 1234567
               and job.room == "-" and job.stage == "-" and job.tick <= 12)
        for key in pairs(job.controls) do assert(key == "closedoor" or key == "render") end
        local render = job.controls.render
        assert(not render or (not job.scan and (render == 1 or render == 2)))
        if #job.commands > 0 then check_door_grid() end
    end
    assert(job.seed > 0 and job.seed <= 2147483647 and job.tick <= 600)
    assert(not job.scan or job.tick <= 60)
    -- Seed2String includes a mandatory space (0093df80 / 0093e080).
    local text = Seeds.Seed2String(job.seed)
    assert(Seeds.String2Seed(text) == job.seed, "seed round trip failed")
    -- A preceding late Stomp can change the next run's controls texture.
    -- Use the same short, empty lead-in for every direct start (including
    -- scans and unmarked controls). No observation or EGL trigger is sent
    -- until the second new run. Stage/goto recipes keep their own setup.
    if job.stage == "-" and job.room == "-" then job.phase = "prepare" end
    assert(Isaac.ExecuteCommand("seed " .. text) == "", "seed command rejected")
end

local function prepare_impact(g, id)
    local player, room = g:GetPlayer(0), g:GetRoom()
    assert(room:GetType() == 1 and room:GetRoomShape() == 1 and player:GetPlayerType() == 0)
    if job.room ~= "-" then
        local p = Vector(320, 320)
        assert(room:IsPositionInRoom(p, 10) and room:GetGridCollisionAtPos(p) == 0)
        player.Position, player.Velocity = p, Vector(0,0)
    end
    local item = active_items[id]
    if item then
        player:AddCollectible(item[1], item[2], true, 0, 0)
    elseif frozen[id] then
        -- FUN_0072ed20:4014-4078 checks these three collectibles together.
        player:AddCollectible(144, 0, true, 0, 0)
        player:AddCollectible(278, 0, true, 0, 0)
    end
    job.prepared_impact = id
end

local function trigger_impact(g, id)
    assert(job.prepared_impact == id and not job.impact and not g:IsPaused())
    local player, item = g:GetPlayer(0), active_items[id]
    if item then
        -- FUN_00849270: ID, use flags, active slot, extra argument.
        assert(player:GetActiveItem(0) == item[1], "missing prepared item")
        player:UseActiveItem(item[1], 0, 0, 0)
    elseif id == 4 then
        player:UseCard(52, 0) -- FUN_00776b80 case 0x34
    elseif id == 5 then
        g:AddPixelation(180) -- FUN_00720430; isolated visual effect
    elseif id == 6 or id == 7 then
        -- Wait for the native AI. Never write State or force a sprite.
        local kind = id == 6 and 27 or 262
        local pos = id == 6 and Vector(220,240) or Vector(200,320)
        assert(g:GetRoom():GetGridCollisionAtPos(pos) == 0)
        local e = g:Spawn(kind, 0, pos, Vector(0,0), nil, 0, job.seed+3)
        assert(e and e.Type == kind and e.Variant == 0 and e.SubType == 0 and e.InitSeed == job.seed+3)
    else
        assert(frozen[id] and player:HasCollectible(144, false) and player:HasCollectible(278, false)
               and not player:HasCollectible(388, false))
        player:AddCollectible(388, 0, true, 0, 0)
        assert(player:HasCollectible(388, false))
    end
    job.impact = id
end

local function check_run(g)
    assert(g:GetSeeds():GetStartSeed() == job.seed, "start seed mismatch")
    assert(g:GetNumPlayers() == 1 and not g:IsGreedMode(), "wrong mode")
    assert(Options.HUDOffset == 1 and Isaac.GetScreenWidth() == 427
           and Isaac.GetScreenHeight() == 240, "wrong HUD or screen geometry")
end

local function load_room(level)
    -- goto (006655c0 -> 0070ced0) prepares descriptor -3 and chooses
    -- process-global random seeds. Set the three exposed seeds while the
    -- destination is pending, then verify the loaded room, not the request.
    local result = Isaac.ExecuteCommand("goto " .. job.room)
    assert(result == "Changed room.", "goto failed: " .. result)
    local desc = level:GetRoomByIdx(-3, -1)
    assert(level:GetCurrentRoomIndex() ~= -3 and desc.Data, "no pending room")
    assert(desc.Data.Variant == tonumber(job.room:match("(%d+)$")), "wrong destination")
    desc.SpawnSeed = job.seed
    desc.DecorationSeed = job.seed + 1
    desc.AwardSeed = job.seed + 2
    assert(desc.SpawnSeed == job.seed and desc.DecorationSeed == job.seed + 1
           and desc.AwardSeed == job.seed + 2 and desc.ShopItemIdx == -1
           and desc.ShopItemDiscountIdx == -1, "pending room seed or stock mismatch")
    -- 0070cfd0: an unset LeaveDoor draws a random direction for an
    -- off-grid destination. Request one fixed direction; the engine still
    -- selects an allowed entrance (0070b3a0). Record the actual slot below.
    level.LeaveDoor = 1
end

local function check_room(g, entering)
    if job.room == "-" then return end
    local level, room = g:GetLevel(), g:GetRoom()
    assert(level:GetCurrentRoomIndex() == -3, "goto did not enter destination")
    local desc = level:GetCurrentRoomDesc()
    assert(room:GetSpawnSeed() == job.seed and room:GetDecorationSeed() == job.seed + 1
           and desc.SpawnSeed == job.seed and desc.DecorationSeed == job.seed + 1
           and desc.AwardSeed == room:GetAwardSeed(), "room seed mismatch")
    -- FUN_007d03e0 / 007cf800 consume the pending AwardSeed when the
    -- first shop pickup initializes stock. Freeze this first update;
    -- room_seeds.py recomputes the exact final seed, cursor and discount.
    if entering then
        assert(room:GetFrameCount() == 1 and not job.entered, "missed room entry")
        job.entered = true
        if desc.ShopItemIdx >= 0 then
            assert((desc.Flags & 0x800) == 0, "unsupported room stock override")
            job.stock = {desc.ShopItemIdx, desc.ShopItemDiscountIdx}
            job.award = desc.AwardSeed
        end
    end
    assert(job.entered and desc.AwardSeed == (job.award or job.seed + 2)
           and desc.ShopItemIdx == (job.stock and job.stock[1] or -1)
           and desc.ShopItemDiscountIdx == (job.stock and job.stock[2] or -1),
           "room seed or stock changed after entry")
end

local function entity(e)
    local p, v, sprite = e.Position, e.Velocity, e:GetSprite()
    local screen = Isaac.WorldToScreen(p)
    return {type=e.Type, variant=e.Variant, subtype=e.SubType, init_seed=e.InitSeed,
            x=p.X, y=p.Y, vx=v.X, vy=v.Y, screen_x=screen.X, screen_y=screen.Y,
            sprite=sprite:GetFilename(), layers=sprite:GetLayerCount(),
            frame=e.FrameCount, visible=e.Visible, animation=sprite:GetAnimation(),
            overlay_animation=sprite:GetOverlayAnimation(), overlay_frame=sprite:GetOverlayFrame(),
            animation_frame=sprite:GetFrame()}
end

-- FUN_007cf0a0 and FUN_007cec10 also handle the missing corner of an L.
-- Select only centers confirmed inside the current room, in row-major order.
local function set_view(room, player, index)
    local a, b = room:GetTopLeftPos(), room:GetBottomRightPos()
    local views = {}
    local nx, ny = room:GetGridWidth() > 15 and 2 or 1, room:GetGridHeight() > 9 and 2 or 1
    for j = 1, ny do
        for i = 1, nx do
            local p = Vector(a.X+(b.X-a.X)*(i-0.5)/nx, a.Y+(b.Y-a.Y)*(j-0.5)/ny)
            if room:IsPositionInRoom(p, 10) then views[#views+1] = p end
        end
    end
    local goal = assert(views[index+1], "invalid viewport")
    local p = room:FindFreeTilePosition(goal, 100)
    assert(room:IsPositionInRoom(p, 10) and room:GetGridCollisionAtPos(p) == 0,
           "no free tile for viewport")
    player.Position = p
    player.Velocity = Vector(0, 0)
    job.view_index = index
    job.view_count = #views
end

local function spawn_batch(g, last)
    for i = #job.spawned + 1, last do
        local command = job.commands[i]
        local kind, variant, subtype, x, y, vx, vy =
            command:match("^spawn (%d+)%.(%d+)%.(%d+) (%d+) (%d+) (%-?%d+) (%-?%d+)$")
        kind, variant, subtype = tonumber(kind), tonumber(variant), tonumber(subtype)
        assert(kind == 2 or kind == 4 or kind == 5 or kind == 9 or kind == 1000)
        assert(#job.spawned < 128)
        local seed = job.seed + 3 + #job.spawned
        -- 00422e20 / 006d0ca0: Game:Spawn accepts an explicit init seed.
        local e = g:Spawn(kind, variant, Vector(tonumber(x), tonumber(y)),
                          Vector(tonumber(vx), tonumber(vy)), nil, subtype, seed)
        assert(e, "no entity spawned: " .. command)
        assert(e.Type == kind and e.Variant == variant and e.SubType == subtype
               and e.InitSeed == seed, "spawn identity mismatch: " .. command ..
               " observed " .. e.Type .. "." .. e.Variant .. "." .. e.SubType .. " seed " .. e.InitSeed)
        job.spawned[#job.spawned+1] = entity(e)
    end
end

local function arrange(g)
    local player, c = g:GetPlayer(0), job.controls
    -- FUN_00847fc0 / 0078ff70 / 00790e40. This changes the player of the
    -- existing isolated run. It is not a native starting inventory.
    if c.character then
        assert(c.character==18 or c.character==21 or c.character==25 or c.character==36)
        player:ChangePlayerType(c.character, false)
        assert(player:GetPlayerType() == c.character, "character readback mismatch")
    end
    -- 007980b0 changes mana by a delta, after 0078ff70 fills the queue.
    -- UsePoopSpell would trigger an effect without advancing the queue.
    if c.mana ~= nil then
        assert(c.character == 25 and c.mana >= 0 and c.mana <= 9 and player:GetMaxPoopMana() == 9)
        player:AddPoopMana(c.mana - player:GetPoopMana())
        assert(player:GetPoopMana() == c.mana, "mana readback mismatch")
    end
    if c.character == 21 then
        if c.birthright then player:AddCollectible(619, 0, false, 0, 0) end
        for i = 0, 3 do
            local item = c["passive" .. i]
            if item then player:AddCollectible(item, 0, false, 0, 0) end
        end
    end
    -- FUN_0072b260 / 0073bd30 / 00768f60 / 00768fa0. Read back each
    -- requested field at capture; any side effect that changes it rejects.
    if c.secondary then player:AddCollectible(534, 0, false, 0, 0) end
    if c.active then player:AddCollectible(c.active, 0, false, 0, 0) end
    if c.secondary then player:AddCollectible(c.secondary, 0, false, 1, 0) end
    -- FUN_00795d50 and 00772170. Allocate a real extra slot before writing it.
    if c.pocketactive then player:SetPocketActiveItem(c.pocketactive, 2, true) end
    if c.backcard or c.backpill then
        player:AddCollectible(c.backcard and 251 or 252, 0, false, 0, 0)
        assert(player:GetMaxPocketItems() >= 2, "pocket capacity not expanded")
    end
    -- 0073bb20 and 0073bd30: AddTrinket takes the first empty physical slot.
    -- Do not call it on a full inventory: effects can still be applied.
    if c.backtrinket then
        assert(c.trinket and player:GetTrinket(0) == 0 and player:GetTrinket(1) == 0)
        player:AddCollectible(139, 0, false, 0, 0)
        assert(player:GetMaxTrinkets() == 2, "trinket capacity not expanded")
    end
    if c.trinket then player:AddTrinket(c.trinket, false) end
    if c.backtrinket then
        assert(player:GetTrinket(0) == c.trinket and player:GetTrinket(1) == 0)
        player:AddTrinket(c.backtrinket, false)
    end
    if c.card then player:SetCard(0, c.card) end
    if c.pill then player:SetPill(0, c.pill) end
    if c.backcard then player:SetCard(1, c.backcard) end
    if c.backpill then player:SetPill(1, c.backpill) end
    if c.coins then player:AddCoins(c.coins-player:GetNumCoins()) end
    if c.keys then player:AddKeys(c.keys-player:GetNumKeys()) end
    if c.bombs then player:AddBombs(c.bombs-player:GetNumBombs()) end
    -- 00725930, 0078b1d0, 00794cf0. The Giga count is capped by
    -- the total; apply it last and verify the exact request at capture.
    if c.goldenkey then player:AddGoldenKey() end
    if c.goldenbomb then player:AddGoldenBomb() end
    if c.gigabombs then player:AddGigaBombs(c.gigabombs) end
    if c.view then set_view(g:GetRoom(), player, c.view) end
    spawn_batch(g, #job.commands - (c.volley or 0))
end

local track_sources

local function update()
    local g = Game_0()
    if not ready then
        Isaac.SaveModData(mod, "READY")
        Isaac.DebugString("IV_READY")
        ready = true
        return
    end
    if not job then read_request(); return end
    if job.phase == "front" or job.phase == "close" then return end
    local frame, level, room = g:GetFrameCount(), g:GetLevel(), g:GetRoom()
    check_run(g)
    if job.phase == "prepare" then
        assert(frame == (job.prepared or 0) + 1, "missed preparation update")
        job.prepared = frame
        if frame == 5 then
            job.phase = "seed"
            assert(Isaac.ExecuteCommand("seed " .. Seeds.Seed2String(job.seed)) == "", "seed command rejected")
        end
        return
    end
    if job.phase == "seed" then
        assert(frame == 1, "seed command did not start a new run")
        -- The run seed does not seed the process-wide cosmetic generator.
        -- Synchronize it at the first present before stage/room selection.
        if job.gl then
            Isaac.SaveModData(mod, "S " .. job.token .. " " .. job.seed)
        end
        job.phase = "stage"
    end
    if job.phase == "stage" and frame >= 4 then
        if job.stage ~= "-" then
            local result = Isaac.ExecuteCommand("stage " .. job.stage)
            assert(result == "Changed stage.", "stage failed: " .. result)
        end
        job.phase = "room"
    end
    -- FUN_0070ced0 and FUN_0070cfd0 consume the global generator across
    -- two updates. Rebind it at both sides of goto, independent of how
    -- many cosmetic effects the previous room rendered during warm-up.
    if job.gl and job.phase == "room" and frame == 59 then
        Isaac.SaveModData(mod, "G " .. job.token)
    end
    -- Let the run title clear before sampling, including tick zero.
    if job.phase == "room" and frame >= 60 then
        job.stage_number, job.stage_type = level:GetStage(), level:GetStageType()
        if job.stage ~= "-" then
            assert(job.stage_number == tonumber(job.stage:match("^%d+")), "wrong stage")
        end
        -- FUN_00711e60, 00715d50 and 00717320. Do this before goto so the
        -- requested setting is in force as the room is initialized.
        if job.controls.curse then
            level:RemoveCurses(0x7d)
            if job.controls.curse ~= 0 then level:AddCurse(job.controls.curse, false) end
            local actual = level:GetCurses()
            assert(actual == job.controls.curse, "curse readback mismatch: requested " ..
                   job.controls.curse .. ", observed " .. actual)
        end
        if job.room ~= "-" then load_room(level) end
        if job.gl then Isaac.SaveModData(mod, "H " .. job.token) end
        job.phase = "settle"
    end
    if job.phase == "settle" and frame == 61 then check_room(g, true) end
    if job.phase == "settle" and frame == 62 and job.controls.impact then
        prepare_impact(g, job.controls.impact)
    end
    if job.phase == "settle" and frame >= 75 then
        check_room(g)
        job.start, job.room_start = frame, room:GetFrameCount()
        arrange(g)
        if job.controls.impact then trigger_impact(g, job.controls.impact) end
        local slot = job.controls.closedoor
        if slot ~= nil then
            assert(level:GetCurrentRoomIndex() == 84 and #job.spawned == #job.commands)
            local door = assert(room:GetDoor(slot), "missing requested door")
            door:Close(true)
            local sprite = door:GetSprite()
            assert(sprite:GetAnimation() == "Close" and sprite:GetFrame() == 0, "door did not start closing")
            job.door_setup = slot
        end
        job.phase = "sample"
    end
    if job.phase == "sample" and job.volley_start and frame == job.start + job.tick - 4 then
        local before = #job.spawned
        assert(not job.volley_tick and before == job.volley_start - 1, "invalid volley order")
        spawn_batch(g, #job.commands)
        job.volley_tick, job.volley_count = frame - job.start, #job.spawned - before
        assert(job.volley_count == job.controls.volley, "incomplete volley")
    end
    if job.phase == "sample" and job.controls.render == 1 and frame == job.start+job.tick
       and job.track then
        track_sources()
    end
end

-- FUN_0080e3f0 / FUN_004f3de0 expose different colors: the live color
-- includes effective alpha. Preserve it. FUN_0065aeb0 writes four floats.
-- The normal coloroffset shader mixes the tint with weight zero. A separate
-- uninstrumented run must also have the same scene and identical BGRA bytes.
track_sources = function()
    job.owners = {}
    local function mark(c, source)
        local tag = Color(c.R, c.G, c.B, c.A, c.RO, c.GO, c.BO)
        tag:SetColorize(137.125, source, 0.625, 0)
        return tag
    end
    local function protected(source)
        if not job.protect[source] then return false end
        job.protect[source] = nil
        job.protected = job.protected or {}
        job.protected[#job.protected+1] = source
        return true
    end
    local room = Game_0():GetRoom()
    assert(room:GetGridSize() <= 1024, "excessive grid")
    job.grid_owners = {}
    for index = 0, room:GetGridSize()-1 do
        local e = room:GetGridEntity(index)
        if e then
            local sprite = e:GetSprite()
            -- FUN_004023b0 / 00402370 expose the sprite's own color.
            if not protected(4097+index) then sprite.Color = mark(sprite.Color, 4097+index) end
            job.grid_owners[index] = GetPtrHash(e)
        end
    end
    for i, e in ipairs(Isaac.GetRoomEntities()) do
        local key = GetPtrHash(e)
        assert(i <= 4096 and not job.owners[key], "ambiguous entity identity")
        job.owners[key] = i
        if not protected(i) then e.Color = mark(e:GetColor(), i) end
    end
    assert(not next(job.protect), "missing protected source")
    if job.protected then table.sort(job.protected) end
end

-- FUN_007e5840 / 008033f0 / 0083c340 / 0083c360. These are the original
-- ordered candidates, never the actual spawn choice or a visible label.
local function room_config(data)
    local function bits(value)
        return (string.unpack("<I4", string.pack("<f", value)))
    end
    local points, spawns = {}, data.Spawns
    assert(data.SpawnCount == spawns.Size and spawns.Size <= 1024, "bad spawn count")
    for i = 0, data.SpawnCount-1 do
        local p = spawns:Get(i)
        local entries, candidates = {}, p.Entries
        assert(candidates.Size == p.EntryCount, "bad entry count")
        for j = 0, p.EntryCount-1 do
            local e = candidates:Get(j)
            entries[j+1] = {e.Type, e.Variant, e.Subtype, bits(e.Weight)}
        end
        points[i+1] = {p.X, p.Y, entries}
    end
    return {data.Type, data.OriginalVariant, data.Subtype, data.Shape, data.Width, data.Height,
            data.Difficulty, bits(data.InitialWeight), data.Doors, points}
end

local function observe(g)
    check_run(g)
    check_room(g)
    local level, room = g:GetLevel(), g:GetRoom()
    local desc = level:GetCurrentRoomDesc()
    local data, scroll = desc.Data, room:GetRenderScrollOffset()
    local entities, doors, grid = {}, {}, {}
    local player = g:GetPlayer(0)
    local hud = {character=player:GetPlayerType(), coins=player:GetNumCoins(),
                 keys=player:GetNumKeys(), bombs=player:GetNumBombs(),
                 hearts=player:GetHearts(), max_hearts=player:GetMaxHearts(),
                 soul_hearts=player:GetSoulHearts(), trinkets={}, pockets={}, active={}}
    if hud.character == 21 then
        local confirmed = {}
        if job.controls.birthright and player:HasCollectible(619, false) then
            confirmed[#confirmed+1] = 619
        end
        for i = 0, 3 do
            local item = job.controls["passive" .. i]
            if item and player:HasCollectible(item, false) then confirmed[#confirmed+1] = item end
        end
        hud.confirmed_inventory = confirmed
    elseif hud.character == 18 then
        hud.soul_charges = player:GetSoulCharge()
    elseif hud.character == 36 then
        hud.blood_charges = player:GetBloodCharge()
    elseif hud.character == 25 then
        hud.poop_mana = player:GetPoopMana()
        hud.max_poop_mana = player:GetMaxPoopMana()
        -- Offline scene consistency only. Labels come from the rendered atlas.
        hud.poop_spells = {}
        for i = 0, 5 do hud.poop_spells[i+1] = player:GetPoopSpell(i) end
    end
    for i = 0, 3 do
        hud.pockets[i+1] = {card=player:GetCard(i), pill=player:GetPill(i)}
        hud.active[i+1] = {item=player:GetActiveItem(i), charge=player:GetActiveCharge(i)}
        if i < 2 then hud.trinkets[i+1] = player:GetTrinket(i) end
    end
    for i, e in ipairs(Isaac.GetRoomEntities()) do
        entities[i] = entity(e)
        if job.track then
            local key = GetPtrHash(e)
            entities[i].source = assert(job.owners[key], "entity changed between renders")
            job.owners[key] = nil
        end
    end
    assert(not job.track or not next(job.owners), "entity disappeared between renders")
    for slot = 0, 7 do
        local door = room:GetDoor(slot)
        if door then
            local p = door.Position
            local sprite = door:GetSprite()
            doors[#doors+1] = {slot=slot, x=p.X, y=p.Y, variant=door:GetVariant(),
                               sprite=sprite:GetFilename(), animation=sprite:GetAnimation(),
                               animation_frame=sprite:GetFrame(),
                               target=door.TargetRoomIndex, state=door.State}
        end
    end
    for index = 0, room:GetGridSize()-1 do
        local e = room:GetGridEntity(index)
        if e then
            local p = e.Position
            local sprite = e:GetSprite()
            grid[#grid+1] = {index=index, type=e:GetType(), variant=e:GetVariant(),
                             sprite=sprite:GetFilename(), animation=sprite:GetAnimation(),
                             overlay_animation=sprite:GetOverlayAnimation(), overlay_frame=sprite:GetOverlayFrame(),
                             animation_frame=sprite:GetFrame(),
                             state=e.State, x=p.X, y=p.Y}
            if job.track then
                assert(job.grid_owners[index] == GetPtrHash(e), "grid changed between renders")
                grid[#grid].source = 4097 + index
                job.grid_owners[index] = nil
            end
        end
    end
    assert(not job.track or not next(job.grid_owners), "grid disappeared between renders")
    assert(level:GetStage() == job.stage_number and level:GetStageType() == job.stage_type,
           "stage changed during capture")
    local elapsed = g:GetFrameCount() - job.start
    assert(room:GetFrameCount() == job.room_start + elapsed, "room clock changed")
    local c, checked = job.controls
    if elapsed >= 0 and (c.goldenkey or c.goldenbomb or c.gigabombs) then
        assert(not c.goldenkey or player:HasGoldenKey(), "golden key setup mismatch")
        assert(not c.goldenbomb or player:HasGoldenBomb(), "golden bomb setup mismatch")
        assert(not c.gigabombs or player:GetNumGigaBombs() == c.gigabombs, "Giga setup mismatch")
        checked = true
    end
    return {
        resource_setup_checked=checked,
        impact=job.impact,
        door_setup=job.door_setup,
        volley_tick=job.volley_tick, volley_count=job.volley_count,
        overlay=job.controls.overlay,
        protected_sources=job.protected,
        type=room:GetType(), variant=data.Variant, subtype=data.Subtype,
        original_variant=data.OriginalVariant, shape=room:GetRoomShape(),
        config_type=data.Type, config_shape=data.Shape, config_stage_id=data.StageID,
        room_config=room_config(data),
        room_index=level:GetCurrentRoomIndex(), backdrop=room:GetBackdropType(),
        enter_door=level.EnterDoor, doors=doors, grid=grid,
        has_water=desc.HasWater, curses=level:GetCurses(),
        stage=level:GetStage(), stage_type=level:GetStageType(),
        seed=g:GetSeeds():GetStartSeed(), spawn_seed=room:GetSpawnSeed(),
        decoration_seed=room:GetDecorationSeed(), award_seed=room:GetAwardSeed(),
        shop_setup=job.stock,
        frame=g:GetFrameCount(), room_frame=room:GetFrameCount(),
        tick=elapsed, render_ordinal=job.ordinal,
        greedy=g:IsGreedMode(), players=g:GetNumPlayers(), difficulty=g.Difficulty,
        -- 004f3f70 also tests the cooldown. These are offline vetoes;
        -- none of them establishes what was visible or had input focus.
        paused=g:IsPaused(), controls_enabled=player.ControlsEnabled,
        accepts_controls=player:AreControlsEnabled(), hud_visible=g:GetHUD():IsVisible(),
        player_dead=player:IsDead(),
        hud_offset=Options.HUDOffset, scroll_x=scroll.X, scroll_y=scroll.Y,
        view_index=job.view_index, view_count=job.view_count,
        entities=entities, spawned=job.spawned, hud=hud,
    }
end

local function key_edge(marker, response)
    local start = Isaac.GetTime()
    Isaac.SaveModData(mod, marker .. " " .. job.token)
    while Isaac.LoadModData(mod) ~= response .. " " .. job.token do
        assert((Isaac.GetTime() - start) % 4294967296 < 2500, "overlay key timeout")
    end
end

local function render()
    if not job then return end
    if job.phase == "close" then
        if job.closing == 0 then
            key_edge("C", "DOWN")
        elseif job.closing == 4 then
            key_edge("D", "UP")
        elseif job.closing == 30 then
            assert(not Game_0():IsPaused(), "overlay did not close")
            Isaac.SaveModData(mod, "V " .. job.token)
            job = nil
            return
        end
        job.closing = job.closing + 1
        return
    end
    if job.phase == "front" then
        -- At the next render, the requested frame has already swapped. Hold
        -- the *following* swap briefly for the diagnostic X11 reader only.
        local reply = "R " .. job.token .. "\n" .. job.response .. "\nEND"
        if job.controls.overlay then
            job.phase, job.closing = "close", 0
        else
            job = nil
        end
        Isaac.SaveModData(mod, reply)
        local start = Isaac.GetTime()
        repeat
            if Isaac.LoadModData(mod) ~= reply then break end
        until (Isaac.GetTime() - start) % 4294967296 >= 1500
        return
    end
    local g = Game_0()
    local frame = g:GetFrameCount()
    if job.phase ~= "sample" and not (job.phase == "settle" and frame == 74) then return end
    if frame ~= job.render_frame then
        job.render_frame, job.ordinal = frame, 0
    end
    job.ordinal = job.ordinal + 1
    -- FUN_008b0010 / 008b0600: validate the two distinct render phases
    -- of each update. The first one needs arming before the update.
    local elapsed = frame - (job.start or 75)
    local target = job.gl and (job.controls.render or 2) or 1
    if frozen[job.impact] then
        target = frozen[job.impact]
        assert(elapsed == 0 and job.ordinal <= target and g:IsPaused(), "lost cutscene freeze")
        if not job.scan and job.ordinal < target-1 then return end
    end
    if job.controls.overlay then
        assert(job.gl and not job.scan and job.tick == 0, "bad overlay probe")
        if elapsed < 0 then return end
        assert(frame == 75 and elapsed == 0, "overlay did not freeze update")
        if job.ordinal == 1 then
            assert(not g:IsPaused(), "overlay already active")
            key_edge("P", "DOWN")
            return
        end
        assert(g:IsPaused(), "overlay did not remain open")
        if job.ordinal == 5 then key_edge("U", "UP") end
        target = 41
        if job.ordinal < target-1 then return end
    end
    if job.scan then
        if elapsed < 0 then
            job.start, job.room_start = 75, g:GetRoom():GetFrameCount() + 1
        end
        assert(job.ordinal <= target and elapsed <= job.tick, "unexpected scan phase")
        local response = encode(observe(g))
        Isaac.SaveModData(mod, "W " .. job.token .. "\n" .. response)
        if elapsed == job.tick and job.ordinal == target then
            job.response, job.phase = response, "front"
        end
        return
    end
    if job.gl and ((elapsed == job.tick-1 and target == 1 and job.ordinal == 2)
                   or (elapsed == job.tick and target > 1 and job.ordinal == target-1)) then
        if job.track and target > 1 then track_sources() end
        Isaac.SaveModData(mod, "A " .. job.token)
        Isaac.DebugString("IV_ARM " .. job.token)
        return
    end
    if elapsed < job.tick then return end
    assert(elapsed == job.tick and job.ordinal == target, "missed requested presentation")
    job.response = encode(observe(g))
    job.phase = "front"
    if job.gl then
        -- The private EGL layer must read these very bytes INSIDE the swap.
        -- The controller checks them against the response after that swap.
        Isaac.SaveModData(mod, "B " .. job.token .. "\n" .. job.response)
        Isaac.DebugString("IV_BIND " .. job.token)
    end
end

local function guarded(fn)
    return function()
        local ok, message = pcall(fn)
        if not ok then
            -- previous only guards against duplicates. Never attribute a
            -- malformed request or a read failure to the preceding job.
            local token = job and job.token or "-"
            job = nil
            Isaac.SaveModData(mod, "E " .. token .. "\n" .. tostring(message) .. "\nEND")
            Isaac.DebugString("IV_ERROR " .. tostring(message))
        end
    end
end

IVRegister(MC_POST_UPDATE, guarded(update))
IVRegister(MC_POST_RENDER, guarded(render))

-- 00711e60:291-336 -> 00801370:31-48: the stage command evaluates
-- Labyrinth before layout generation. RemoveCurses (00715d50:33-35)
-- cannot clear bit 2 later. Leave native runs and other rolls untouched;
-- explicit controls are still applied and checked before goto.
IVRegister(MC_POST_CURSE_EVAL, function(filter, curses)
    if job and job.phase == "stage" and job.stage ~= "-" and job.controls.curse ~= nil
       and filter == -1 and curses == 2 then
        return 0
    end
end)
