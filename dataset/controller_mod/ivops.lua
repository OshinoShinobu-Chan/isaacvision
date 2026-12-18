-- Whitelisted operations for the controller mod.
-- Only these high-level handlers are callable through the bridge.  Anything
-- else (eval/lua, rendering, memory, unknown operations) is rejected by main.lua.

local json = require("ivjson")

local M = {}
local HANDLERS = {}

local function is_finite(n)
  return type(n) == "number" and n == n and n ~= math.huge and n ~= -math.huge
end

local function is_int(v)
  return is_finite(v) and v == math.floor(v)
end

local function is_bool(v)
  return type(v) == "boolean"
end

local function is_plain_object(v)
  return type(v) == "table" and v ~= json.null and not json.is_array(v)
end

local function is_string(v)
  return type(v) == "string"
end

local function fail(code, msg)
  return nil, code, msg
end

local function check_object(args)
  if args == nil or args == json.null then return {} end
  if not is_plain_object(args) then return nil, "E_INVALID_ARGS", "args must be an object" end
  return args
end

local function reject_unknown(args, allowed)
  for key in pairs(args) do
    if not allowed[key] then
      return fail("E_INVALID_ARGS", "unknown argument: " .. tostring(key))
    end
  end
  return true
end

local function arg_int(args, name, required, default, minv, maxv)
  local v = args[name]
  if v == nil or v == json.null then
    if required then return fail("E_INVALID_ARGS", name .. " is required") end
    return default
  end
  if not is_int(v) then return fail("E_INVALID_ARGS", name .. " must be an integer") end
  if minv ~= nil and v < minv then
    return fail("E_INVALID_ARGS", string.format("%s must be >= %s", name, tostring(minv)))
  end
  if maxv ~= nil and v > maxv then
    return fail("E_INVALID_ARGS", string.format("%s must be <= %s", name, tostring(maxv)))
  end
  return v
end

local function arg_num(args, name, required, default, minv, maxv)
  local v = args[name]
  if v == nil or v == json.null then
    if required then return fail("E_INVALID_ARGS", name .. " is required") end
    return default
  end
  if not is_finite(v) then return fail("E_INVALID_ARGS", name .. " must be a finite number") end
  if minv ~= nil and v < minv then
    return fail("E_INVALID_ARGS", string.format("%s must be >= %s", name, tostring(minv)))
  end
  if maxv ~= nil and v > maxv then
    return fail("E_INVALID_ARGS", string.format("%s must be <= %s", name, tostring(maxv)))
  end
  return v
end

local function arg_bool(args, name, required, default)
  local v = args[name]
  if v == nil or v == json.null then
    if required then return fail("E_INVALID_ARGS", name .. " is required") end
    return default
  end
  if not is_bool(v) then return fail("E_INVALID_ARGS", name .. " must be a boolean") end
  return v
end

local function arg_string_array(args, name, required, allowed)
  local v = args[name]
  if v == nil or v == json.null then
    if required then return fail("E_INVALID_ARGS", name .. " is required") end
    return nil
  end
  if not json.is_array(v) then return fail("E_INVALID_ARGS", name .. " must be an array") end
  local out = {}
  local seen = {}
  for i = 1, #v do
    local s = v[i]
    if not is_string(s) then return fail("E_INVALID_ARGS", name .. " items must be strings") end
    if not allowed[s] then return fail("E_INVALID_ARGS", "invalid value in " .. name .. ": " .. s) end
    if seen[s] then return fail("E_INVALID_ARGS", "duplicate value in " .. name .. ": " .. s) end
    seen[s] = true
    out[#out + 1] = s
  end
  if required and #out == 0 then return fail("E_INVALID_ARGS", name .. " must not be empty") end
  return out
end

local function arg_int_array(args, name, required, minv, maxv, max_items)
  local v = args[name]
  if v == nil or v == json.null then
    if required then return fail("E_INVALID_ARGS", name .. " is required") end
    return nil
  end
  if not json.is_array(v) then return fail("E_INVALID_ARGS", name .. " must be an array") end
  if max_items ~= nil and #v > max_items then
    return fail("E_INVALID_ARGS", string.format("%s must have at most %d items", name, max_items))
  end
  local out = {}
  for i = 1, #v do
    local n = v[i]
    if not is_int(n) then return fail("E_INVALID_ARGS", name .. " items must be integers") end
    if minv ~= nil and n < minv then return fail("E_INVALID_ARGS", name .. " item too small") end
    if maxv ~= nil and n > maxv then return fail("E_INVALID_ARGS", name .. " item too large") end
    out[i] = n
  end
  return out
end

-- Context helpers ---------------------------------------------------------

local function get_room_context()
  local okp, p = pcall(function() return Isaac.GetPlayer(0) end)
  local okg, g = pcall(function() return Game() end)
  if not okp or p == nil or not okg or g == nil then
    return nil, "E_GAME_STATE", "game is not in an active run"
  end
  local okr, room = pcall(function() return g:GetRoom() end)
  if not okr or room == nil then
    return nil, "E_GAME_STATE", "room is not available"
  end
  local okl, level = pcall(function() return g:GetLevel() end)
  if not okl then level = nil end
  return { player = p, game = g, room = room, level = level }
end

local function ptr_hash_of(e)
  local ok, v = pcall(function() return GetPtrHash(e) end)
  if ok and is_finite(v) then return v end
  return nil
end

local function entity_type(e)
  local ok, v = pcall(function() return e.Type end)
  if ok and is_finite(v) then return v end
  return nil
end

local function find_entity(ptr)
  local p = Isaac.GetPlayer(0)
  if p ~= nil then
    local ph = ptr_hash_of(p)
    if ph ~= nil and ph == ptr then return p end
  end
  local ok, entities = pcall(function() return Isaac.GetRoomEntities() end)
  if not ok or entities == nil then return nil end
  for i = 1, #entities do
    local e = entities[i]
    local ph = ptr_hash_of(e)
    if ph ~= nil and ph == ptr then return e end
  end
  return nil
end

local function entity_category(e)
  local t = entity_type(e)
  if t == nil or t == 1 then return nil end
  if t == 3 then return "familiars" end
  if t == 4 then return "bombs" end
  if t == 5 then return "pickups" end
  if t == 2 or t == 7 or t == 8 or t == 9 then return "bullets" end
  if t == 1000 then return "effects" end
  if t >= 10 and t < 1000 then return "enemies" end
  return "other"
end

local function entity_id_fields(e)
  return {
    type = entity_type(e) or 0,
    variant = (pcall(function() return e.Variant end)) and e.Variant or 0,
    subtype = (pcall(function() return e.SubType end)) and e.SubType or 0,
  }
end

local function position_of(e)
  local okx, x = pcall(function() return e.Position.X end)
  local oky, y = pcall(function() return e.Position.Y end)
  if okx and oky and is_finite(x) and is_finite(y) then return x, y end
  return nil, nil
end

-- Health / resource helpers ----------------------------------------------

local HEALTH_FIELDS = {
  "hearts", "max_hearts", "soul_hearts", "black_hearts", "bone_hearts",
  "rotten_hearts", "broken_hearts", "golden_hearts", "eternal_hearts", "jar_hearts",
}

local function read_health(p)
  return {
    hearts = p:GetHearts(),
    max_hearts = p:GetMaxHearts(),
    soul_hearts = p:GetSoulHearts(),
    black_hearts = p:GetBlackHearts(),
    bone_hearts = p:GetBoneHearts(),
    rotten_hearts = p:GetRottenHearts(),
    broken_hearts = p:GetBrokenHearts(),
    golden_hearts = p:GetGoldenHearts(),
    eternal_hearts = p:GetEternalHearts(),
    jar_hearts = p:GetJarHearts(),
  }
end

local function clear_health(p)
  local b = p:GetBrokenHearts()
  if b > 0 then p:AddBrokenHearts(-b) end
  local bone = p:GetBoneHearts()
  if bone > 0 then p:AddBoneHearts(-bone) end
  local golden = p:GetGoldenHearts()
  if golden > 0 then p:AddGoldenHearts(-golden) end
  local jar = p:GetJarHearts()
  if jar > 0 then p:AddJarHearts(-jar) end
  local eternal = p:GetEternalHearts()
  if eternal > 0 then p:AddEternalHearts(-eternal) end
  local guard = 0
  while p:GetRottenHearts() > 0 and guard < 32 do
    p:AddRottenHearts(-2)
    guard = guard + 1
  end
  if p:GetSoulHearts() > 0 then p:AddSoulHearts(-p:GetSoulHearts()) end
  if p:GetBlackHearts() > 0 then p:AddBlackHearts(-p:GetBlackHearts()) end
  if p:GetSoulHearts() > 0 then p:AddSoulHearts(-p:GetSoulHearts()) end
  if p:GetHearts() > 0 then p:AddHearts(-p:GetHearts()) end
  if p:GetMaxHearts() > 0 then p:AddMaxHearts(-p:GetMaxHearts(), true) end
end

local function build_health(p, target)
  local rotten = target.rotten_hearts or 0
  local soul = target.soul_hearts or 0
  local black = target.black_hearts or 0
  local pure_soul = soul - black
  local pure_red = (target.hearts or 0) - 2 * rotten
  if (target.max_hearts or 0) > 0 then p:AddMaxHearts(target.max_hearts, true) end
  if pure_red > 0 then p:AddHearts(pure_red) end
  if rotten > 0 then p:AddRottenHearts(2 * rotten) end
  if pure_soul > 0 then p:AddSoulHearts(pure_soul) end
  if black > 0 then p:AddBlackHearts(black) end
  if (target.bone_hearts or 0) > 0 then p:AddBoneHearts(target.bone_hearts) end
  if (target.broken_hearts or 0) > 0 then p:AddBrokenHearts(target.broken_hearts) end
  if (target.golden_hearts or 0) > 0 then p:AddGoldenHearts(target.golden_hearts) end
  if (target.eternal_hearts or 0) > 0 then p:AddEternalHearts(target.eternal_hearts) end
  if (target.jar_hearts or 0) > 0 then p:AddJarHearts(target.jar_hearts) end
end

local function read_resources(p)
  return {
    coins = p:GetNumCoins(),
    bombs = p:GetNumBombs(),
    keys = p:GetNumKeys(),
    golden_key = p:HasGoldenKey(),
    golden_bomb = p:HasGoldenBomb(),
    giga_bombs = p:GetNumGigaBombs(),
    soul_charges = p:GetSoulCharge(),
    blood_charges = p:GetBloodCharge(),
    poop_mana = p:GetPoopMana(),
  }
end

local STAT_PROPS = {
  move_speed = "MoveSpeed",
  fire_delay = "FireDelay",
  max_fire_delay = "MaxFireDelay",
  damage = "Damage",
  tear_range = "TearRange",
  shot_speed = "ShotSpeed",
  luck = "Luck",
  tear_height = "TearHeight",
  tear_falling_speed = "TearFallingSpeed",
  tear_falling_acceleration = "TearFallingAcceleration",
}

local function read_stats(p, fields)
  local out = {}
  for _, name in ipairs(fields) do
    local prop = STAT_PROPS[name]
    out[name] = p[prop]
  end
  return out
end

-- Handlers ----------------------------------------------------------------

local function cmd_ping(args)
  local a, e, m = check_object(args)
  if not a then return fail(e, m) end
  local extra = reject_unknown(a, {})
  if extra == nil then return fail("E_INVALID_ARGS", "unexpected args") end
  return { pong = true }
end

local function cmd_capabilities(args)
  local a, e, m = check_object(args)
  if not a then return fail(e, m) end
  if next(a) ~= nil then return fail("E_INVALID_ARGS", "capabilities takes no arguments") end
  local names = {}
  for name in pairs(HANDLERS) do names[#names + 1] = name end
  table.sort(names)
  return { operations = json.array(names) }
end

local function cmd_scene_clear(args)
  local a, e, m = check_object(args)
  if not a then return fail(e, m) end
  local allowed = {
    enemies = true, pickups = true, bullets = true, effects = true,
    familiars = true, bombs = true, grid = true, other = true,
  }
  local unk = reject_unknown(a, { categories = true })
  if unk == nil then return fail("E_INVALID_ARGS", "unknown argument") end
  local selected, ce, cm = arg_string_array(a, "categories", false, allowed)
  if selected == nil and a.categories ~= nil and a.categories ~= json.null then
    return fail(ce, cm)
  end
  if selected ~= nil and #selected == 0 then
    return fail("E_INVALID_ARGS", "categories must not be empty when provided")
  end
  local ctx, ge, gm = get_room_context()
  if not ctx then return fail(ge, gm) end
  local cat_order = { "enemies", "pickups", "bullets", "effects", "familiars", "bombs", "grid", "other" }
  local active = {}
  local categories = {}
  if selected == nil then
    for _, c in ipairs(cat_order) do active[c] = true; categories[#categories + 1] = c end
  else
    for _, c in ipairs(cat_order) do
      for _, want in ipairs(selected) do
        if want == c then active[c] = true; categories[#categories + 1] = c; break end
      end
    end
  end
  local removed = {}
  for _, c in ipairs(cat_order) do removed[c] = 0 end
  local ok, entities = pcall(function() return Isaac.GetRoomEntities() end)
  if ok and entities ~= nil then
    for i = 1, #entities do
      local ent = entities[i]
      local cat = entity_category(ent)
      if cat ~= nil and active[cat] then
        local okr, err = pcall(function() ent:Remove() end)
        if okr then removed[cat] = removed[cat] + 1 else
          return fail("E_OPERATION_FAILED", "remove entity failed: " .. tostring(err))
        end
      end
    end
  end
  if active.grid then
    local room = ctx.room
    local size = room:GetGridSize()
    for idx = 0, size - 1 do
      local ge_ent = room:GetGridEntity(idx)
      if ge_ent ~= nil then
        local gt = ge_ent:GetType()
        if gt ~= 15 and gt ~= 16 then
          room:RemoveGridEntity(idx, 0, false)
          removed.grid = removed.grid + 1
        end
      end
    end
  end
  local total = 0
  for _, c in ipairs(categories) do
    if c ~= "grid" then total = total + removed[c] end
  end
  total = total + removed.grid
  return { categories = json.array(categories), removed = removed, total = total }
end

local function cmd_spawn_entity(args)
  local a, e, m = check_object(args)
  if not a then return fail(e, m) end
  local unk = reject_unknown(a, {
    type = true, variant = true, subtype = true, x = true, y = true,
    velocity_x = true, velocity_y = true,
  })
  if unk == nil then return fail("E_INVALID_ARGS", "unknown argument") end
  local etype, ee, em = arg_int(a, "type", true, nil, 2, 1000)
  if not etype then return fail(ee, em) end
  local variant, ve, vm = arg_int(a, "variant", false, 0, 0, 100000)
  if not variant then return fail(ve, vm) end
  local subtype, se, sm = arg_int(a, "subtype", false, 0, 0, 100000)
  if not subtype then return fail(se, sm) end
  local x, xe, xm = arg_num(a, "x", true, nil, -10000, 10000)
  if not x then return fail(xe, xm) end
  local y, ye, ym = arg_num(a, "y", true, nil, -10000, 10000)
  if not y then return fail(ye, ym) end
  local vx, vxe, vxm = arg_num(a, "velocity_x", false, 0, -100, 100)
  if not vx then return fail(vxe, vxm) end
  local vy, vye, vym = arg_num(a, "velocity_y", false, 0, -100, 100)
  if not vy then return fail(vye, vym) end
  local ctx, ge, gm = get_room_context()
  if not ctx then return fail(ge, gm) end
  local pos = Vector(x, y)
  local ok_in, in_room = pcall(function() return ctx.room:IsPositionInRoom(pos, 0) end)
  if not ok_in or not in_room then return fail("E_OUT_OF_ROOM", "spawn position is outside the room") end
  local ok, ent = pcall(function()
    return Isaac.Spawn(etype, variant, subtype, pos, Vector(vx, vy), nil)
  end)
  if not ok then return fail("E_OPERATION_FAILED", "spawn failed: " .. tostring(ent)) end
  if ent == nil then return fail("E_OPERATION_FAILED", "spawn returned nil") end
  local okd, alive = pcall(function() return ent:Exists() end)
  if okd and alive == false then return fail("E_OPERATION_FAILED", "spawned entity does not exist") end
  local ph = ptr_hash_of(ent)
  local px, py = position_of(ent)
  local ids = entity_id_fields(ent)
  return {
    ptr_hash = ph,
    index = (pcall(function() return ent.Index end)) and ent.Index or 0,
    type = ids.type, variant = ids.variant, subtype = ids.subtype,
    x = px ~= nil and px or x,
    y = py ~= nil and py or y,
  }
end

local function cmd_remove_entity(args)
  local a, e, m = check_object(args)
  if not a then return fail(e, m) end
  if reject_unknown(a, { ptr_hash = true }) == nil then return fail("E_INVALID_ARGS", "unknown argument") end
  local ptr, pe, pm = arg_int(a, "ptr_hash", true, nil, 0, 4294967295)
  if not ptr then return fail(pe, pm) end
  local ent = find_entity(ptr)
  if ent == nil then return fail("E_NOT_FOUND", "entity not found") end
  local ids = entity_id_fields(ent)
  local ok, err = pcall(function() ent:Remove() end)
  if not ok then return fail("E_OPERATION_FAILED", "remove failed: " .. tostring(err)) end
  return { ptr_hash = ptr, type = ids.type, variant = ids.variant, subtype = ids.subtype }
end

local function cmd_spawn_grid_entity(args)
  local a, e, m = check_object(args)
  if not a then return fail(e, m) end
  local unk = reject_unknown(a, {
    grid_index = true, type = true, variant = true, seed = true, var_data = true,
  })
  if unk == nil then return fail("E_INVALID_ARGS", "unknown argument") end
  local idx, ie, im = arg_int(a, "grid_index", true, nil, 0, 10000)
  if not idx then return fail(ie, im) end
  local gtype, te, tm = arg_int(a, "type", true, nil, 1, 30)
  if not gtype then return fail(te, tm) end
  local variant, ve, vm = arg_int(a, "variant", false, 0, 0, 10000)
  if not variant then return fail(ve, vm) end
  local seed, sd_e, sd_m = arg_int(a, "seed", false, 0, 0, 2147483647)
  if not seed then return fail(sd_e, sd_m) end
  local var_data, vd_e, vd_m = arg_int(a, "var_data", false, 0, 0, 2147483647)
  if not var_data then return fail(vd_e, vd_m) end
  local ctx, ge, gm = get_room_context()
  if not ctx then return fail(ge, gm) end
  local room = ctx.room
  if idx >= room:GetGridSize() then return fail("E_OUT_OF_ROOM", "grid_index is outside the room") end
  if room:GetGridEntity(idx) ~= nil then
    return fail("E_OPERATION_FAILED", "grid cell is already occupied")
  end
  if seed == 0 then
    -- Several grid types assert on RNG Seed == 0.  Derive a nonzero seed.
    local base = 0
    local okt, now = pcall(function() return Isaac.GetTime() end)
    if okt and is_finite(now) then base = math.floor(now) % 1000000000 end
    seed = (base + idx * 7919 + gtype * 104729) % 2147483647
    if seed <= 0 then seed = 1 end
  end
  local ok, created = pcall(function()
    return room:SpawnGridEntity(idx, gtype, variant, seed, var_data)
  end)
  if not ok then return fail("E_OPERATION_FAILED", "grid spawn failed: " .. tostring(created)) end
  local ge_ent = room:GetGridEntity(idx)
  if created == false or ge_ent == nil then
    return fail("E_OPERATION_FAILED", "grid spawn was not created")
  end
  local px, py = position_of(ge_ent)
  return {
    grid_index = idx,
    type = ge_ent:GetType(),
    variant = ge_ent:GetVariant(),
    x = px or 0, y = py or 0,
  }
end

local function cmd_remove_grid_entity(args)
  local a, e, m = check_object(args)
  if not a then return fail(e, m) end
  if reject_unknown(a, { grid_index = true }) == nil then return fail("E_INVALID_ARGS", "unknown argument") end
  local idx, ie, im = arg_int(a, "grid_index", true, nil, 0, 10000)
  if not idx then return fail(ie, im) end
  local ctx, ge, gm = get_room_context()
  if not ctx then return fail(ge, gm) end
  local room = ctx.room
  if idx >= room:GetGridSize() then return fail("E_OUT_OF_ROOM", "grid_index is outside the room") end
  local ge_ent = room:GetGridEntity(idx)
  if ge_ent == nil then return fail("E_NOT_FOUND", "grid entity not found") end
  local gt = ge_ent:GetType()
  if gt == 15 or gt == 16 then
    return fail("E_UNSUPPORTED_TARGET", "wall/door grid entities cannot be removed")
  end
  local gv = ge_ent:GetVariant()
  local px, py = position_of(ge_ent)
  local ok, err = pcall(function() room:RemoveGridEntity(idx, 0, false) end)
  if not ok then return fail("E_OPERATION_FAILED", "grid remove failed: " .. tostring(err)) end
  return { grid_index = idx, type = gt, variant = gv, x = px or 0, y = py or 0 }
end

local function cmd_move_entity(args)
  local a, e, m = check_object(args)
  if not a then return fail(e, m) end
  local unk = reject_unknown(a, {
    ptr_hash = true, x = true, y = true, velocity_x = true, velocity_y = true,
  })
  if unk == nil then return fail("E_INVALID_ARGS", "unknown argument") end
  local ptr, pe, pm = arg_int(a, "ptr_hash", true, nil, 0, 4294967295)
  if not ptr then return fail(pe, pm) end
  local x, xe, xm = arg_num(a, "x", true, nil, -10000, 10000)
  if not x then return fail(xe, xm) end
  local y, ye, ym = arg_num(a, "y", true, nil, -10000, 10000)
  if not y then return fail(ye, ym) end
  local has_vx = a.velocity_x ~= nil and a.velocity_x ~= json.null
  local has_vy = a.velocity_y ~= nil and a.velocity_y ~= json.null
  local vx, vy = nil, nil
  if has_vx then
    local vxe, vxm
    vx, vxe, vxm = arg_num(a, "velocity_x", false, nil, -100, 100)
    if not vx then return fail(vxe, vxm) end
  end
  if has_vy then
    local vye, vym
    vy, vye, vym = arg_num(a, "velocity_y", false, nil, -100, 100)
    if not vy then return fail(vye, vym) end
  end
  local ctx, ge, gm = get_room_context()
  if not ctx then return fail(ge, gm) end
  local pos = Vector(x, y)
  local ok_in, in_room = pcall(function() return ctx.room:IsPositionInRoom(pos, 0) end)
  if not ok_in or not in_room then return fail("E_OUT_OF_ROOM", "target position is outside the room") end
  local ent = find_entity(ptr)
  if ent == nil then return fail("E_NOT_FOUND", "entity not found") end
  local ok, err = pcall(function()
    ent.Position = Vector(x, y)
    if has_vx or has_vy then
      local cur = ent.Velocity
      local nx = has_vx and vx or cur.X
      local ny = has_vy and vy or cur.Y
      ent.Velocity = Vector(nx, ny)
    end
  end)
  if not ok then return fail("E_OPERATION_FAILED", "move failed: " .. tostring(err)) end
  local px, py = position_of(ent)
  local v = ent.Velocity
  return {
    ptr_hash = ptr,
    x = px or x, y = py or y,
    velocity_x = (v ~= nil and v.X) or 0,
    velocity_y = (v ~= nil and v.Y) or 0,
  }
end

local function cmd_set_entity_charmed(args)
  local a, e, m = check_object(args)
  if not a then return fail(e, m) end
  local unk = reject_unknown(a, { ptr_hash = true, charmed = true, duration_frames = true })
  if unk == nil then return fail("E_INVALID_ARGS", "unknown argument") end
  local ptr, pe, pm = arg_int(a, "ptr_hash", true, nil, 0, 4294967295)
  if not ptr then return fail(pe, pm) end
  local charmed, ce, cm = arg_bool(a, "charmed", true, nil)
  if charmed == nil then return fail(ce, cm) end
  local duration, de, dm = arg_int(a, "duration_frames", false, 600, 1, 3600)
  if not duration then return fail(de, dm) end
  local ctx, ge, gm = get_room_context()
  if not ctx then return fail(ge, gm) end
  local ent = find_entity(ptr)
  if ent == nil then return fail("E_NOT_FOUND", "entity not found") end
  local ok_enemy, is_enemy = pcall(function() return ent:IsEnemy() end)
  if not ok_enemy or not is_enemy then
    return fail("E_UNSUPPORTED_TARGET", "only enemy entities can be charmed")
  end
  local ok, err = pcall(function()
    if charmed then
      ent:AddCharmed(EntityRef(ctx.player), duration)
    else
      ent:ClearEntityFlags(256 + 536870912)
    end
  end)
  if not ok then return fail("E_OPERATION_FAILED", "charm update failed: " .. tostring(err)) end
  return {
    ptr_hash = ptr,
    charmed = ent:HasEntityFlags(256),
    is_friendly = ent:HasEntityFlags(536870912),
    entity_flags = ent:GetEntityFlags(),
  }
end

local function cmd_player_set_active_items(args)
  local a, e, m = check_object(args)
  if not a then return fail(e, m) end
  local allowed = {
    primary = true, secondary = true, pocket = true, pocket_single_use = true,
    primary_charge = true, secondary_charge = true, pocket_charge = true,
    pocket_single_use_charge = true,
  }
  if reject_unknown(a, allowed) == nil then return fail("E_INVALID_ARGS", "unknown argument") end
  local slot_names = { "primary", "secondary", "pocket", "pocket_single_use" }
  local items = {}
  local charges = {}
  for i = 1, 4 do
    local item, ie, im = arg_int(a, slot_names[i], false, 0, 0, 800)
    if not item then return fail(ie, im) end
    items[i] = item
    local charge, ce, cm = arg_int(a, slot_names[i] .. "_charge", false, nil, 0, 1000)
    if not charge and a[slot_names[i] .. "_charge"] ~= nil and a[slot_names[i] .. "_charge"] ~= json.null then
      return fail(ce, cm)
    end
    charges[i] = charge
  end
  local ctx, ge, gm = get_room_context()
  if not ctx then return fail(ge, gm) end
  local p = ctx.player
  if items[2] ~= 0 and not p:HasCollectible(534) then
    return fail("E_OPERATION_FAILED", "secondary active slot requires Schoolbag (collectible 534)")
  end
  local ok, err = pcall(function()
    local guard = 0
    while guard < 16 do
      local removed_one = false
      for s = 0, 3 do
        local item = p:GetActiveItem(s)
        if item ~= 0 then
          p:SetActiveCharge(0, s)
          p:RemoveCollectible(item)
          removed_one = true
          break
        end
      end
      if not removed_one then break end
      guard = guard + 1
    end
    for s = 3, 0, -1 do
      if p:GetActiveItem(s) ~= 0 then
        p:SetPocketActiveItem(0, s, true)
      end
    end
    for s = 0, 3 do
      if items[s + 1] ~= 0 then
        p:SetPocketActiveItem(items[s + 1], s, true)
      end
    end
    for s = 0, 3 do
      if items[s + 1] ~= 0 and charges[s + 1] ~= nil then
        p:SetActiveCharge(charges[s + 1], s)
      end
    end
  end)
  if not ok then return fail("E_OPERATION_FAILED", "active item update failed: " .. tostring(err)) end
  local actual_items = {}
  for s = 0, 3 do actual_items[s + 1] = p:GetActiveItem(s) end
  local diffs = {}
  for s = 1, 4 do
    if actual_items[s] ~= items[s] then
      diffs[#diffs + 1] = string.format("slot%d=%s/%s", s - 1, tostring(actual_items[s]), tostring(items[s]))
    end
  end
  if #diffs > 0 then
    return fail("E_OPERATION_FAILED", "active item target not reached: " .. table.concat(diffs, ", "))
  end
  local out = json.array({})
  for s = 0, 3 do
    out[#out + 1] = {
      slot = s,
      item_id = p:GetActiveItem(s),
      charge = p:GetActiveCharge(s),
    }
  end
  return { active_items = out }
end

local function cmd_player_set_health(args)
  local a, e, m = check_object(args)
  if not a then return fail(e, m) end
  local allowed = {}
  for _, name in ipairs(HEALTH_FIELDS) do allowed[name] = true end
  if reject_unknown(a, allowed) == nil then return fail("E_INVALID_ARGS", "unknown argument") end
  local has_any = false
  for _, name in ipairs(HEALTH_FIELDS) do
    if a[name] ~= nil and a[name] ~= json.null then has_any = true; break end
  end
  if not has_any then return fail("E_INVALID_ARGS", "at least one health field is required") end
  local ctx, ge, gm = get_room_context()
  if not ctx then return fail(ge, gm) end
  local p = ctx.player
  local current = read_health(p)
  local target = {}
  local ranges = {
    hearts = { 0, 48 }, max_hearts = { 0, 48 }, soul_hearts = { 0, 48 },
    black_hearts = { 0, 48 }, bone_hearts = { 0, 12 }, rotten_hearts = { 0, 12 },
    broken_hearts = { 0, 12 }, golden_hearts = { 0, 12 }, eternal_hearts = { 0, 1 },
    jar_hearts = { 0, 8 },
  }
  for _, name in ipairs(HEALTH_FIELDS) do
    local r = ranges[name]
    local val, ve, vm = arg_int(a, name, false, current[name], r[1], r[2])
    if val == nil then return fail(ve, vm) end
    target[name] = val
  end
  if target.hearts > target.max_hearts then
    return fail("E_INVALID_ARGS", "hearts must be <= max_hearts")
  end
  if target.hearts < 2 * target.rotten_hearts then
    return fail("E_INVALID_ARGS", "hearts must include 2 half-hearts per rotten heart")
  end
  if target.black_hearts > target.soul_hearts then
    return fail("E_INVALID_ARGS", "black_hearts must be <= soul_hearts")
  end
  if target.hearts + target.soul_hearts + target.bone_hearts <= 0 then
    return fail("E_INVALID_ARGS", "health target would leave the player with no hearts")
  end
  local ok, err = pcall(function()
    clear_health(p)
    build_health(p, target)
  end)
  if not ok then return fail("E_OPERATION_FAILED", "health update failed: " .. tostring(err)) end
  local actual = read_health(p)
  local diffs = {}
  for _, name in ipairs(HEALTH_FIELDS) do
    if actual[name] ~= target[name] then
      diffs[#diffs + 1] = string.format("%s=%s/%s", name, tostring(actual[name]), tostring(target[name]))
    end
  end
  if #diffs > 0 then
    return fail("E_OPERATION_FAILED", "health target not reached: " .. table.concat(diffs, ", "))
  end
  return actual
end

local function cmd_player_set_resources(args)
  local a, e, m = check_object(args)
  if not a then return fail(e, m) end
  local allowed = {
    coins = true, bombs = true, keys = true, golden_key = true, golden_bomb = true,
    giga_bombs = true, soul_charges = true, blood_charges = true, poop_mana = true,
  }
  if reject_unknown(a, allowed) == nil then return fail("E_INVALID_ARGS", "unknown argument") end
  local has_any = false
  for k in pairs(a) do
    if a[k] ~= nil and a[k] ~= json.null then has_any = true; break end
  end
  if not has_any then return fail("E_INVALID_ARGS", "at least one resource field is required") end
  local ctx, ge, gm = get_room_context()
  if not ctx then return fail(ge, gm) end
  local p = ctx.player
  local targets = {}
  local function get_int(name, minv, maxv)
    return arg_int(a, name, false, nil, minv, maxv)
  end
  local v, ie, im
  v, ie, im = get_int("coins", 0, 999); if v == nil and a.coins ~= nil and a.coins ~= json.null then return fail(ie, im) end; targets.coins = v
  v, ie, im = get_int("bombs", 0, 99); if not v and a.bombs ~= nil then return fail(ie, im) end; targets.bombs = v
  v, ie, im = get_int("keys", 0, 99); if not v and a.keys ~= nil then return fail(ie, im) end; targets.keys = v
  v, ie, im = get_int("giga_bombs", 0, 1); if v == nil and a.giga_bombs ~= nil and a.giga_bombs ~= json.null then return fail(ie, im) end; targets.giga_bombs = v
  v, ie, im = get_int("soul_charges", 0, 99); if v == nil and a.soul_charges ~= nil and a.soul_charges ~= json.null then return fail(ie, im) end; targets.soul_charges = v
  v, ie, im = get_int("blood_charges", 0, 99); if v == nil and a.blood_charges ~= nil and a.blood_charges ~= json.null then return fail(ie, im) end; targets.blood_charges = v
  v, ie, im = get_int("poop_mana", 0, 9); if v == nil and a.poop_mana ~= nil and a.poop_mana ~= json.null then return fail(ie, im) end; targets.poop_mana = v
  local gk, gke, gkm = arg_bool(a, "golden_key", false, nil)
  if gk == nil and a.golden_key ~= nil and a.golden_key ~= json.null then return fail(gke, gkm) end
  targets.golden_key = gk
  local gb, gbe, gbm = arg_bool(a, "golden_bomb", false, nil)
  if gb == nil and a.golden_bomb ~= nil and a.golden_bomb ~= json.null then return fail(gbe, gbm) end
  targets.golden_bomb = gb
  local ok, err = pcall(function()
    if targets.coins ~= nil then p:AddCoins(targets.coins - p:GetNumCoins()) end
    if targets.bombs ~= nil then p:AddBombs(targets.bombs - p:GetNumBombs()) end
    if targets.keys ~= nil then p:AddKeys(targets.keys - p:GetNumKeys()) end
    if targets.golden_key ~= nil then
      local cur = p:HasGoldenKey()
      if targets.golden_key and not cur then p:AddGoldenKey()
      elseif not targets.golden_key and cur then p:RemoveGoldenKey() end
    end
    if targets.golden_bomb ~= nil then
      local cur = p:HasGoldenBomb()
      if targets.golden_bomb and not cur then p:AddGoldenBomb()
      elseif not targets.golden_bomb and cur then p:RemoveGoldenBomb() end
    end
    if targets.giga_bombs ~= nil then
      local cur = p:GetNumGigaBombs()
      if targets.giga_bombs ~= cur then
        p:AddGigaBombs(targets.giga_bombs > 0 and 1 or -1)
      end
    end
    if targets.soul_charges ~= nil then p:SetSoulCharge(targets.soul_charges) end
    if targets.blood_charges ~= nil then p:SetBloodCharge(targets.blood_charges) end
    if targets.poop_mana ~= nil then
      local delta = targets.poop_mana - p:GetPoopMana()
      if delta ~= 0 then p:AddPoopMana(delta) end
    end
  end)
  if not ok then return fail("E_OPERATION_FAILED", "resource update failed: " .. tostring(err)) end
  local actual = read_resources(p)
  local diffs = {}
  for name, want in pairs(targets) do
    if want ~= nil and actual[name] ~= want then
      diffs[#diffs + 1] = string.format("%s=%s/%s", name, tostring(actual[name]), tostring(want))
    end
  end
  if #diffs > 0 then
    return fail("E_OPERATION_FAILED", "resource target not reached: " .. table.concat(diffs, ", "))
  end
  return actual
end

local STAT_RANGES = {
  move_speed = { 0, 10 },
  fire_delay = { -10, 100 },
  max_fire_delay = { 0, 100 },
  damage = { 0, 100 },
  tear_range = { 0, 2000 },
  shot_speed = { 0, 10 },
  luck = { -100, 100 },
  tear_height = { -100, 100 },
  tear_falling_speed = { -100, 100 },
  tear_falling_acceleration = { -100, 100 },
}
local STAT_ORDER = {
  "move_speed", "fire_delay", "max_fire_delay", "damage", "tear_range",
  "shot_speed", "luck", "tear_height", "tear_falling_speed", "tear_falling_acceleration",
}

local function cmd_player_set_stats(args)
  local a, e, m = check_object(args)
  if not a then return fail(e, m) end
  local allowed = {}
  for _, name in ipairs(STAT_ORDER) do allowed[name] = true end
  if reject_unknown(a, allowed) == nil then return fail("E_INVALID_ARGS", "unknown argument") end
  local has_any = false
  for _, name in ipairs(STAT_ORDER) do
    if a[name] ~= nil and a[name] ~= json.null then has_any = true; break end
  end
  if not has_any then return fail("E_INVALID_ARGS", "at least one stat field is required") end
  local vals = {}
  local fields = {}
  for _, name in ipairs(STAT_ORDER) do
    if a[name] ~= nil and a[name] ~= json.null then
      local r = STAT_RANGES[name]
      local v, ve, vm = arg_num(a, name, false, nil, r[1], r[2])
      if not v then return fail(ve, vm) end
      vals[name] = v
      fields[#fields + 1] = name
    end
  end
  local ctx, ge, gm = get_room_context()
  if not ctx then return fail(ge, gm) end
  local p = ctx.player
  local ok, err = pcall(function()
    for _, name in ipairs(fields) do
      p[STAT_PROPS[name]] = vals[name]
    end
  end)
  if not ok then return fail("E_OPERATION_FAILED", "stat update failed: " .. tostring(err)) end
  return read_stats(p, fields)
end

local function cmd_player_set_card(args)
  local a, e, m = check_object(args)
  if not a then return fail(e, m) end
  if reject_unknown(a, { slot = true, card_id = true }) == nil then
    return fail("E_INVALID_ARGS", "unknown argument")
  end
  local slot, se, sm = arg_int(a, "slot", false, 0, 0, 3)
  if not slot then return fail(se, sm) end
  local card_id, ce, cm = arg_int(a, "card_id", true, nil, 0, 1000)
  if not card_id then return fail(ce, cm) end
  local ctx, ge, gm = get_room_context()
  if not ctx then return fail(ge, gm) end
  local p = ctx.player
  local max_pocket = p:GetMaxPocketItems()
  if slot >= max_pocket then
    return fail("E_INVALID_ARGS", "slot exceeds max_pocket_items")
  end
  local ok, err = pcall(function() p:SetCard(slot, card_id) end)
  if not ok then return fail("E_OPERATION_FAILED", "SetCard failed: " .. tostring(err)) end
  if p:GetCard(slot) ~= card_id then
    return fail("E_OPERATION_FAILED", "card target not reached")
  end
  return { slot = slot, card = p:GetCard(slot), pill = p:GetPill(slot) }
end

local function cmd_player_set_pill(args)
  local a, e, m = check_object(args)
  if not a then return fail(e, m) end
  if reject_unknown(a, { slot = true, pill_color = true }) == nil then
    return fail("E_INVALID_ARGS", "unknown argument")
  end
  local slot, se, sm = arg_int(a, "slot", false, 0, 0, 3)
  if not slot then return fail(se, sm) end
  local pill_color, pe, pm = arg_int(a, "pill_color", true, nil, 0, 14)
  if not pill_color then return fail(pe, pm) end
  local ctx, ge, gm = get_room_context()
  if not ctx then return fail(ge, gm) end
  local p = ctx.player
  local max_pocket = p:GetMaxPocketItems()
  if slot >= max_pocket then
    return fail("E_INVALID_ARGS", "slot exceeds max_pocket_items")
  end
  local ok, err = pcall(function() p:SetPill(slot, pill_color) end)
  if not ok then return fail("E_OPERATION_FAILED", "SetPill failed: " .. tostring(err)) end
  if p:GetPill(slot) ~= pill_color then
    return fail("E_OPERATION_FAILED", "pill target not reached")
  end
  return { slot = slot, card = p:GetCard(slot), pill = p:GetPill(slot) }
end

local function cmd_player_set_trinkets(args)
  local a, e, m = check_object(args)
  if not a then return fail(e, m) end
  if reject_unknown(a, { trinket_ids = true }) == nil then
    return fail("E_INVALID_ARGS", "unknown argument")
  end
  local ids, ie, im = arg_int_array(a, "trinket_ids", true, 1, 1000, 4)
  if not ids then return fail(ie, im) end
  local ctx, ge, gm = get_room_context()
  if not ctx then return fail(ge, gm) end
  local p = ctx.player
  local max_trinkets = p:GetMaxTrinkets()
  if max_trinkets < 1 then max_trinkets = 1 end
  if #ids > max_trinkets then
    return fail("E_INVALID_ARGS", "trinket_ids exceeds max_trinkets")
  end
  local ok, err = pcall(function()
    local guard = 0
    while guard < 32 do
      local removed_one = false
      for s = 0, max_trinkets - 1 do
        local cur = p:GetTrinket(s)
        if cur ~= 0 then
          if p:TryRemoveTrinket(cur) then removed_one = true end
          break
        end
      end
      if not removed_one then break end
      guard = guard + 1
    end
    for i = 1, #ids do
      if ids[i] ~= 0 then p:AddTrinket(ids[i]) end
    end
  end)
  if not ok then return fail("E_OPERATION_FAILED", "trinket update failed: " .. tostring(err)) end
  local slots = json.array({})
  for s = 0, max_trinkets - 1 do
    slots[#slots + 1] = { slot = s, trinket_type = p:GetTrinket(s) }
  end
  local diffs = {}
  for s = 0, max_trinkets - 1 do
    local want = ids[s + 1] or 0
    if p:GetTrinket(s) ~= want then
      diffs[#diffs + 1] = string.format("slot%d=%s/%s", s, tostring(p:GetTrinket(s)), tostring(want))
    end
  end
  if #diffs > 0 then
    return fail("E_OPERATION_FAILED", "trinket target not reached: " .. table.concat(diffs, ", "))
  end
  return { trinkets = slots }
end

local function cmd_player_add_collectible(args)
  local a, e, m = check_object(args)
  if not a then return fail(e, m) end
  local unk = reject_unknown(a, { item_id = true, charge = true, add_consumables = true })
  if unk == nil then return fail("E_INVALID_ARGS", "unknown argument") end
  local item_id, ie, im = arg_int(a, "item_id", true, nil, 1, 800)
  if not item_id then return fail(ie, im) end
  local charge, ce, cm = arg_int(a, "charge", false, 0, 0, 1000)
  if not charge then return fail(ce, cm) end
  local add_consumables, ae, am = arg_bool(a, "add_consumables", false, true)
  if add_consumables == nil then return fail(ae, am) end
  local ctx, ge, gm = get_room_context()
  if not ctx then return fail(ge, gm) end
  local p = ctx.player
  local okc, config = pcall(function() return Isaac.GetItemConfig():GetCollectible(item_id) end)
  if okc and config == nil then return fail("E_INVALID_ARGS", "unknown collectible id") end
  local before = p:GetCollectibleCount()
  local ok, err = pcall(function() p:AddCollectible(item_id, charge, add_consumables) end)
  if not ok then return fail("E_OPERATION_FAILED", "AddCollectible failed: " .. tostring(err)) end
  if not p:HasCollectible(item_id) then
    return fail("E_OPERATION_FAILED", "collectible was not added")
  end
  return {
    item_id = item_id,
    before_count = before,
    after_count = p:GetCollectibleCount(),
    has_collectible = p:HasCollectible(item_id),
  }
end

local function cmd_player_remove_collectible(args)
  local a, e, m = check_object(args)
  if not a then return fail(e, m) end
  if reject_unknown(a, { item_id = true }) == nil then return fail("E_INVALID_ARGS", "unknown argument") end
  local item_id, ie, im = arg_int(a, "item_id", true, nil, 1, 800)
  if not item_id then return fail(ie, im) end
  local ctx, ge, gm = get_room_context()
  if not ctx then return fail(ge, gm) end
  local p = ctx.player
  if not p:HasCollectible(item_id) then
    return fail("E_NOT_FOUND", "collectible is not held")
  end
  local before = p:GetCollectibleCount()
  local ok, err = pcall(function() p:RemoveCollectible(item_id) end)
  if not ok then return fail("E_OPERATION_FAILED", "RemoveCollectible failed: " .. tostring(err)) end
  return {
    item_id = item_id,
    before_count = before,
    after_count = p:GetCollectibleCount(),
    has_collectible = p:HasCollectible(item_id),
  }
end

local function cmd_player_use_active_item(args)
  local a, e, m = check_object(args)
  if not a then return fail(e, m) end
  local unk = reject_unknown(a, { slot = true, show_anim = true, keep_active_item = true })
  if unk == nil then return fail("E_INVALID_ARGS", "unknown argument") end
  local slot, se, sm = arg_int(a, "slot", false, 0, 0, 3)
  if not slot then return fail(se, sm) end
  local show_anim, she, shm = arg_bool(a, "show_anim", false, true)
  if show_anim == nil then return fail(she, shm) end
  local keep, ke, km = arg_bool(a, "keep_active_item", false, false)
  if keep == nil then return fail(ke, km) end
  local ctx, ge, gm = get_room_context()
  if not ctx then return fail(ge, gm) end
  local p = ctx.player
  local item_id = p:GetActiveItem(slot)
  if item_id == 0 then return fail("E_NOT_FOUND", "no active item in slot") end
  local before_charge = p:GetActiveCharge(slot)
  local ok, err = pcall(function()
    p:UseActiveItem(item_id, show_anim, keep, false, false)
  end)
  if not ok then return fail("E_OPERATION_FAILED", "UseActiveItem failed: " .. tostring(err)) end
  return {
    slot = slot,
    item_id = item_id,
    before_charge = before_charge,
    after_charge = p:GetActiveCharge(slot),
    item_after = p:GetActiveItem(slot),
  }
end

local function cmd_room_set_state(args)
  local a, e, m = check_object(args)
  if not a then return fail(e, m) end
  local allowed = { clear = true, ambush_done = true, sacrifice_done = true }
  if reject_unknown(a, allowed) == nil then return fail("E_INVALID_ARGS", "unknown argument") end
  local has_any = false
  for k in pairs(a) do
    if a[k] ~= nil and a[k] ~= json.null then has_any = true; break end
  end
  if not has_any then return fail("E_INVALID_ARGS", "at least one room state field is required") end
  local clear, ce, cm = arg_bool(a, "clear", false, nil)
  if clear == nil and a.clear ~= nil and a.clear ~= json.null then return fail(ce, cm) end
  local ambush, ae, am = arg_bool(a, "ambush_done", false, nil)
  if ambush == nil and a.ambush_done ~= nil and a.ambush_done ~= json.null then return fail(ae, am) end
  local sacrifice, se, sm = arg_bool(a, "sacrifice_done", false, nil)
  if sacrifice == nil and a.sacrifice_done ~= nil and a.sacrifice_done ~= json.null then return fail(se, sm) end
  local ctx, ge, gm = get_room_context()
  if not ctx then return fail(ge, gm) end
  local room = ctx.room
  local ok, err = pcall(function()
    if clear ~= nil then room:SetClear(clear) end
    if ambush ~= nil then room:SetAmbushDone(ambush) end
    if sacrifice ~= nil then room:SetSacrificeDone(sacrifice) end
  end)
  if not ok then return fail("E_OPERATION_FAILED", "room state update failed: " .. tostring(err)) end
  return {
    is_clear = room:IsClear(),
    is_ambush_done = room:IsAmbushDone(),
    is_sacrifice_done = room:IsSacrificeDone(),
  }
end

local function cmd_door_set_state(args)
  local a, e, m = check_object(args)
  if not a then return fail(e, m) end
  local allowed = {
    slot = true, open = true, locked = true,
    current_room_type = true, target_room_type = true,
  }
  if reject_unknown(a, allowed) == nil then return fail("E_INVALID_ARGS", "unknown argument") end
  local slot, se, sm = arg_int(a, "slot", true, nil, 0, 7)
  if not slot then return fail(se, sm) end
  local has_any = false
  for _, k in ipairs({ "open", "locked", "current_room_type", "target_room_type" }) do
    if a[k] ~= nil and a[k] ~= json.null then has_any = true; break end
  end
  if not has_any then return fail("E_INVALID_ARGS", "at least one door state field is required") end
  local open, oe, om = arg_bool(a, "open", false, nil)
  if open == nil and a.open ~= nil and a.open ~= json.null then return fail(oe, om) end
  local locked, le, lm = arg_bool(a, "locked", false, nil)
  if locked == nil and a.locked ~= nil and a.locked ~= json.null then return fail(le, lm) end
  if open == true and locked == true then
    return fail("E_INVALID_ARGS", "door cannot be open and locked at the same time")
  end
  local ct, cte, ctm = arg_int(a, "current_room_type", false, nil, 0, 29)
  if ct == nil and a.current_room_type ~= nil and a.current_room_type ~= json.null then return fail(cte, ctm) end
  local tt, tte, ttm = arg_int(a, "target_room_type", false, nil, 0, 29)
  if tt == nil and a.target_room_type ~= nil and a.target_room_type ~= json.null then return fail(tte, ttm) end
  local ctx, ge, gm = get_room_context()
  if not ctx then return fail(ge, gm) end
  local door = ctx.room:GetDoor(slot)
  if door == nil then return fail("E_NOT_FOUND", "door slot not found") end
  local ok, err = pcall(function()
    if ct ~= nil or tt ~= nil then
      door:SetRoomTypes(ct or door.CurrentRoomType, tt or door.TargetRoomType)
    end
    if locked ~= nil then door:SetLocked(locked) end
    if open == false or (locked == true and open == nil) then door:Close(true) end
    if open == true then door:Open() end
  end)
  if not ok then return fail("E_OPERATION_FAILED", "door update failed: " .. tostring(err)) end
  return {
    slot = slot,
    state = door.State,
    is_open = door:IsOpen(),
    locked = door:IsLocked(),
    current_room_type = door.CurrentRoomType,
    target_room_type = door.TargetRoomType,
  }
end

HANDLERS = {
  ping = cmd_ping,
  capabilities = cmd_capabilities,
  ["scene.clear"] = cmd_scene_clear,
  spawn_entity = cmd_spawn_entity,
  remove_entity = cmd_remove_entity,
  ["spawn_grid_entity"] = cmd_spawn_grid_entity,
  ["remove_grid_entity"] = cmd_remove_grid_entity,
  move_entity = cmd_move_entity,
  set_entity_charmed = cmd_set_entity_charmed,
  ["player.set_active_items"] = cmd_player_set_active_items,
  ["player.set_health"] = cmd_player_set_health,
  ["player.set_resources"] = cmd_player_set_resources,
  ["player.set_stats"] = cmd_player_set_stats,
  ["player.set_card"] = cmd_player_set_card,
  ["player.set_pill"] = cmd_player_set_pill,
  ["player.set_trinkets"] = cmd_player_set_trinkets,
  ["player.add_collectible"] = cmd_player_add_collectible,
  ["player.remove_collectible"] = cmd_player_remove_collectible,
  ["player.use_active_item"] = cmd_player_use_active_item,
  ["room.set_state"] = cmd_room_set_state,
  ["door.set_state"] = cmd_door_set_state,
}

M.handlers = HANDLERS

function M.operation_names()
  local names = {}
  for name in pairs(HANDLERS) do names[#names + 1] = name end
  table.sort(names)
  return names
end

return M
