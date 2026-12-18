-- IsaacVision Observer Mod (read-only)
--
-- Only read-only getters are called in this file.  The mod never spawns,
-- removes, modifies, damages, or moves entities, and never writes persistent
-- mod/game data.  Snapshots are emitted as chunked JSON lines through
-- Isaac.DebugString; dataset/observer/ (transport.py) extracts them from the game log.
--
-- Export protocol: docs/observer_export.md
-- Target model schema: schema_version 0.9

local mod = RegisterMod("IsaacVision Observer", 1)

local PROTO = "isaacvision.observer/1"
local MOD_VERSION = "0.1.0"
local SCHEMA_TARGET = "0.9"

local SESSION_ID = 0
pcall(function() SESSION_ID = math.floor(Isaac.GetTime()) end)

local CONFIG = {
  -- Snapshot cadence in game frames.  The first in-game update and room/level
  -- transitions force an immediate snapshot.
  export_interval_frames = 30,
  -- Keep every DebugString line well below the engine's ~10 KB line limit.
  chunk_size = 1800,
  -- Walls are room structure, not obstacles; they are omitted from the grid
  -- entity list to keep snapshots compact.
  include_wall_grids = false,
}

local NULL = {}
local ARRAY_MT = { __json_array = true }

local function arr(t)
  return setmetatable(t or {}, ARRAY_MT)
end

local function is_array(t)
  return getmetatable(t) == ARRAY_MT
end

local function is_finite_number(x)
  return type(x) == "number" and x == x and x ~= math.huge and x ~= -math.huge
end

local function num(x)
  if is_finite_number(x) then return x end
  return NULL
end

local function bool_or_null(x)
  if type(x) == "boolean" then return x end
  return NULL
end

local function quote_string(s)
  s = tostring(s)
  s = s:gsub("\\", "\\\\")
  s = s:gsub('"', '\\"')
  s = s:gsub("\n", "\\n")
  s = s:gsub("\r", "\\r")
  s = s:gsub("\t", "\\t")
  s = s:gsub("[%z\1-\31\127-\255]", function(c)
    return string.format("\\u%04x", string.byte(c))
  end)
  return '"' .. s .. '"'
end

local function json_encode(v)
  local out = {}
  local enc
  enc = function(x)
    if x == nil or x == NULL then
      out[#out + 1] = "null"
    elseif type(x) == "boolean" then
      out[#out + 1] = x and "true" or "false"
    elseif type(x) == "number" then
      if not is_finite_number(x) then
        out[#out + 1] = "null"
      elseif x == math.floor(x) and math.abs(x) <= 9007199254740992 then
        local s = string.format("%.0f", x)
        if s == "-0" then s = "0" end
        out[#out + 1] = s
      else
        out[#out + 1] = string.format("%.15g", x)
      end
    elseif type(x) == "string" then
      out[#out + 1] = quote_string(x)
    elseif type(x) == "table" then
      if is_array(x) then
        out[#out + 1] = "["
        for i = 1, #x do
          if i > 1 then out[#out + 1] = "," end
          enc(x[i])
        end
        out[#out + 1] = "]"
      else
        local keys = {}
        for k in pairs(x) do keys[#keys + 1] = tostring(k) end
        table.sort(keys)
        out[#out + 1] = "{"
        local first = true
        for _, k in ipairs(keys) do
          local val = x[k]
          if val ~= nil then
            if not first then out[#out + 1] = "," end
            first = false
            out[#out + 1] = quote_string(k)
            out[#out + 1] = ":"
            enc(val)
          end
        end
        out[#out + 1] = "}"
      end
    else
      out[#out + 1] = "null"
    end
  end
  enc(v)
  return table.concat(out)
end

-- Safe read-only accessors ------------------------------------------------

local function prop(obj, name)
  if obj == nil then return NULL end
  local ok, v = pcall(function() return obj[name] end)
  if ok and v ~= nil then return v end
  return NULL
end

local function call0(obj, name)
  if obj == nil then return NULL end
  local ok, v = pcall(function() return obj[name](obj) end)
  if ok and v ~= nil then return v end
  return NULL
end

local function call1(obj, name, a)
  if obj == nil then return NULL end
  local ok, v = pcall(function() return obj[name](obj, a) end)
  if ok and v ~= nil then return v end
  return NULL
end

local function prop_num(obj, name)
  return num(prop(obj, name))
end

local function call0_num(obj, name)
  return num(call0(obj, name))
end

local function call1_num(obj, name, a)
  return num(call1(obj, name, a))
end

local function call0_bool(obj, name)
  return bool_or_null(call0(obj, name))
end

local function prop_bool(obj, name)
  return bool_or_null(prop(obj, name))
end

local function vec(v)
  if v == NULL or v == nil then return NULL end
  local okx, x = pcall(function() return v.X end)
  local oky, y = pcall(function() return v.Y end)
  if not okx or not oky then return NULL end
  return { x = num(x), y = num(y) }
end

local function kcolor(v)
  if v == NULL or v == nil then return NULL end
  local out = {}
  for _, key in ipairs({ "R", "G", "B", "A", "RO", "GO", "BO" }) do
    local ok, value = pcall(function() return v[key] end)
    if ok and value ~= nil then
      out[string.lower(key)] = num(value)
    end
  end
  if next(out) == nil then return NULL end
  return out
end

local SCREEN_W = 427
local SCREEN_H = 240
local POINT_SCALE = 1

local function refresh_screen_constants()
  local ok, w = pcall(function() return Isaac.GetScreenWidth() end)
  if ok and is_finite_number(w) and w > 0 then SCREEN_W = w end
  local ok2, h = pcall(function() return Isaac.GetScreenHeight() end)
  if ok2 and is_finite_number(h) and h > 0 then SCREEN_H = h end
  local ok3, s = pcall(function() return Isaac.GetScreenPointScale() end)
  if ok3 and is_finite_number(s) and s > 0 then POINT_SCALE = s end
end

local function project_xy(wx, wy)
  local out = {
    world_x = num(wx),
    world_y = num(wy),
    screen_x = NULL,
    screen_y = NULL,
    x = NULL,
    y = NULL,
    on_screen = NULL,
  }
  if not is_finite_number(wx) or not is_finite_number(wy) then
    return out
  end
  local ok, sp = pcall(function() return Isaac.WorldToScreen(Vector(wx, wy)) end)
  if ok and sp ~= nil then
    local okx, sx = pcall(function() return sp.X end)
    local oky, sy = pcall(function() return sp.Y end)
    if okx and oky and is_finite_number(sx) and is_finite_number(sy) then
      out.screen_x = sx
      out.screen_y = sy
      out.x = sx / SCREEN_W
      out.y = sy / SCREEN_H
      out.on_screen = (sx >= 0 and sx <= SCREEN_W and sy >= 0 and sy <= SCREEN_H)
    end
  end
  return out
end

local function project_vec(v)
  if v == NULL or v == nil then
    return project_xy(NULL, NULL)
  end
  local okx, x = pcall(function() return v.X end)
  local oky, y = pcall(function() return v.Y end)
  if not okx or not oky then
    return project_xy(NULL, NULL)
  end
  return project_xy(x, y)
end

local function ptr_hash_of(e)
  local ok, v = pcall(function() return GetPtrHash(e) end)
  if ok and is_finite_number(v) then return v end
  return NULL
end

-- Entity serialization ----------------------------------------------------

local function entity_kind(e, entity_type, is_enemy)
  if entity_type == 1 then return "player" end
  if entity_type == 2 then return "tear" end
  if entity_type == 3 then return "familiar" end
  if entity_type == 4 then return "bomb" end
  if entity_type == 5 then return "pickup" end
  if entity_type == 6 then return "interactable" end
  if entity_type == 7 then return "laser" end
  if entity_type == 8 then return "knife" end
  if entity_type == 9 then return "projectile" end
  if entity_type == 1000 then return "effect" end
  if is_enemy == true then return "enemy" end
  if is_finite_number(entity_type) and entity_type >= 10 and entity_type < 1000 then
    return "npc"
  end
  return "other"
end

local function build_entity(e)
  local etype = prop_num(e, "Type")
  local is_enemy = call0_bool(e, "IsEnemy")
  local out = {
    ptr_hash = ptr_hash_of(e),
    index = prop_num(e, "Index"),
    type = etype,
    variant = prop_num(e, "Variant"),
    subtype = prop_num(e, "SubType"),
    kind = entity_kind(e, etype, is_enemy),
    position = project_vec(prop(e, "Position")),
    velocity = vec(prop(e, "Velocity")),
    visible = prop_bool(e, "Visible"),
    is_visible = call0_bool(e, "IsVisible"),
    dead = call0_bool(e, "IsDead"),
    exists = call0_bool(e, "Exists"),
    is_enemy = is_enemy,
    is_active_enemy = bool_or_null(call1(e, "IsActiveEnemy", false)),
    -- EntityFlag.FLAG_CHARM = 1 << 8; EntityFlag.FLAG_FRIENDLY = 1 << 29.
    is_charmed = bool_or_null(call1(e, "HasEntityFlags", 256)),
    is_friendly = bool_or_null(call1(e, "HasEntityFlags", 536870912)),
    is_boss = call0_bool(e, "IsBoss"),
    is_invincible = call0_bool(e, "IsInvincible"),
    is_flying = call0_bool(e, "IsFlying"),
    has_full_health = call0_bool(e, "HasFullHealth"),
    hit_points = prop_num(e, "HitPoints"),
    max_hit_points = prop_num(e, "MaxHitPoints"),
    size = prop_num(e, "Size"),
    size_multi = vec(prop(e, "SizeMulti")),
    collision_damage = prop_num(e, "CollisionDamage"),
    entity_flags = num(call0(e, "GetEntityFlags")),
    grid_collision_class = prop_num(e, "GridCollisionClass"),
    entity_collision_class = prop_num(e, "EntityCollisionClass"),
    spawner_type = prop_num(e, "SpawnerType"),
    spawner_variant = prop_num(e, "SpawnerVariant"),
    spawn_grid_index = prop_num(e, "SpawnGridIndex"),
    position_offset = vec(prop(e, "PositionOffset")),
    render_z_offset = prop_num(e, "RenderZOffset"),
    depth_offset = prop_num(e, "DepthOffset"),
    flip_x = prop_bool(e, "FlipX"),
    sprite_offset = vec(prop(e, "SpriteOffset")),
    sprite_scale = vec(prop(e, "SpriteScale")),
    sprite_rotation = prop_num(e, "SpriteRotation"),
    frame_count = prop_num(e, "FrameCount"),
    mass = prop_num(e, "Mass"),
    friction = prop_num(e, "Friction"),
    init_seed = prop_num(e, "InitSeed"),
    drop_seed = prop_num(e, "DropSeed"),
    sorting_layer = prop_num(e, "SortingLayer"),
    splat_color = kcolor(prop(e, "SplatColor")),
    color = kcolor(call0(e, "GetColor")),
  }

  -- Pickup-specific raw fields (EntityPickup).
  if etype == 5 then
    out.pickup = {
      is_shop_item = call0_bool(e, "IsShopItem"),
      coin_value = call0_num(e, "GetCoinValue"),
      price = prop_num(e, "Price"),
      shop_item_id = prop_num(e, "ShopItemId"),
      theres_options_pickup = prop_bool(e, "TheresOptionsPickup"),
      charge = prop_num(e, "Charge"),
      timeout = prop_num(e, "Timeout"),
      touched = prop_bool(e, "Touched"),
      wait = prop_num(e, "Wait"),
      auto_update_price = prop_bool(e, "AutoUpdatePrice"),
      state = prop_num(e, "State"),
    }
  end

  -- NPC-specific raw fields (all EntityNPC subclasses).
  if is_enemy == true or (is_finite_number(etype) and etype >= 10 and etype < 1000) then
    out.npc = {
      boss_id = call0_num(e, "GetBossID"),
      champion_color_idx = call0_num(e, "GetChampionColorIdx"),
      boss_color_idx = call0_num(e, "GetBossColorIdx"),
      is_champion = call0_bool(e, "IsChampion"),
      scale = prop_num(e, "Scale"),
      state = prop_num(e, "State"),
      state_frame = prop_num(e, "StateFrame"),
      group_idx = prop_num(e, "GroupIdx"),
      projectile_cooldown = prop_num(e, "ProjectileCooldown"),
      projectile_delay = prop_num(e, "ProjectileDelay"),
      can_shut_doors = prop_bool(e, "CanShutDoors"),
      v1 = vec(prop(e, "V1")),
      v2 = vec(prop(e, "V2")),
      i1 = prop_num(e, "I1"),
      i2 = prop_num(e, "I2"),
    }
  end

  if etype == 2 then -- EntityTear
    out.tear = {
      tear_flags = prop_num(e, "TearFlags"),
      height = prop_num(e, "Height"),
      falling_speed = prop_num(e, "FallingSpeed"),
      falling_acceleration = prop_num(e, "FallingAcceleration"),
      scale = prop_num(e, "Scale"),
      rotation = prop_num(e, "Rotation"),
      homing_friction = prop_num(e, "HomingFriction"),
      base_scale = prop_num(e, "BaseScale"),
      wait_frames = prop_num(e, "WaitFrames"),
      base_damage = prop_num(e, "BaseDamage"),
      knocked_back = prop_num(e, "KnockbackMultiplier"),
      bounced = prop_bool(e, "Bounced"),
      stick_timer = prop_num(e, "StickTimer"),
      tear_index = prop_num(e, "TearIndex"),
      parent_offset = vec(prop(e, "ParentOffset")),
    }
  elseif etype == 9 then -- EntityProjectile
    out.projectile = {
      projectile_flags = prop_num(e, "ProjectileFlags"),
      change_flags = prop_num(e, "ChangeFlags"),
      damage = prop_num(e, "Damage"),
      scale = prop_num(e, "Scale"),
      height = prop_num(e, "Height"),
      falling_speed = prop_num(e, "FallingSpeed"),
      falling_acceleration = prop_num(e, "FallingAcceleration"),
      homing_strength = prop_num(e, "HomingStrength"),
      curving_strength = prop_num(e, "CurvingStrength"),
      acceleration = prop_num(e, "Acceleration"),
      change_velocity = prop_num(e, "ChangeVelocity"),
      change_timeout = prop_num(e, "ChangeTimeout"),
      wiggle_frame_offset = prop_num(e, "WiggleFrameOffset"),
    }
  elseif etype == 7 then -- EntityLaser
    out.laser = {
      tear_flags = prop_num(e, "TearFlags"),
      angle = prop_num(e, "Angle"),
      angle_degrees = prop_num(e, "AngleDegrees"),
      radius = prop_num(e, "Radius"),
      laser_length = prop_num(e, "LaserLength"),
      max_distance = prop_num(e, "MaxDistance"),
      timeout = prop_num(e, "Timeout"),
      first_update = prop_bool(e, "FirstUpdate"),
      sample_laser = prop_bool(e, "SampleLaser"),
      shrink = prop_bool(e, "Shrink"),
      one_hit = prop_bool(e, "OneHit"),
      grid_hit = prop_bool(e, "GridHit"),
      is_active_rotating = prop_bool(e, "IsActiveRotating"),
      start_angle_degrees = prop_num(e, "StartAngleDegrees"),
      last_angle_degrees = prop_num(e, "LastAngleDegrees"),
      curve_strength = prop_num(e, "CurveStrength"),
      rotation_delay = prop_num(e, "RotationDelay"),
      rotation_degrees = prop_num(e, "RotationDegrees"),
      rotation_spd = prop_num(e, "RotationSpd"),
      homing_type = prop_num(e, "HomingType"),
      parent_offset = vec(prop(e, "ParentOffset")),
      endpoint = project_vec(prop(e, "EndPoint")),
      is_circle_laser = call0_bool(e, "IsCircleLaser"),
      is_sample_laser_method = call0_bool(e, "IsSampleLaser"),
    }
  elseif etype == 8 then -- EntityKnife
    out.knife = {
      tear_flags = prop_num(e, "TearFlags"),
      rotation = prop_num(e, "Rotation"),
      rotation_offset = prop_num(e, "RotationOffset"),
      scale = prop_num(e, "Scale"),
      max_distance = prop_num(e, "MaxDistance"),
      charge = prop_num(e, "Charge"),
      is_flying = prop_bool(e, "IsFlying"),
      path_offset = prop_num(e, "PathOffset"),
      path_follow_speed = prop_num(e, "PathFollowSpeed"),
      knife_distance = call0_num(e, "GetKnifeDistance"),
      knife_velocity = call0_num(e, "GetKnifeVelocity"),
    }
  elseif etype == 1000 then -- EntityEffect
    local is_player_creep = NULL
    local ok, v = pcall(function() return EntityEffect.IsPlayerCreep(prop_num(e, "Variant")) end)
    if ok and type(v) == "boolean" then is_player_creep = v end
    out.effect = {
      state = prop_num(e, "State"),
      lifespan = prop_num(e, "LifeSpan"),
      timeout = prop_num(e, "Timeout"),
      min_radius = prop_num(e, "MinRadius"),
      max_radius = prop_num(e, "MaxRadius"),
      rotation = prop_num(e, "Rotation"),
      scale = prop_num(e, "Scale"),
      falling_speed = prop_num(e, "FallingSpeed"),
      falling_acceleration = prop_num(e, "FallingAcceleration"),
      damage_source = prop_num(e, "DamageSource"),
      is_following = prop_bool(e, "IsFollowing"),
      parent_offset = vec(prop(e, "ParentOffset")),
      is_player_creep = is_player_creep,
    }
  end

  return out
end

-- Player serialization ----------------------------------------------------

local ACTIVE_SLOT_NAMES = {
  [0] = "primary",
  [1] = "secondary",
  [2] = "pocket",
  [3] = "pocket_single_use",
}

local function build_active_items(p, item_config)
  local slots = arr()
  for slot = 0, 3 do
    local item_id = call1_num(p, "GetActiveItem", slot)
    local entry = {
      slot = slot,
      slot_name = ACTIVE_SLOT_NAMES[slot] or ("slot_" .. tostring(slot)),
      item_id = item_id,
      charge = call1_num(p, "GetActiveCharge", slot),
      sub_charge = call1_num(p, "GetActiveSubCharge", slot),
      battery_charge = call1_num(p, "GetBatteryCharge", slot),
      needs_charge = bool_or_null(call1(p, "NeedsCharge", slot)),
      config = NULL,
    }
    if is_finite_number(item_id) and item_id ~= 0 and item_config ~= nil then
      local ok, item = pcall(function() return item_config:GetCollectible(item_id) end)
      if ok and item ~= nil then
        entry.config = {
          max_charges = prop_num(item, "MaxCharges"),
          max_cooldown = prop_num(item, "MaxCooldown"),
          special = prop_bool(item, "Special"),
          charge_type = prop_num(item, "ChargeType"),
          achievement_id = prop_num(item, "AchievementID"),
          name = prop(item, "Name"),
        }
      end
    end
    slots[#slots + 1] = entry
  end
  return slots
end

local function build_player(p, player_index, item_config)
  local out = build_entity(p)
  local max_trinkets = call0_num(p, "GetMaxTrinkets")
  if not is_finite_number(max_trinkets) or max_trinkets < 0 then max_trinkets = 1 end
  local max_pocket = call0_num(p, "GetMaxPocketItems")
  if not is_finite_number(max_pocket) or max_pocket < 0 then max_pocket = 0 end

  local trinkets = arr()
  for i = 0, math.max(0, max_trinkets - 1) do
    trinkets[#trinkets + 1] = {
      slot = i,
      trinket_type = call1_num(p, "GetTrinket", i),
      multiplier = call1_num(p, "GetTrinketMultiplier", i),
    }
  end

  local pocket_slots = arr()
  for i = 0, math.max(0, max_pocket - 1) do
    local card_id = call1_num(p, "GetCard", i)
    local pill_color = call1_num(p, "GetPill", i)
    local pill_effect = NULL
    local pill_identified = NULL
    if is_finite_number(pill_color) and pill_color ~= 0 then
      local ok1, effect = pcall(function()
        return Game():GetItemPool():GetPillEffect(pill_color)
      end)
      if ok1 then pill_effect = num(effect) end
      local ok2, identified = pcall(function()
        return Game():GetItemPool():IsPillIdentified(pill_color)
      end)
      if ok2 and type(identified) == "boolean" then pill_identified = identified end
    end
    pocket_slots[#pocket_slots + 1] = {
      slot = i,
      card = card_id,
      pill_color = pill_color,
      pill_effect = pill_effect,
      pill_identified = pill_identified,
    }
  end

  out.player = {
    player_type = call0_num(p, "GetPlayerType"),
    is_sub_player = call0_bool(p, "IsSubPlayer"),
    name = call0(p, "GetName"),
    selected_active_slot = prop_num(p, "ActiveSlot"),
    has_duality = bool_or_null(call1(p, "HasCollectible", 498)),
    collectible_count = call0_num(p, "GetCollectibleCount"),
    item_state = call0_num(p, "GetItemState"),
    extra_lives = call0_num(p, "GetExtraLives"),
    max_trinkets = max_trinkets,
    max_pocket_items = max_pocket,
    health = {
      -- Engine heart counters are in half-hearts unless noted.
      hearts = call0_num(p, "GetHearts"),
      max_hearts = call0_num(p, "GetMaxHearts"),
      soul_hearts = call0_num(p, "GetSoulHearts"),
      black_hearts = call0_num(p, "GetBlackHearts"),
      eternal_hearts = call0_num(p, "GetEternalHearts"),
      golden_hearts = call0_num(p, "GetGoldenHearts"),
      bone_hearts = call0_num(p, "GetBoneHearts"),
      rotten_hearts = call0_num(p, "GetRottenHearts"),
      broken_hearts = call0_num(p, "GetBrokenHearts"),
      jar_hearts = call0_num(p, "GetJarHearts"),
      effective_max_hearts = call0_num(p, "GetEffectiveMaxHearts"),
      heart_limit = call0_num(p, "GetHeartLimit"),
      has_curse_mist_effect = call0_bool(p, "HasCurseMistEffect"),
    },
    resources = {
      coins = call0_num(p, "GetNumCoins"),
      bombs = call0_num(p, "GetNumBombs"),
      keys = call0_num(p, "GetNumKeys"),
      golden_key = call0_bool(p, "HasGoldenKey"),
      golden_bomb = call0_bool(p, "HasGoldenBomb"),
      giga_bombs = call0_num(p, "GetNumGigaBombs"),
      soul_charges = call0_num(p, "GetSoulCharge"),
      blood_charges = call0_num(p, "GetBloodCharge"),
      effective_soul_charges = call0_num(p, "GetEffectiveSoulCharge"),
      effective_blood_charges = call0_num(p, "GetEffectiveBloodCharge"),
      poop_mana = call0_num(p, "GetPoopMana"),
      max_poop_mana = call0_num(p, "GetMaxPoopMana"),
      poop_spell = call0_num(p, "GetPoopSpell"),
    },
    stats_raw = {
      -- Raw player attributes (before Found HUD display rounding/conversion).
      move_speed = prop_num(p, "MoveSpeed"),
      fire_delay = prop_num(p, "FireDelay"),
      max_fire_delay = prop_num(p, "MaxFireDelay"),
      damage = prop_num(p, "Damage"),
      tear_range = prop_num(p, "TearRange"),
      shot_speed = prop_num(p, "ShotSpeed"),
      luck = prop_num(p, "Luck"),
      tear_height = prop_num(p, "TearHeight"),
      tear_falling_speed = prop_num(p, "TearFallingSpeed"),
      tear_falling_acceleration = prop_num(p, "TearFallingAcceleration"),
      tear_flags = prop_num(p, "TearFlags"),
      tear_range_modifier = call0_num(p, "GetTearRangeModifier"),
      tear_poison_damage = call0_num(p, "GetTearPoisonDamage"),
      can_fly = prop_bool(p, "CanFly"),
      tear_color = kcolor(prop(p, "TearColor")),
      laser_color = kcolor(prop(p, "LaserColor")),
    },
    active_items = build_active_items(p, item_config),
    trinkets = trinkets,
    pocket_slots = pocket_slots,
  }
  return out
end

-- Room / door / grid serialization ---------------------------------------

local DOOR_SIDES = {
  [0] = "left",
  [1] = "up",
  [2] = "right",
  [3] = "down",
  [4] = "left",
  [5] = "up",
  [6] = "right",
  [7] = "down",
}

local DOOR_SLOT_NAMES = {
  [0] = "LEFT0",
  [1] = "UP0",
  [2] = "RIGHT0",
  [3] = "DOWN0",
  [4] = "LEFT1",
  [5] = "UP1",
  [6] = "RIGHT1",
  [7] = "DOWN1",
}

local function build_door(room, slot)
  local ok, door = pcall(function() return room:GetDoor(slot) end)
  if not ok or door == nil then return nil end
  local door_pos = prop(door, "Position")
  local out = {
    slot = slot,
    slot_name = DOOR_SLOT_NAMES[slot] or ("SLOT_" .. tostring(slot)),
    side = DOOR_SIDES[slot] or "unknown",
    position = project_vec(door_pos),
    grid_index = call0_num(door, "GetGridIndex"),
    variant = call0_num(door, "GetVariant"),
    previous_variant = prop_num(door, "PreviousVariant"),
    state = prop_num(door, "State"),
    previous_state = prop_num(door, "PreviousState"),
    save_state = NULL,
    target_room_index = prop_num(door, "TargetRoomIndex"),
    target_room_type = prop_num(door, "TargetRoomType"),
    current_room_type = prop_num(door, "CurrentRoomType"),
    direction = prop_num(door, "Direction"),
    locked = call0_bool(door, "IsLocked"),
    busted = call0_bool(door, "IsBusted"),
    is_open = call0_bool(door, "IsOpen"),
    extra_visible = prop_bool(door, "ExtraVisible"),
    open_animation = prop(door, "OpenAnimation"),
    close_animation = prop(door, "CloseAnimation"),
    locked_animation = prop(door, "LockedAnimation"),
    open_locked_animation = prop(door, "OpenLockedAnimation"),
  }
  local okd, desc = pcall(function() return door:GetSaveState() end)
  if okd and desc ~= nil then
    out.save_state = {
      type = prop_num(desc, "Type"),
      variant = prop_num(desc, "Variant"),
      state = prop_num(desc, "State"),
      spawn_count = prop_num(desc, "SpawnCount"),
      spawn_seed = prop_num(desc, "SpawnSeed"),
      var_data = prop_num(desc, "VarData"),
      initialized = prop_bool(desc, "Initialized"),
      variable_seed = prop_num(desc, "VariableSeed"),
    }
  end
  return out
end

local function build_grid_entity(room, idx, ge)
  local out = {
    grid_index = idx,
    type = call0_num(ge, "GetType"),
    variant = call0_num(ge, "GetVariant"),
    position = project_vec(prop(ge, "Position")),
    collision_class = prop_num(ge, "CollisionClass"),
    grid_collision = num(call1(room, "GetGridCollision", idx)),
    save_state = NULL,
    sprite_file = NULL,
  }
  local ok, desc = pcall(function() return ge:GetSaveState() end)
  if ok and desc ~= nil then
    out.save_state = {
      type = prop_num(desc, "Type"),
      variant = prop_num(desc, "Variant"),
      state = prop_num(desc, "State"),
      spawn_count = prop_num(desc, "SpawnCount"),
      spawn_seed = prop_num(desc, "SpawnSeed"),
      var_data = prop_num(desc, "VarData"),
      initialized = prop_bool(desc, "Initialized"),
      variable_seed = prop_num(desc, "VariableSeed"),
    }
  end
  -- Read-only animation path hint for entrance shape mapping (e.g. trapdoor variants).
  local oks, spr = pcall(function() return ge:GetSprite() end)
  if oks and spr ~= nil then
    local okf, fname = pcall(function() return spr:GetFilename() end)
    if okf and type(fname) == "string" then
      out.sprite_file = fname
    end
  end
  return out
end

local function build_room(room, level)
  local tl = project_vec(call0(room, "GetTopLeftPos"))
  local br = project_vec(call0(room, "GetBottomRightPos"))
  local center = project_vec(call0(room, "GetCenterPos"))
  local top_left = call0(room, "GetRenderSurfaceTopLeft")
  local scroll = call0(room, "GetRenderScrollOffset")

  local out = {
    shape = call0_num(room, "GetRoomShape"),
    type = call0_num(room, "GetType"),
    backdrop = call0_num(room, "GetBackdropType"),
    config_stage = call0_num(room, "GetRoomConfigStage"),
    grid_width = call0_num(room, "GetGridWidth"),
    grid_height = call0_num(room, "GetGridHeight"),
    grid_size = call0_num(room, "GetGridSize"),
    top_left = tl,
    bottom_right = br,
    center = center,
    is_initialized = call0_bool(room, "IsInitialized"),
    is_clear = call0_bool(room, "IsClear"),
    is_first_visit = call0_bool(room, "IsFirstVisit"),
    is_l_shaped = call0_bool(room, "IsLShapedRoom"),
    is_mirror_world = call0_bool(room, "IsMirrorWorld"),
    has_water = call0_bool(room, "HasWater"),
    has_water_pits = call0_bool(room, "HasWaterPits"),
    has_lava = call0_bool(room, "HasLava"),
    has_curse_mist = call0_bool(room, "HasCurseMist"),
    has_slowdown = call0_bool(room, "HasSlowDown"),
    has_trigger_pressure_plates = call0_bool(room, "HasTriggerPressurePlates"),
    is_ambush_active = call0_bool(room, "IsAmbushActive"),
    is_ambush_done = call0_bool(room, "IsAmbushDone"),
    is_sacrifice_done = call0_bool(room, "IsSacrificeDone"),
    is_current_room_last_boss = call0_bool(room, "IsCurrentRoomLastBoss"),
    alive_enemies = call0_num(room, "GetAliveEnemiesCount"),
    alive_bosses = call0_num(room, "GetAliveBossesCount"),
    boss_id = call0_num(room, "GetBossID"),
    second_boss_id = call0_num(room, "GetSecondBossID"),
    decoration_seed = call0_num(room, "GetDecorationSeed"),
    spawn_seed = call0_num(room, "GetSpawnSeed"),
    award_seed = call0_num(room, "GetAwardSeed"),
    frame_count = call0_num(room, "GetFrameCount"),
    devil_chance = call0_num(room, "GetDevilRoomChance"),
    angel_chance = num(call0(level, "GetAngelRoomChance")),
    planetarium_chance = call0_num(level, "GetPlanetariumChance"),
    red_heart_damage = call0_bool(room, "GetRedHeartDamage"),
    render_surface_top_left = vec(top_left),
    render_scroll_offset = vec(scroll),
    descriptor = NULL,
    doors = arr(),
    grid_entities = arr(),
  }

  local okd, desc = pcall(function() return level:GetCurrentRoomDesc() end)
  if okd and desc ~= nil then
    out.descriptor = {
      grid_index = prop_num(desc, "GridIndex"),
      safe_grid_index = prop_num(desc, "SafeGridIndex"),
      list_index = prop_num(desc, "ListIndex"),
      display_flags = prop_num(desc, "DisplayFlags"),
      visited_count = prop_num(desc, "VisitedCount"),
      clear = prop_bool(desc, "Clear"),
      clear_count = prop_num(desc, "ClearCount"),
      pressure_plates_triggered = prop_bool(desc, "PressurePlatesTriggered"),
      sacrifice_done = prop_bool(desc, "SacrificeDone"),
      challenge_done = prop_bool(desc, "ChallengeDone"),
      surprise_miniboss = prop_bool(desc, "SurpriseMiniboss"),
      has_water = prop_bool(desc, "HasWater"),
      no_reward = prop_bool(desc, "NoReward"),
      poop_count = prop_num(desc, "PoopCount"),
      pits_count = prop_num(desc, "PitsCount"),
      decoration_seed = prop_num(desc, "DecorationSeed"),
      spawn_seed = prop_num(desc, "SpawnSeed"),
      award_seed = prop_num(desc, "AwardSeed"),
      shop_item_idx = prop_num(desc, "ShopItemIdx"),
      shop_item_discount_idx = prop_num(desc, "ShopItemDiscountIdx"),
      delirium_distance = prop_num(desc, "DeliriumDistance"),
      config_type = NULL,
      config_variant = NULL,
      config_subtype = NULL,
      config_name = NULL,
    }
    local okdata, data = pcall(function() return desc.Data end)
    if okdata and data ~= nil then
      out.descriptor.config_type = prop_num(data, "Type")
      out.descriptor.config_variant = prop_num(data, "Variant")
      out.descriptor.config_subtype = prop_num(data, "Subtype")
      local okname, name = pcall(function() return data.Name end)
      if okname and type(name) == "string" then
        out.descriptor.config_name = name
      end
    end
  end

  for slot = 0, 7 do
    local door = build_door(room, slot)
    if door ~= nil then out.doors[#out.doors + 1] = door end
  end

  local grid_size = out.grid_size
  if is_finite_number(grid_size) and grid_size >= 0 then
    for idx = 0, grid_size - 1 do
      local ok, ge = pcall(function() return room:GetGridEntity(idx) end)
      if ok and ge ~= nil then
        local gtype = call0_num(ge, "GetType")
        local include = true
        if CONFIG.include_wall_grids == false and gtype == 15 then
          include = false
        end
        if include then
          local ok2, g = pcall(function() return build_grid_entity(room, idx, ge) end)
          if ok2 and g ~= nil then out.grid_entities[#out.grid_entities + 1] = g end
        end
      end
    end
  end

  return out
end

-- Snapshot assembly -------------------------------------------------------

local export_seq = 0
local pending_reason = "initial"

local function build_game_info(game, level)
  local out = {
    state_hint = "in_game",
    paused = call0_bool(game, "IsPaused"),
    stage = call0_num(level, "GetStage"),
    stage_type = call0_num(level, "GetStageType"),
    absolute_stage = call0_num(level, "GetAbsoluteStage"),
    room_index = call0_num(level, "GetCurrentRoomIndex"),
    previous_room_index = call0_num(level, "GetPreviousRoomIndex"),
    room_count = call0_num(level, "GetRoomCount"),
    curses = call0_num(level, "GetCurses"),
    is_alt_stage = call0_bool(level, "IsAltStage"),
    is_ascent = call0_bool(level, "IsAscent"),
    victory_lap = call0_num(game, "GetVictoryLap"),
    greed_mode = call0_bool(game, "IsGreedMode"),
    difficulty = num(prop(game, "Difficulty")),
    time_counter = prop_num(game, "TimeCounter"),
    devil_room_deals = call0_num(game, "GetDevilRoomDeals"),
    treasure_room_visits = call0_num(game, "GetTreasureRoomVisitCount"),
    screen_shake_countdown = call0_num(game, "GetScreenShakeCountdown"),
    darkness_modifier = call0_num(game, "GetDarknessModifier"),
    num_players = call0_num(game, "GetNumPlayers"),
  }
  return out
end

local function build_snapshot(seq, reason)
  local game = Game()
  local room = game:GetRoom()
  local level = game:GetLevel()
  local item_config = Isaac.GetItemConfig()
  refresh_screen_constants()

  local warnings = arr()
  local players = arr()
  local num_players = call0_num(game, "GetNumPlayers")
  if not is_finite_number(num_players) or num_players < 1 then num_players = 1 end
  for i = 0, num_players - 1 do
    local ok, p = pcall(function() return Isaac.GetPlayer(i) end)
    if ok and p ~= nil then
      local ok2, player = pcall(function() return build_player(p, i, item_config) end)
      if ok2 and player ~= nil then
        players[#players + 1] = player
      else
        warnings[#warnings + 1] = "player[" .. tostring(i) .. "]: " .. tostring(player)
      end
    else
      warnings[#warnings + 1] = "GetPlayer(" .. tostring(i) .. "): " .. tostring(p)
    end
  end

  local entities = arr()
  local ok, room_entities = pcall(function() return Isaac.GetRoomEntities() end)
  if ok and room_entities ~= nil then
    for i, e in ipairs(room_entities) do
      local etype = prop_num(e, "Type")
      if etype ~= 1 then -- players are exported in the dedicated array
        local ok2, item = pcall(function() return build_entity(e) end)
        if ok2 and item ~= nil then
          entities[#entities + 1] = item
        else
          warnings[#warnings + 1] = "entity[" .. tostring(i) .. "] type=" .. tostring(etype) .. ": " .. tostring(item)
        end
      end
    end
  else
    warnings[#warnings + 1] = "GetRoomEntities: " .. tostring(room_entities)
  end

  local top_left = call0(room, "GetRenderSurfaceTopLeft")
  local scroll = call0(room, "GetRenderScrollOffset")

  local screen = {
    logical_width = num(SCREEN_W),
    logical_height = num(SCREEN_H),
    point_scale = num(POINT_SCALE),
    pixel_width = num(SCREEN_W * POINT_SCALE),
    pixel_height = num(SCREEN_H * POINT_SCALE),
    hud_offset = num(prop(Options, "HUDOffset")),
    found_hud = bool_or_null(prop(Options, "FoundHUD")),
    render_surface_top_left = vec(top_left),
    render_scroll_offset = vec(scroll),
  }

  local game_info = build_game_info(game, level)
  local frame = call0_num(game, "GetFrameCount")
  local isaac_frame = num(Isaac.GetFrameCount())
  local room_frame = call0_num(room, "GetFrameCount")
  local time_ms = num(Isaac.GetTime())

  return {
    proto = PROTO,
    mod_version = MOD_VERSION,
    schema_target = SCHEMA_TARGET,
    session = num(SESSION_ID),
    export_seq = num(seq),
    export_reason = reason,
    frame = frame,
    isaac_frame = isaac_frame,
    room_frame = room_frame,
    time_ms = time_ms,
    config = {
      export_interval_frames = CONFIG.export_interval_frames,
      chunk_size = CONFIG.chunk_size,
      include_wall_grids = CONFIG.include_wall_grids,
    },
    game = game_info,
    screen = screen,
    room = build_room(room, level),
    players = players,
    entities = entities,
    warnings = warnings,
  }
end

-- Chunked log transport ---------------------------------------------------

local function checksum32(s)
  local c = 0
  for i = 1, #s do
    c = (c * 33 + string.byte(s, i)) % 4294967296
  end
  return c
end

local function emit_snapshot(reason)
  export_seq = export_seq + 1
  local ok, snapshot = pcall(function() return build_snapshot(export_seq, reason) end)
  if not ok then
    Isaac.DebugString("IVOBS_ERR|build|" .. tostring(snapshot))
    return
  end
  local ok_json, json = pcall(function() return json_encode(snapshot) end)
  if not ok_json then
    Isaac.DebugString("IVOBS_ERR|encode|" .. tostring(json))
    return
  end
  local sum = checksum32(json)
  local total = #json
  local n = math.max(1, math.ceil(total / CONFIG.chunk_size))
  local seq_num = export_seq
  local frame_num = snapshot.frame
  if not is_finite_number(frame_num) then frame_num = 0 end
  for i = 1, n do
    local start_pos = (i - 1) * CONFIG.chunk_size + 1
    local chunk = json:sub(start_pos, start_pos + CONFIG.chunk_size - 1)
    Isaac.DebugString(string.format(
      "IVOBS|1|%.0f|%.0f|%.0f|%.0f|%.0f|%.0f|%.0f|%s",
      SESSION_ID, seq_num, frame_num, i, n, total, sum, chunk
    ))
  end
end

-- Callbacks ---------------------------------------------------------------

local last_export_frame = nil

local function on_post_update()
  local ok, frame = pcall(function() return Game():GetFrameCount() end)
  if not ok or not is_finite_number(frame) then return end
  local due = pending_reason ~= nil or last_export_frame == nil
    or (frame - last_export_frame) >= CONFIG.export_interval_frames
  if due then
    local reason = pending_reason or "periodic"
    pending_reason = nil
    last_export_frame = frame
    local ok2, err = pcall(function() emit_snapshot(reason) end)
    if not ok2 then Isaac.DebugString("IVOBS_ERR|update|" .. tostring(err)) end
  end
end

local function mark_pending(reason)
  return function()
    pending_reason = reason
  end
end

mod:AddCallback(ModCallbacks.MC_POST_UPDATE, on_post_update)
mod:AddCallback(ModCallbacks.MC_POST_NEW_ROOM, mark_pending("new_room"))
mod:AddCallback(ModCallbacks.MC_POST_NEW_LEVEL, mark_pending("new_level"))
mod:AddCallback(ModCallbacks.MC_POST_GAME_STARTED, mark_pending("game_started"))
