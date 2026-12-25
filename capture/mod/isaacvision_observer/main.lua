local mod = RegisterMod("IsaacVision Observer", 1)
local game = Game()
local seq = 0
local active = false
local finished = false

local function safe(fn)
    local ok, value = pcall(fn)
    if ok then
        return value
    end
    return nil
end

local function scalar(value)
    if value == nil then
        return "-"
    end
    if type(value) == "boolean" then
        return value and "1" or "0"
    end
    if type(value) ~= "number" or value ~= value or value == math.huge or value == -math.huge then
        return "-"
    end
    return string.format("%.0f", value)
end

local function emit(kind, fields)
    local line = "IVOBS1|" .. kind .. "|" .. tostring(seq) .. fields
    if #line <= 480 then
        safe(function() Isaac.DebugString(line) end)
    end
end

local function onStart(_, continued)
    seq = seq + 1
    active = safe(function() return game:GetNumPlayers() == 1 end) == true
    finished = false
    if active then
        emit("start", "|continued=" .. scalar(continued == true))
    end
end

local function onRender()
    if not active or finished then
        return
    end
    seq = seq + 1
    local ok = pcall(function()
        local count = game:GetNumPlayers()
        if count ~= 1 then
            return
        end
        local player = game:GetPlayer(0)
        if player == nil then
            return
        end
        local frame = safe(function() return game:GetFrameCount() end)
        local character = safe(function() return player:GetPlayerType() end)
        local coins = safe(function() return player:GetNumCoins() end)
        local bombs = safe(function() return player:GetNumBombs() end)
        local keys = safe(function() return player:GetNumKeys() end)
        local paused = safe(function() return game:IsPaused() end)
        local controls = safe(function() return player:AreControlsEnabled() end)
        local fields = "|single_player=1|game_frame=" .. scalar(frame)
            .. "|player_character_id=" .. scalar(character)
            .. "|boss_hp_on_bottom=-|coins=" .. scalar(coins)
            .. "|bombs=" .. scalar(bombs) .. "|keys=" .. scalar(keys)
            .. "|paused=" .. scalar(paused) .. "|controls_enabled=" .. scalar(controls)
        emit("frame", fields)
    end)
    if not ok then
        -- A failed observation is deliberately omitted; never let it escape the callback.
    end
end

local function onEnd()
    if active and not finished then
        seq = seq + 1
        emit("end", "")
        finished = true
        active = false
    end
end

mod:AddCallback(ModCallbacks.MC_POST_GAME_STARTED, onStart)
mod:AddCallback(ModCallbacks.MC_POST_RENDER, onRender)
mod:AddCallback(ModCallbacks.MC_POST_GAME_END, onEnd)
mod:AddCallback(ModCallbacks.MC_PRE_GAME_EXIT, onEnd)
