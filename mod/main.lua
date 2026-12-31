-- Adapted from Scalcaneo/isaac-rl f49c9ada (MIT; see THIRD_PARTY.md).
-- J835, local single-player only. No arbitrary commands, file or network targets.
local socket = require("socket.core")
local port = assert(tonumber(os.getenv("ISAAC_RL_PORT")))
local instance = assert(os.getenv("IV_INSTANCE"))
local mode = os.getenv("IV_CONTROL")
local connect_timeout = assert(tonumber(os.getenv("IV_CONNECT_TIMEOUT")))
local idle_timeout = assert(tonumber(os.getenv("IV_IDLE_TIMEOUT")))
assert(connect_timeout > 0 and idle_timeout > 0)
assert(port >= 1 and port <= 65535 and instance:match("^%x+$") and #instance == 32)
assert(mode == "mod" or mode == "keyboard")
local prefix = "IV1|" .. instance .. "|"
-- J835 exports the native singleton accessor as Game_0 before the stock
-- dispatcher installs the Game() wrapper (FUN_008033f0).
local game
local tcp, pending, reset_command
local started, resetting, stopped = false, false, false
local run, present, step = 0, 0, 0
local mask, previous, seen, received = 0, 0, 0, 0
local source_tick, interim_seen, interim_received = 0, 0, 0
local input_tick, pressed_seen, pressed_received = 0, 0, 0
-- J835 FUN_00741880, FUN_00741b00: L,R,U,D and shooting L,R,U,D.
local bits = {[0]=2, 8, 1, 4, 32, 128, 16, 64}

local function clear()
    mask, previous, seen, received, pending = 0, 0, 0, 0, nil
    source_tick, interim_seen, interim_received = 0, 0, 0
    input_tick, pressed_seen, pressed_received = 0, 0, 0
end

local function stop(reason)
    clear()
    stopped = true
    if tcp then
        if reason then tcp:send(prefix .. "STOP|" .. reason .. "\n") end
        tcp:close()
        tcp = nil
    end
end

local function send(text)
    if not tcp:send(prefix .. text .. "\n") then stop(); return false end
    return true
end

local function command(only_reset)
    -- Fixed length cap even on a local transport.
    local bytes = {}
    for i = 1, 64 do
        local c = tcp:receive(1)
        if not c then stop(); return end
        if c == "\n" then break end
        if i == 64 then stop("command"); return end
        bytes[i] = c
    end
    local line = table.concat(bytes)
    local seed = line:match("^RESET (%w%w%w%w %w%w%w%w)$")
    if line == "RESET" or seed then
        clear()
        resetting = true
        reset_command = seed and ("seed " .. seed) or "restart"
        return
    end
    if line == "CLOSE" then stop(); return end
    local n, code = line:match("^STEP (%d+) (%d+)$")
    code = tonumber(code)
    if only_reset or tonumber(n) ~= step + 1 or not code or code > 255
        or (code & 5) == 5 or (code & 10) == 10
        or ((code >> 4) & ((code >> 4) - 1)) ~= 0 then
        stop("command"); return
    end
    previous, mask, seen, received, step = mask, code, 0, 0, step + 1
    interim_seen, interim_received = 0, 0
    input_tick, pressed_seen, pressed_received = 0, 0, 0
end

local function on_start(continued)
    if stopped then return end
    if continued or (tcp and not resetting) then stop("unexpected_run"); return end
    game = (Game_0 or Game)()
    run, started, resetting, step = run + 1, true, false, 0
    clear()
end

local function on_render()
    if stopped then return end
    present = present + 1
    if reset_command then
        local cmd = reset_command
        reset_command = nil
        Isaac.ExecuteCommand(cmd)
    elseif pending then
        pending.present = present
    end
end

local function on_update()
    if stopped or resetting or not started then return end
    if game:GetNumPlayers() ~= 1 then stop("players"); return end
    if game:IsPaused() then stop("paused"); return end
    local player = Isaac.GetPlayer(0)
    if not tcp then
        tcp = assert(socket.tcp())
        tcp:settimeout(connect_timeout)
        if not tcp:connect("127.0.0.1", port) then stop(); return end
        tcp:settimeout(idle_timeout, "t")
        tcp:settimeout(idle_timeout, "b")
        tcp:setoption("tcp-nodelay", true)
        if send("READY|" .. run .. "|" .. mode) then command(true) end
        return
    end
    if step == 0 and (game:GetFrameCount() < 10 or not player:AreControlsEnabled()) then return end
    if pending then stop("missed_update"); return end
    local p, v, level = player.Position, player.Velocity, game:GetLevel()
    pending = {tick = game:GetFrameCount(), body = table.concat({
        "FRAME", run, step, game:GetFrameCount(), game:GetSeeds():GetStartSeedString(),
        player:GetPlayerType(), level:GetStage(), level:GetCurrentRoomIndex(),
        p.X, p.Y, v.X, v.Y, player:GetHearts(), player:GetSoulHearts(),
        player:GetFireDirection(), game:GetRoom():IsClear() and 1 or 0,
        player:AreControlsEnabled() and 1 or 0, seen, received, interim_seen, interim_received,
        input_tick, pressed_seen, pressed_received
    }, "|")}
end

local function on_input(entity, hook, button)
    local bit = bits[button]
    if not tcp or resetting or not started or not bit or not entity then return end
    local player = Isaac.GetPlayer(0)
    if GetPtrHash(entity) ~= GetPtrHash(player) then return end
    -- POST_RENDER itself precedes swap. Wait for the *next* player input
    -- query, before answering it, so the X11 client can read the previous draw.
    if pending and pending.present then
        if game:GetNumPlayers() ~= 1 or game:IsPaused() then stop("inactive"); return end
        local packet = pending.body .. "|" .. pending.present
        source_tick = pending.tick
        pending = nil
        if not send(packet) then return end
        command(false)
        if not tcp or resetting then return end
    end
    if step == 0 then return end
    -- The interpolated pass (FUN_006d0400) queries the same buttons before
    -- advancing the tick. Wine has already polled input for that pass. Keep
    -- its old value and verify it separately from the new logical update.
    local tick = game:GetFrameCount()
    local interim = tick == source_tick
    if not interim and (hook == 2 or hook == 0) then
        if input_tick ~= 0 and input_tick ~= tick then stop("mixed_tick"); return end
        input_tick = tick
    end
    local down = ((interim and previous or mask) & bit) ~= 0
    if hook == 2 then
        -- Count only value queries made by the engine, never issue an input
        -- query to manufacture a receipt. Physical mode samples the underlying
        -- controller value at the game's own query (FUN_0080c4e0).
        if mode == "keyboard" then down = Input.GetActionValue(button, player.ControllerIndex) > 0.5 end
        local q, r = interim and interim_seen or seen, interim and interim_received or received
        if (q & bit) ~= 0 and ((r & bit) ~= 0) ~= down then stop("mixed_input"); return end
        q = q | bit
        if down then r = r | bit end
        if interim then interim_seen, interim_received = q, r else seen, received = q, r end
        if mode == "mod" then return down and 1 or 0 end
    elseif hook == 0 then
        -- Record pressed queries only when issued by the engine; J835
        -- FUN_008b10b0 and Input.IsActionPressed share FUN_0096a520.
        if not interim then
            if mode == "keyboard" then down = Input.IsActionPressed(button, player.ControllerIndex) end
            if (pressed_seen & bit) ~= 0 and ((pressed_received & bit) ~= 0) ~= down then
                stop("mixed_pressed"); return
            end
            pressed_seen = pressed_seen | bit
            if down then pressed_received = pressed_received | bit end
        end
        if mode == "mod" then return down end
    elseif mode == "mod" and hook == 1 then
        return not interim and down and (previous & bit) == 0
    end
end

local function on_end(lost)
    if not tcp or resetting then return end
    clear()
    started = false
    if send("END|" .. run .. "|" .. step .. "|" .. (lost and "death" or "ending")) then
        command(true)
    end
end

local callbacks = {
    [1]=on_update, [2]=on_render, [13]=on_input, [15]=on_start, [16]=on_end,
    [17]=function() if not resetting then stop("exit") end end
}

local function invoke(id, ...)
    if stopped or not callbacks[id] then return end
    local ok, result = pcall(callbacks[id], ...)
    if ok then return result end
    Isaac.DebugString("[IV1] callback " .. id .. ": " .. tostring(result))
    stop("lua_error")
end

if RegisterMod then
    local bridge = RegisterMod("isaac_rl_bridge", 1)
    for id in pairs(callbacks) do
        bridge:AddCallback(id, function(_, ...) return invoke(id, ...) end)
    end
elseif os.getenv("IV_ISOLATED_BOOTSTRAP") == "1" then
    -- The supplied test image lacks the standard Lua dispatcher. J835 calls
    -- _RunCallback(id, filter, ...) from native code (FUN_00810a80 etc.).
    for id in pairs(callbacks) do Isaac.SetBuiltInCallbackState(id, true) end
    function _RunCallback(id, _, ...) return invoke(id, ...) end
    function _UnloadMod() stop("exit") end
else
    error("Isaac Mod API unavailable")
end
Isaac.DebugString("[IV1] LuaSocket ready")
