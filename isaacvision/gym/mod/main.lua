-- Adapted from Scalcaneo/isaac-rl f49c9ada (MIT; see THIRD_PARTY.md).
-- J835, local single-player only. No arbitrary commands, file or network targets.
local socket = require("socket.core")
local port = assert(tonumber(os.getenv("ISAAC_RL_PORT")))
local instance = assert(os.getenv("IV_INSTANCE"))
local mode = os.getenv("IV_CONTROL")
local comparison = os.getenv("IV_COMPARISON") == "1"
local admission = os.getenv("IV_ADMISSION") == "1"
local view = os.getenv("IV_PUBLIC_HUD") == "1"
local scene, preparation
if os.getenv("IV_SCENARIO") == "1" then
    assert(admission and view and not comparison and mode == "mod")
    scene = require("iv_scene")
end
assert(not view or (admission and not comparison))
local save_id = os.getenv("IV_SAVE_ID")
if admission then
    assert(save_id and #save_id == 64 and save_id:match("^[0-9a-f]+$"))
end
local isolated_bootstrap = os.getenv("IV_ISOLATED_BOOTSTRAP") == "1"
local connect_timeout = assert(tonumber(os.getenv("IV_CONNECT_TIMEOUT")))
local idle_timeout = assert(tonumber(os.getenv("IV_IDLE_TIMEOUT")))
local pause_renders = assert(math.tointeger(os.getenv("IV_PAUSE_RENDERS")))
assert(pause_renders >= 2 and pause_renders <= 120)
assert(connect_timeout > 0 and idle_timeout > 0)
assert(port >= 1 and port <= 65535 and instance:match("^%x+$") and #instance == 32)
assert(mode == "mod" or mode == "keyboard")
local prefix = "IV2|" .. instance .. "|"
local game
local tcp, pending, reset_command
local started, resetting, stopped = false, false, false
local run, present, step = 0, 0, 0
local mask, previous, seen, received = 0, 0, 0, 0
local source_tick, interim_seen, interim_received = 0, 0, 0
local input_tick, pressed_seen, pressed_received = 0, 0, 0
local triggered_seen, triggered_received = 0, 0
local transition, escape_present, crossing, dying
local pause_query, menu_query
local frozen_renders, comparison_items = 0, false
-- J835 FUN_00741880, FUN_00741b00: L,R,U,D and shooting L,R,U,D.
-- 8..11: bomb, active, pocket, drop. Esc is device action 15.
local bits = {[0]=2, 8, 1, 4, 32, 128, 16, 64, 2048, 512, 1024, 256}
local ESC, FUNCTIONS = 4096, 0xf00

local function clear_queries()
    seen, received, interim_seen, interim_received = 0, 0, 0, 0
    input_tick, pressed_seen, pressed_received = 0, 0, 0
    triggered_seen, triggered_received = 0, 0
    frozen_renders, pause_query, menu_query = 0, nil, nil
end

local function clear()
    mask, previous, source_tick = 0, 0, 0
    pending, transition, escape_present, crossing, dying = nil, nil, nil, nil, nil
    clear_queries()
end

local function stop(reason)
    clear()
    preparation = nil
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

local function read_line()
    -- Fixed length cap even on a local transport.
    local bytes = {}
    for i = 1, 64 do
        local c = tcp:receive(1)
        if not c then stop(); return end
        if c == "\n" then break end
        if i == 64 then stop("command"); return end
        bytes[i] = c
    end
    return table.concat(bytes)
end

local function command(only_reset, paused)
    local line = read_line()
    if not line then return end
    local seed = not scene and line:match("^RESET (%w%w%w%w %w%w%w%w)$")
    local items = comparison and line:match("^RESET_ITEMS (%w%w%w%w %w%w%w%w)$")
    seed = seed or items
    if scene and line:sub(1, 5) == "PREP " then
        local ok, value = pcall(scene.parse, line)
        if not ok then stop("command"); return end
        preparation, seed = value, value.seed
    end
    if (not scene and line == "RESET") or seed then
        clear()
        comparison_items = not not items
        resetting = true
        reset_command = seed and ("seed " .. seed) or "restart"
        return
    end
    if line == "CLOSE" then stop(); return end
    local n, code = line:match("^STEP (%d+) (%d+)$")
    code = code and math.tointeger(code)
    if only_reset or tonumber(n) ~= step + 1 or not code or code > ESC or (scene and code == ESC)
        or (paused and code ~= ESC) or (code & 5) == 5 or (code & 10) == 10 then
        stop("command"); return
    end
    local shot = code & 0xf0
    if (shot & (shot - 1)) ~= 0 then stop("command"); return end
    previous, mask, step = mask, code == ESC and 0 or code, step + 1
    transition, escape_present = nil, nil
    if code == ESC then transition = paused and "resume" or "pause" end
    clear_queries()
end

local function on_start(continued)
    if stopped then return end
    if continued or (tcp and not resetting) then stop("unexpected_run"); return end
    if isolated_bootstrap and not RegisterMod then
        game = Game_0()
    else
        game = Game()
    end
    run, started, resetting, step = run + 1, true, false, 0
    clear()
end

-- These checks travel in the same packet as the corresponding READY or FRAME.
-- J835 registers Difficulty and Challenge as Game properties (FUN_008033f0).
local function scope(player)
    if not admission then return "" end
    return table.concat({
        "SCOPE", game:GetNumPlayers(), player:GetPlayerType(), game.Difficulty,
        game.Challenge, game:IsGreedMode() and 1 or 0, player.ControllerIndex,
        player:AreControlsEnabled() and 1 or 0, game:IsPaused() and 1 or 0,
        game:GetFrameCount(), game:GetSeeds():GetStartSeedString()
    }, "|") .. "|"
end

local function frame(player, paused)
    -- Held state is separate from the subset of buttons the game queried.
    -- In particular, the bomb cooldown suppresses action 8 entirely.
    local buttons, held_shoot = mask & FUNCTIONS, mask & 0xf0
    if mode == "keyboard" then
        buttons, held_shoot = 0, 0
        for id = 8, 11 do
            if Input.IsActionPressed(id, player.ControllerIndex) then
                buttons = buttons | bits[id]
            end
        end
        -- During item use J835 skips its shooting queries (FUN_007435f0).
        -- Sample the device separately; never add these to the query receipts.
        for id = 4, 7 do
            if Input.GetActionValue(id, player.ControllerIndex) > 0.5 then
                held_shoot = held_shoot | bits[id]
            end
        end
    end
    local p, v, level = player.Position, player.Velocity, game:GetLevel()
    return scope(player) .. table.concat({
        "FRAME", run, step, game:GetFrameCount(), game:GetSeeds():GetStartSeedString(),
        player:GetPlayerType(), level:GetStage(), level:GetCurrentRoomIndex(),
        p.X, p.Y, v.X, v.Y, player:GetHearts(), player:GetSoulHearts(),
        player:GetFireDirection(), game:GetRoom():IsClear() and 1 or 0,
        player:AreControlsEnabled() and 1 or 0, seen, received, interim_seen, interim_received,
        input_tick, pressed_seen, pressed_received, triggered_seen, triggered_received,
        buttons, player:GetNumBombs(), player:GetActiveItem(0), player:GetActiveCharge(0),
        player:GetCard(0), player:GetPill(0), paused and 1 or 0,
        held_shoot, player:IsExtraAnimationFinished() and 0 or 1, frozen_renders
    }, "|")
end

-- Suspend the source-room action and let the host release its physical keys.
-- The transition and first neutral arrival are never labelled training steps.
local function neutralize()
    local line = read_line()
    if not line then return false end
    if line ~= "NEUTRAL " .. run .. " " .. step then stop("neutral_ack"); return false end
    mask, previous, source_tick = 0, 0, game:GetFrameCount()
    clear_queries()
    return true
end

local function begin_crossing(player)
    if not tcp or step == 0 or pending or transition or player:AreControlsEnabled() then
        stop("unexpected_pause"); return
    end
    local leave = game:GetLevel().LeaveDoor
    if not send(table.concat({"CROSS", leave, frame(player, true), present}, "|")) then return end
    if neutralize() then crossing = {} end
end

-- J835 stops polling the player during the death animation (FUN_0074b8d0).
-- IsDead starts a neutral wait; only POST_GAME_END can confirm a terminal step.
local function begin_death()
    if not tcp or step == 0 or crossing or transition or (pending and pending.arrival)
        or game:GetFrameCount() ~= source_tick + 1 then
        stop("unexpected_death"); return
    end
    pending = nil
    if not send(table.concat({"DYING", run, step, game:GetFrameCount()}, "|")) then return end
    if neutralize() then dying = true end
end

local function room_event(level)
    -- J835 also calls these before POST_GAME_STARTED during a reset.
    if resetting or not started or not tcp then return end
    if not crossing or game:GetFrameCount() ~= source_tick
        or game:GetRoom():GetFrameCount() ~= 0 or not game:IsPaused() then
        stop("unexpected_room_event"); return
    end
    if level then
        if not crossing.room or crossing.level then stop("level_order"); return end
        crossing.level = present
    else
        if crossing.room then stop("duplicate_room"); return end
        crossing.room = present
    end
end

-- The open menu reads the device directly (FUN_00915ba0). No POST_UPDATE
-- occurs there. Acknowledge the physical edge before the host releases Esc.
local function menu_render()
    local player = Isaac.GetPlayer(0)
    local index = player.ControllerIndex
    if not escape_present then
        if not Input.IsActionTriggered(15, index) then return end
        if not game:IsPaused() or game:GetFrameCount() ~= source_tick
            or (transition == "pause" and menu_query ~= present - 1) then
            stop("unexpected_escape"); return
        end
        escape_present = present
        if not send(table.concat({"ESC", run, step, source_tick, present}, "|")) then return end
        local line = read_line()
        if line and line ~= "RELEASE " .. step then stop("release") end
        return
    end
    if transition == "pause" then
        if not game:IsPaused() or game:GetFrameCount() ~= source_tick then
            stop("unexpected_resume"); return
        end
        -- The preceding draw has swapped by now. Discard pre-menu interpolation.
        if present > escape_present + pause_renders and not Input.IsActionPressed(15, index) then
            clear_queries()
            if send(frame(player, true) .. "|" .. (present - 1)) then command(false, true) end
        end
    end
end

-- Bind HUD text and private evidence to the exact draw. Nothing carries over
-- to the next packet. Icons, entity IDs and scene records are not HUD text.
local function view_packet(draw)
    local player = Isaac.GetPlayer(0)
    local counts = "?"
    if game:GetHUD():IsVisible() and not game:GetSeeds():HasSeedEffect(10)
        and player:GetNumGigaBombs() == 0 then
        counts = table.concat({player:GetNumCoins(), player:GetNumBombs(), player:GetNumKeys()}, ",")
    end
    local audit = "-"
    if scene then
        audit = scene.snapshot(preparation, game, run, step, draw.tick, draw.present)
    end
    return table.concat({"VIEW1", run, step, draw.tick, draw.present, counts, audit, ""}, "|")
end

local function on_render()
    if stopped then return end
    present = present + 1
    if reset_command then
        local cmd = reset_command
        reset_command = nil
        -- J835's command parser can reject a seed without starting a new run.
        -- Only POST_GAME_STARTED and a verified DRAW can complete a reset.
        local text = Isaac.ExecuteCommand(cmd)
        if type(text) == "string" and text:match("^Invalid seed%.%s*$") then
            stop("invalid_seed")
        end
    elseif dying then
        return
    elseif pending then
        if step > 0 and Isaac.GetPlayer(0):IsDead() then begin_death(); return end
        if pending.present then stop("duplicate_draw"); return end
        if game:IsPaused() or game:GetFrameCount() ~= pending.tick then
            stop("stale_draw"); return
        end
        pending.present = present
        if view then pending.view = view_packet(pending) end
        if step == 0 or pending.arrival then
            -- Loading screens can draw without a POST_RENDER callback. Arm
            -- XDamage after those screens and before the first controlled swap.
            local stamp = {run, step, pending.tick, present}
            if not send("DRAW|" .. table.concat(stamp, "|")) then return end
            local line = read_line()
            if not line then return end
            if line ~= "ARMED " .. table.concat(stamp, " ") then stop("draw_ack"); return end
        end
    elseif crossing then
        if game:GetFrameCount() ~= source_tick then stop("missed_arrival") end
    elseif transition and not resetting then
        menu_render()
    elseif tcp and not resetting and step > 0 and game:IsPaused() then
        -- An item cut-in (FUN_006cdcf0 / FUN_0090d5b0) can poll the device
        -- repeatedly at the source tick without running the player update.
        if game:GetFrameCount() ~= source_tick or Isaac.GetPlayer(0):IsExtraAnimationFinished() then
            stop("unexpected_freeze"); return
        end
        frozen_renders = frozen_renders + 1
    end
end

local function on_update()
    if stopped or resetting or not started then return end
    if game:GetNumPlayers() ~= 1 then stop("players"); return end
    local player = Isaac.GetPlayer(0)
    if dying then
        if not player:IsDead() then stop("unconfirmed_revival") end
        return
    end
    if step > 0 and player:IsDead() then begin_death(); return end
    if crossing then
        if not crossing.room or game:IsPaused() or not player:AreControlsEnabled()
            or game:GetRoom():GetFrameCount() ~= 1 or game:GetFrameCount() ~= source_tick + 1 then
            stop("unconfirmed_arrival"); return
        end
        local body = table.concat({
            "ARRIVE", crossing.room, crossing.level or 0, game:GetLevel().EnterDoor,
            frame(player, false)
        }, "|")
        crossing = nil
        pending = {tick = game:GetFrameCount(), body = body, arrival = true}
        return
    end
    if game:IsPaused() then begin_crossing(player); return end
    if step == 0 and (game:GetFrameCount() < 10 or not player:AreControlsEnabled()) then return end
    if pending then stop("missed_update"); return end
    if scene and step == 0 and tcp then
        if not scene.prepare(preparation, game, player, run) then return end
    end
    if admission and step == 0 then
        Isaac.DebugString(table.concat({"[IV2] run", run, instance, save_id}, " "))
    end
    if not tcp then
        tcp = assert(socket.tcp())
        tcp:settimeout(connect_timeout)
        if not tcp:connect("127.0.0.1", port) then stop(); return end
        tcp:settimeout(idle_timeout, "t")
        tcp:settimeout(idle_timeout, "b")
        tcp:setoption("tcp-nodelay", true)
        if send(scope(player) .. "READY|" .. run .. "|" .. mode) then command(true) end
        return
    end
    if step == 0 and comparison_items then
        -- Fixed J835 test inventory, only in the action comparison.
        -- No item IDs, counts or console text are accepted from the host.
        player:AddCollectible(251, 0, true, 0, 0)
        player:AddCollectible(34, 3, true, 0, 0)
        player:SetCard(0, 2)
        player:SetCard(1, 8)
        comparison_items = false
    end
    if transition then
        if transition ~= "resume" or not escape_present
            or Input.IsActionPressed(15, player.ControllerIndex) then
            stop("escape_not_confirmed"); return
        end
        transition = nil
    end
    pending = {tick = game:GetFrameCount(), body = frame(player, false)}
end

local function on_input(entity, hook, button)
    if not tcp or resetting or not started or dying then return end
    -- Opening the menu checks pause then menu-back in the same poll.
    -- IsPaused() alone also includes non-menu effects and is insufficient.
    if not entity and transition == "pause" and hook == 1 then
        if button == 12 then pause_query = present end
        if button == 15 and pause_query == present then menu_query = present end
    end
    local bit = bits[button]
    if not bit or not entity then return end
    local player = Isaac.GetPlayer(0)
    if GetPtrHash(entity) ~= GetPtrHash(player) then return end
    if crossing and (game:IsPaused() or not player:AreControlsEnabled()) then
        -- Suppress input during the animation; the neutral interpolation and
        -- update after it must both be observed at their native ticks.
        if mode == "mod" then
            if hook == 2 then return 0 end
            return false
        end
        return
    end
    -- A transient edge on the first interpolation pass can expire before
    -- POST_UPDATE. Reject it at the actual query, even if the next poll is idle.
    if crossing and mode == "keyboard" and button >= 8 then
        local index = player.ControllerIndex
        if (hook == 0 and Input.IsActionPressed(button, index))
            or (hook == 1 and Input.IsActionTriggered(button, index))
            or (hook == 2 and Input.GetActionValue(button, index) > 0.5) then
            stop("non_neutral_input"); return
        end
    end
    -- POST_RENDER itself precedes swap. Wait for the *next* player input
    -- query, before answering it, so the X11 client can read the previous draw.
    if pending and pending.present then
        if game:GetNumPlayers() ~= 1 or game:IsPaused() then stop("inactive"); return end
        local packet = (pending.view or "") .. pending.body .. "|" .. pending.present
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
    if not interim then
        if input_tick ~= 0 and input_tick ~= tick then stop("mixed_tick"); return end
        input_tick = tick
    end
    local down = ((interim and previous or mask) & bit) ~= 0
    if hook == 2 then
        if button >= 8 then
            if mode == "mod" then return down and 1 or 0 end
            return
        end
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
    elseif hook == 1 then
        -- As on a physical controller, an edge sampled during a cut-in has
        -- expired by the time the player is updated again.
        local edge = not interim and frozen_renders == 0 and down and (previous & bit) == 0
        if not interim and button >= 8 then
            if mode == "keyboard" then edge = Input.IsActionTriggered(button, player.ControllerIndex) end
            if (triggered_seen & bit) ~= 0 and ((triggered_received & bit) ~= 0) ~= edge then
                stop("mixed_trigger"); return
            end
            triggered_seen = triggered_seen | bit
            if edge then triggered_received = triggered_received | bit end
        end
        if mode == "mod" then return edge end
    end
end

local function on_end(lost)
    if not tcp or resetting then return end
    if type(lost) ~= "boolean" or (dying and not lost) or step == 0 then
        stop("unexpected_end"); return
    end
    clear()
    started = false
    if send("END|" .. run .. "|" .. step .. "|" .. (lost and "death" or "ending")) then
        command(true)
    end
end

local callbacks = {
    [1]=on_update, [2]=on_render, [13]=on_input, [15]=on_start, [16]=on_end,
    [18]=function() room_event(true) end, [19]=function() room_event(false) end,
    [17]=function() if not resetting then stop("exit") end end
}

if scene then
    callbacks[38] = function(pickup, other)
        if not resetting then scene.notice(preparation, game, run, step, 38, pickup, other) end
    end
    callbacks[11] = function(entity, amount, flags, ref)
        if not resetting then
            scene.notice(preparation, game, run, step, 11, entity, ref and ref.Entity, amount)
        end
    end
end

local function invoke(id, ...)
    if stopped or not callbacks[id] then return end
    local ok, result = pcall(callbacks[id], ...)
    if ok then return result end
    Isaac.DebugString("[IV2] callback " .. id .. ": " .. tostring(result))
    stop("lua_error")
end

if RegisterMod then
    local bridge = RegisterMod("isaac_rl_bridge", 1)
    for id in pairs(callbacks) do
        local callback_id = id
        bridge:AddCallback(callback_id, function(_, ...) return invoke(callback_id, ...) end)
    end
elseif isolated_bootstrap then
    assert(type(Game_0) == "function", "isolated bootstrap Game_0 accessor unavailable")
    assert(type(Isaac.SetBuiltInCallbackState) == "function",
        "isolated bootstrap callback state API unavailable")
    _RunCallback = function(id, _, ...)
        return invoke(id, ...)
    end
    _UnloadMod = function()
        stop("exit")
    end
    for id in pairs(callbacks) do
        Isaac.SetBuiltInCallbackState(id, true)
    end
else
    error("Isaac Mod API unavailable")
end
Isaac.DebugString("[IV2] LuaSocket ready")
