-- IsaacVision Controller Mod (whitelisted command bridge)
--
-- The external host writes data-only request files into this mod's local
-- bridge/ directory.  Each request file returns a JSON string; this mod polls
-- them in sequence via require(), parses the JSON, validates the envelope and
-- dispatches only the whitelisted high-level handlers in ops.lua.  There is no
-- arbitrary Lua evaluation, rendering API, or memory write exposed here.
--
-- Responses are emitted as chunked JSON lines through Isaac.DebugString and
-- reassembled by dataset/controller/transport.py from the game log.
--
-- Protocol doc: docs/controller_bridge.md
-- Target model schema: schema_version 0.9

local json = require("ivjson")
local ops = require("ivops")

local mod = RegisterMod("IsaacVision Controller", 1)

local PROTO = "isaacvision.controller/1"
local MOD_VERSION = "0.1.0"
local SCHEMA_TARGET = "0.9"
local BRIDGE_DIR = "bridge"
local CHUNK_SIZE = 1800
local READY_INTERVAL_FRAMES = 60
local CACHE_LIMIT = 64
local MAX_REQUEST_ID_LEN = 128

local SESSION_ID = 0
pcall(function() SESSION_ID = math.floor(Isaac.GetTime()) end)

local function is_finite_number(x)
  return type(x) == "number" and x == x and x ~= math.huge and x ~= -math.huge
end

local function checksum32(s)
  local c = 0
  for i = 1, #s do
    c = (c * 33 + string.byte(s, i)) % 4294967296
  end
  return c
end

local function safe_frame()
  local ok, v = pcall(function() return Game():GetFrameCount() end)
  if ok and is_finite_number(v) then return v end
  return 0
end

local function safe_time()
  local ok, v = pcall(function() return Isaac.GetTime() end)
  if ok and is_finite_number(v) then return v end
  return 0
end

local function emit_message(seq, payload)
  local ok_encode, text = pcall(function() return json.encode(payload) end)
  if not ok_encode then
    Isaac.DebugString("IVCMD_ERR|encode|" .. tostring(text))
    return
  end
  local sum = checksum32(text)
  local total = #text
  local n = math.max(1, math.ceil(total / CHUNK_SIZE))
  for i = 1, n do
    local start_pos = (i - 1) * CHUNK_SIZE + 1
    local chunk = text:sub(start_pos, start_pos + CHUNK_SIZE - 1)
    Isaac.DebugString(string.format(
      "IVCMD|1|%.0f|%.0f|%.0f|%.0f|%.0f|%.0f|%.0f|%s",
      SESSION_ID, seq, payload.frame or 0, i, n, total, sum, chunk
    ))
  end
end

local next_seq = 1

local function emit_ready(frame, time_ms)
  emit_message(0, {
    proto = PROTO,
    kind = "ready",
    session = SESSION_ID,
    mod_version = MOD_VERSION,
    schema_target = SCHEMA_TARGET,
    frame = frame,
    time_ms = time_ms,
    next_seq = next_seq,
    operations = json.array(ops.operation_names()),
  })
end

local response_cache = {}
local cache_order = {}

local function cache_get(request_id)
  return response_cache[request_id]
end

local function cache_put(request_id, outcome)
  if response_cache[request_id] == nil then
    cache_order[#cache_order + 1] = request_id
  end
  response_cache[request_id] = outcome
  while #cache_order > CACHE_LIMIT do
    local old = table.remove(cache_order, 1)
    response_cache[old] = nil
  end
end

local function is_plain_object(v)
  return type(v) == "table" and v ~= json.null and not json.is_array(v)
end

local function valid_request_id(s)
  return type(s) == "string"
    and #s >= 1 and #s <= MAX_REQUEST_ID_LEN
    and s:match("^[A-Za-z0-9_%.:%-]+$") ~= nil
end

local function success_outcome(request_id, op, data)
  return { ok = true, request_id = request_id, op = op, data = data or {} }
end

local function error_outcome(request_id, op, code, message)
  return {
    ok = false,
    request_id = request_id or "",
    op = op or "",
    error_code = code or "E_INTERNAL",
    message = message or "",
  }
end

local function emit_outcome(seq, frame, time_ms, outcome, cached)
  local payload = {
    proto = PROTO,
    kind = "response",
    session = SESSION_ID,
    seq = seq,
    request_id = outcome.request_id or "",
    op = outcome.op or "",
    ok = outcome.ok == true,
    frame = frame,
    time_ms = time_ms,
    cached = cached == true,
  }
  if outcome.ok then
    payload.data = outcome.data or {}
  else
    payload.error_code = outcome.error_code or "E_INTERNAL"
    payload.message = outcome.message or ""
  end
  emit_message(seq, payload)
end

local function handle_payload(seq, payload, frame, time_ms)
  if type(payload) ~= "string" then
    emit_outcome(seq, frame, time_ms, error_outcome(
      "", "", "E_BAD_REQUEST", "command file must return a JSON string"
    ), false)
    return
  end
  local decoded, derr = json.decode(payload)
  if decoded == nil then
    emit_outcome(seq, frame, time_ms, error_outcome(
      "", "", "E_BAD_REQUEST", "invalid request JSON: " .. tostring(derr)
    ), false)
    return
  end
  if not is_plain_object(decoded) then
    emit_outcome(seq, frame, time_ms, error_outcome(
      "", "", "E_BAD_REQUEST", "request envelope must be a JSON object"
    ), false)
    return
  end

  local req_id = decoded.request_id
  if not valid_request_id(req_id) then req_id = "" end
  local op_name = type(decoded.op) == "string" and decoded.op or ""

  local allowed_env = { proto = true, request_id = true, op = true, args = true }
  for key in pairs(decoded) do
    if not allowed_env[key] then
      emit_outcome(seq, frame, time_ms, error_outcome(
        req_id, op_name, "E_BAD_REQUEST", "unknown envelope field: " .. tostring(key)
      ), false)
      return
    end
  end
  if decoded.proto ~= PROTO then
    emit_outcome(seq, frame, time_ms, error_outcome(
      req_id, op_name, "E_BAD_REQUEST", "unsupported protocol"
    ), false)
    return
  end
  if not valid_request_id(decoded.request_id) then
    emit_outcome(seq, frame, time_ms, error_outcome(
      "", op_name, "E_BAD_REQUEST", "invalid request_id"
    ), false)
    return
  end
  if type(decoded.op) ~= "string" or decoded.op == "" then
    emit_outcome(seq, frame, time_ms, error_outcome(
      req_id, "", "E_BAD_REQUEST", "op is required"
    ), false)
    return
  end

  local cached = cache_get(req_id)
  if cached ~= nil then
    if cached.op ~= decoded.op then
      emit_outcome(seq, frame, time_ms, error_outcome(
        req_id, decoded.op, "E_BAD_REQUEST", "request_id reused with a different operation"
      ), false)
      return
    end
    emit_outcome(seq, frame, time_ms, cached, true)
    return
  end

  local args = decoded.args
  if args == nil or args == json.null then
    args = {}
  elseif not is_plain_object(args) then
    local outcome = error_outcome(req_id, decoded.op, "E_BAD_REQUEST", "args must be an object")
    cache_put(req_id, outcome)
    emit_outcome(seq, frame, time_ms, outcome, false)
    return
  end

  local handler = ops.handlers[decoded.op]
  if handler == nil then
    local outcome = error_outcome(
      req_id, decoded.op, "E_UNKNOWN_OP", "operation is not in the controller whitelist"
    )
    cache_put(req_id, outcome)
    emit_outcome(seq, frame, time_ms, outcome, false)
    return
  end

  local ok, data, err_code, err_msg = pcall(handler, args)
  local outcome
  if not ok then
    outcome = error_outcome(
      req_id, decoded.op, "E_INTERNAL", "handler error: " .. tostring(data)
    )
  elseif data == nil then
    outcome = error_outcome(
      req_id, decoded.op, err_code or "E_OPERATION_FAILED", err_msg or "operation failed"
    )
  else
    outcome = success_outcome(req_id, decoded.op, data)
  end
  cache_put(req_id, outcome)
  emit_outcome(seq, frame, time_ms, outcome, false)
end

local last_require_error = nil

local function poll_command(frame, time_ms)
  local module_name = string.format("%s/ivcmd_%.0f_%06d", BRIDGE_DIR, SESSION_ID, next_seq)
  local ok, payload = pcall(require, module_name)
  if not ok then
    local msg = tostring(payload)
    if not msg:find("not found", 1, true) then
      if last_require_error ~= msg then
        last_require_error = msg
        Isaac.DebugString("IVCMD_ERR|require|" .. msg)
      end
    end
    return
  end
  last_require_error = nil
  local seq = next_seq
  next_seq = next_seq + 1
  local ok_handle, err = pcall(function()
    handle_payload(seq, payload, frame, time_ms)
  end)
  if not ok_handle then
    Isaac.DebugString("IVCMD_ERR|handle|" .. tostring(err))
  end
end

local update_count = 0

local function on_post_update()
  update_count = update_count + 1
  local frame = safe_frame()
  local time_ms = safe_time()
  if update_count == 1 or (update_count % READY_INTERVAL_FRAMES) == 0 then
    emit_ready(frame, time_ms)
  end
  poll_command(frame, time_ms)
end

mod:AddCallback(ModCallbacks.MC_POST_UPDATE, on_post_update)
