-- Minimal deterministic JSON encoder/decoder used by the controller mod.
-- The sandbox removes io/os/package/debug; this file only uses string/table/math.

local M = {}

M.null = setmetatable({ __json_null = true }, {
  __tostring = function() return "null" end,
})

local ARRAY_MT = { __json_array = true }

function M.array(t)
  return setmetatable(t or {}, ARRAY_MT)
end

function M.is_array(t)
  return getmetatable(t) == ARRAY_MT
end

function M.is_null(v)
  return v == nil or v == M.null
end

local function is_finite_number(x)
  return type(x) == "number" and x == x and x ~= math.huge and x ~= -math.huge
end

local function quote_string(s)
  s = tostring(s)
  local out = { '"' }
  for i = 1, #s do
    local b = string.byte(s, i)
    local c = s:sub(i, i)
    if c == "\\" then
      out[#out + 1] = "\\\\"
    elseif c == '"' then
      out[#out + 1] = '\\"'
    elseif c == "\n" then
      out[#out + 1] = "\\n"
    elseif c == "\r" then
      out[#out + 1] = "\\r"
    elseif c == "\t" then
      out[#out + 1] = "\\t"
    elseif c == "\b" then
      out[#out + 1] = "\\b"
    elseif c == "\f" then
      out[#out + 1] = "\\f"
    elseif b < 32 or b >= 127 then
      out[#out + 1] = string.format("\\u%04x", b)
    else
      out[#out + 1] = c
    end
  end
  out[#out + 1] = '"'
  return table.concat(out)
end

local function encode_value(v, out)
  if v == nil or v == M.null then
    out[#out + 1] = "null"
  elseif type(v) == "boolean" then
    out[#out + 1] = v and "true" or "false"
  elseif type(v) == "number" then
    if not is_finite_number(v) then
      out[#out + 1] = "null"
    elseif v == math.floor(v) and math.abs(v) <= 9007199254740992 then
      local s = string.format("%.0f", v)
      if s == "-0" then s = "0" end
      out[#out + 1] = s
    else
      out[#out + 1] = string.format("%.15g", v)
    end
  elseif type(v) == "string" then
    out[#out + 1] = quote_string(v)
  elseif type(v) == "table" then
    if M.is_array(v) then
      out[#out + 1] = "["
      for i = 1, #v do
        if i > 1 then out[#out + 1] = "," end
        encode_value(v[i], out)
      end
      out[#out + 1] = "]"
    else
      local keys = {}
      for k in pairs(v) do
        if type(k) == "string" then keys[#keys + 1] = k end
      end
      table.sort(keys)
      out[#out + 1] = "{"
      local first = true
      for _, k in ipairs(keys) do
        local val = v[k]
        if val ~= nil then
          if not first then out[#out + 1] = "," end
          first = false
          out[#out + 1] = quote_string(k)
          out[#out + 1] = ":"
          encode_value(val, out)
        end
      end
      out[#out + 1] = "}"
    end
  else
    out[#out + 1] = "null"
  end
end

function M.encode(v)
  local out = {}
  encode_value(v, out)
  return table.concat(out)
end

-- Decoder -----------------------------------------------------------------

local function utf8_encode(cp)
  if cp <= 0x7f then
    return string.char(cp)
  elseif cp <= 0x7ff then
    return string.char(0xc0 + math.floor(cp / 0x40), 0x80 + (cp % 0x40))
  elseif cp <= 0xffff then
    return string.char(
      0xe0 + math.floor(cp / 0x1000),
      0x80 + (math.floor(cp / 0x40) % 0x40),
      0x80 + (cp % 0x40)
    )
  else
    return string.char(
      0xf0 + math.floor(cp / 0x40000),
      0x80 + (math.floor(cp / 0x1000) % 0x40),
      0x80 + (math.floor(cp / 0x40) % 0x40),
      0x80 + (cp % 0x40)
    )
  end
end

local function decode_error(pos, msg)
  error(string.format("json decode error at %d: %s", pos, msg), 0)
end

local function skip_ws(s, pos)
  local n = #s
  while pos <= n do
    local c = s:sub(pos, pos)
    if c == " " or c == "\n" or c == "\r" or c == "\t" then
      pos = pos + 1
    else
      break
    end
  end
  return pos
end

local function parse_string(s, pos)
  local n = #s
  if s:sub(pos, pos) ~= '"' then decode_error(pos, "expected string") end
  pos = pos + 1
  local out = {}
  while pos <= n do
    local c = s:sub(pos, pos)
    if c == '"' then
      return table.concat(out), pos + 1
    elseif c == "\\" then
      pos = pos + 1
      if pos > n then decode_error(pos, "unfinished escape") end
      local e = s:sub(pos, pos)
      if e == '"' or e == "\\" or e == "/" then
        out[#out + 1] = e
        pos = pos + 1
      elseif e == "b" then
        out[#out + 1] = "\b"; pos = pos + 1
      elseif e == "f" then
        out[#out + 1] = "\f"; pos = pos + 1
      elseif e == "n" then
        out[#out + 1] = "\n"; pos = pos + 1
      elseif e == "r" then
        out[#out + 1] = "\r"; pos = pos + 1
      elseif e == "t" then
        out[#out + 1] = "\t"; pos = pos + 1
      elseif e == "u" then
        local hex = s:sub(pos + 1, pos + 4)
        if not hex:match("^[0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F]$") then
          decode_error(pos, "invalid unicode escape")
        end
        local cp = tonumber(hex, 16)
        pos = pos + 5
        if cp >= 0xd800 and cp <= 0xdbff then
          if s:sub(pos, pos + 1) ~= "\\u" then decode_error(pos, "missing low surrogate") end
          local hex2 = s:sub(pos + 2, pos + 5)
          if not hex2:match("^[0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F]$") then
            decode_error(pos, "invalid low surrogate")
          end
          local lo = tonumber(hex2, 16)
          if lo < 0xdc00 or lo > 0xdfff then decode_error(pos, "invalid low surrogate") end
          cp = 0x10000 + ((cp - 0xd800) * 0x400) + (lo - 0xdc00)
          pos = pos + 6
        elseif cp >= 0xdc00 and cp <= 0xdfff then
          decode_error(pos, "unexpected low surrogate")
        end
        out[#out + 1] = utf8_encode(cp)
      else
        decode_error(pos, "invalid escape")
      end
    else
      local b = string.byte(c)
      if b < 32 then decode_error(pos, "control character in string") end
      out[#out + 1] = c
      pos = pos + 1
    end
  end
  decode_error(pos, "unterminated string")
end

local function parse_number(s, pos)
  local n = #s
  local start = pos
  if s:sub(pos, pos) == "-" then pos = pos + 1 end
  local digits = 0
  while pos <= n do
    local c = s:sub(pos, pos)
    if c < "0" or c > "9" then break end
    digits = digits + 1
    pos = pos + 1
  end
  if digits == 0 then decode_error(start, "invalid number") end
  if s:sub(pos, pos) == "." then
    pos = pos + 1
    local frac = 0
    while pos <= n do
      local c = s:sub(pos, pos)
      if c < "0" or c > "9" then break end
      frac = frac + 1
      pos = pos + 1
    end
    if frac == 0 then decode_error(start, "invalid fraction") end
  end
  local c = s:sub(pos, pos)
  if c == "e" or c == "E" then
    pos = pos + 1
    local sign = s:sub(pos, pos)
    if sign == "+" or sign == "-" then pos = pos + 1 end
    local exp = 0
    while pos <= n do
      local d = s:sub(pos, pos)
      if d < "0" or d > "9" then break end
      exp = exp + 1
      pos = pos + 1
    end
    if exp == 0 then decode_error(start, "invalid exponent") end
  end
  local raw = s:sub(start, pos - 1)
  local num = tonumber(raw)
  if not is_finite_number(num) then decode_error(start, "non-finite number") end
  return num, pos
end

local function parse_value(s, pos, depth)
  if depth > 32 then decode_error(pos, "nesting too deep") end
  pos = skip_ws(s, pos)
  local n = #s
  if pos > n then decode_error(pos, "unexpected end") end
  local c = s:sub(pos, pos)
  if c == '"' then
    return parse_string(s, pos)
  elseif c == "{" then
    pos = pos + 1
    local obj = {}
    pos = skip_ws(s, pos)
    if s:sub(pos, pos) == "}" then return obj, pos + 1 end
    while true do
      pos = skip_ws(s, pos)
      local key
      key, pos = parse_string(s, pos)
      pos = skip_ws(s, pos)
      if s:sub(pos, pos) ~= ":" then decode_error(pos, "expected ':'") end
      pos = pos + 1
      local val
      val, pos = parse_value(s, pos, depth + 1)
      obj[key] = val
      pos = skip_ws(s, pos)
      local sep = s:sub(pos, pos)
      if sep == "}" then
        return obj, pos + 1
      elseif sep ~= "," then
        decode_error(pos, "expected ',' or '}'")
      end
      pos = pos + 1
    end
  elseif c == "[" then
    pos = pos + 1
    local arr = M.array({})
    pos = skip_ws(s, pos)
    if s:sub(pos, pos) == "]" then return arr, pos + 1 end
    while true do
      local val
      val, pos = parse_value(s, pos, depth + 1)
      arr[#arr + 1] = val
      pos = skip_ws(s, pos)
      local sep = s:sub(pos, pos)
      if sep == "]" then
        return arr, pos + 1
      elseif sep ~= "," then
        decode_error(pos, "expected ',' or ']'")
      end
      pos = pos + 1
    end
  elseif s:sub(pos, pos + 3) == "true" then
    return true, pos + 4
  elseif s:sub(pos, pos + 4) == "false" then
    return false, pos + 5
  elseif s:sub(pos, pos + 3) == "null" then
    return M.null, pos + 4
  elseif c == "-" or (c >= "0" and c <= "9") then
    return parse_number(s, pos)
  end
  decode_error(pos, "unexpected character")
end

function M.decode(s)
  if type(s) ~= "string" then return nil, "input is not a string" end
  local ok, value, pos = pcall(function()
    local v, p = parse_value(s, 1, 0)
    p = skip_ws(s, p)
    if p <= #s then decode_error(p, "trailing characters") end
    return v, p
  end)
  if not ok then return nil, tostring(value) end
  return value, nil
end

return M
