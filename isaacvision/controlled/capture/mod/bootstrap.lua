-- This extracted Linux installation has no stock callback dispatcher.
-- Install only in the private resources/scripts directory. v1.7.9b:
-- 008033f0 registers the native API, then the engine caches _RunCallback
-- and _UnloadMod before loading mods. 0080bc10 enables individual hooks.
local callbacks = {}
function _RunCallback(id, ...)
    local callback = callbacks[id]
    if callback then return callback(...) end
end

function _UnloadMod()
    for id in pairs(callbacks) do
        Isaac.SetBuiltInCallbackState(id, false)
    end
    callbacks = {}
end

function IVRegister(id, fn)
    assert(not callbacks[id])
    callbacks[id] = fn
    Isaac.SetBuiltInCallbackState(id, true)
end
