#pragma once

// Offline recorder only, Repentance v1.7.9b.J835 (Win32). The worker verifies
// the executable SHA-256 before it sends its first heartbeat. Never follow
// pointers from a different game build or inspect the console's text buffer.
namespace ivconsole {
enum class State { closed, visible, unavailable };

inline bool read_word(uintptr_t address, uint32_t &value) {
    // A game object can disappear during a restart. Copy only the requested
    // word in this process, treating inaccessible memory as a closed gate.
    SIZE_T copied = 0;
    return ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void *>(address),
                             &value, sizeof(value), &copied) && copied == sizeof(value);
}

inline State inspect(HWND hwnd) {
    static_assert(sizeof(uintptr_t) == 4);
#ifdef IV_SMOKE
    const auto slot = reinterpret_cast<uintptr_t>(GetPropW(hwnd, L"IV_SMOKE_GAME"));
#else
    // DAT_00bfd65c is a pointer slot (preferred image base 00400000).
    static const auto base = reinterpret_cast<uintptr_t>(GetModuleHandleW(nullptr));
    if (!base) return State::unavailable;
    const auto slot = base + (0x00bfd65c - 0x00400000);
#endif
    // FUN_00663550 opens Game+0x1bb60's console. FUN_00663d10 advances
    // +0x20 through states 1..4, including closing. FUN_00664d80 skips
    // the panel only at zero. Reload Game each present, including restarts.
    constexpr uintptr_t offset = 0x1bb60 + 0x20;
    uint32_t game = 0, phase = 0;
    if (!slot || !read_word(slot, game) || !game || (game & 3) ||
        game > UINTPTR_MAX - offset || !read_word(game + offset, phase) || phase > 4)
        return State::unavailable;
    return phase ? State::visible : State::closed;
}
} // namespace ivconsole
