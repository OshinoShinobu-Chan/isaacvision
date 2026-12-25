// IsaacVision test recorder, ReShade 6.9.1 add-on (Win32, OpenGL).
// No draws are modified. The writer is started once on the first game present.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <gl/GL.h>
#include <algorithm>
#include <cstdint>
#include <cwchar>
#include <cstring>
#include <memory>
#include <string>
#include <reshade.hpp>
#include "trace.hpp"
#include "hud.hpp"
#include "console.hpp"

namespace {
using namespace reshade;
constexpr unsigned slots = 4, pixels_max = 32 << 20, trace_max = 256 << 10;
constexpr unsigned header_size = 4096, stride = pixels_max + trace_max + 4096;
constexpr unsigned total = header_size + slots * stride;

// Wire layout shared with isaacvision.capture.bridge. One producer and one
// consumer. Slot states: 0 free, 1 owned by GL, 2 committed for the writer.
struct Header {
    char magic[8];
    uint32_t count, slot_bytes;
    volatile LONG hz, stop, heartbeat, drops, status, foreground;
    uint64_t presents, frequency;
    int64_t log_end;
    uint32_t read_us, peak_us, failed_swaps;
    int64_t last_ready;
    volatile LONG64 dimensions; // low 32 bits: width, high 32 bits: height
    // Cumulative in this mapping only. The producer writes seen, the
    // consumer writes approved after the user confirms specific modules.
    volatile LONG overlay_seen, overlay_approved;
    volatile LONG display;
    volatile LONG game_hwnd; // Win32 handle, never included in recorded telemetry
};
struct Frame {
    volatile LONG state;
    uint32_t flags;
    uint64_t present, qpc;
    int64_t log_begin, log_end;
    uint32_t width, height, length, trace_bytes;
    uint32_t submit_us, copy_us;
};
static_assert(sizeof(Frame) == 64 && offsetof(Header, log_end) == 56 &&
              offsetof(Header, last_ready) == 80 && offsetof(Header, dimensions) == 88 &&
              offsetof(Header, overlay_seen) == 96 && offsetof(Header, overlay_approved) == 100 &&
              offsetof(Header, display) == 104 && offsetof(Header, game_hwnd) == 108);
enum : LONG { waiting, online, overlay, no_log, unsupported, too_large, read_error, wrong_aspect,
              console_open, console_unavailable };

// Match aspect.matches_aspect, including the calibrated 854 x 480 window.
constexpr bool matches_aspect(unsigned w, unsigned h) {
    const uint64_t a = 9ull * w, b = 16ull * h;
    return w && h && (a > b ? a - b : b - a) * 1000 <= b;
}
static_assert(matches_aspect(854, 480) && matches_aspect(1281, 720) &&
              matches_aspect(1708, 960) && matches_aspect(1920, 1080) &&
              matches_aspect(2135, 1200) && matches_aspect(2304, 1296) &&
              matches_aspect(2400, 1350) && matches_aspect(2002, 1125) &&
              !matches_aspect(2003, 1125) &&
              !matches_aspect(855, 480) && !matches_aspect(3441, 1358));
struct CloseWinHandle {
    void operator()(HANDLE h) const noexcept {
        if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
    }
};
struct UnmapView {
    void operator()(Header *view) const noexcept { UnmapViewOfFile(view); }
};
using Handle = std::unique_ptr<void, CloseWinHandle>;
Handle mapping, published, log_file;
std::unique_ptr<Header, UnmapView> shared;
std::wstring log_path;
DWORD last_open = 0;
bool tried = false;
HWND window = nullptr;
ivhud::Badge badge;
DWORD connected_at = 0;
HGLRC context = nullptr;
int64_t previous_end = -1;
uint64_t next_due = 0;

uint64_t ticks() {
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    return now.QuadPart;
}
uint32_t micros(uint64_t start) {
    return static_cast<uint32_t>((ticks() - start) * 1000000 / shared->frequency);
}
Frame *frame_at(unsigned index) {
    return reinterpret_cast<Frame *>(reinterpret_cast<char *>(shared.get()) + header_size + index * stride);
}
char *payload(Frame *f) { return reinterpret_cast<char *>(f + 1); }

std::wstring setting(const std::wstring &base, const wchar_t *file) {
    Handle h(CreateFileW((base + file).c_str(), GENERIC_READ, FILE_SHARE_READ,
                         nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr));
    if (h.get() == INVALID_HANDLE_VALUE) return {};
    char bytes[4096];
    DWORD size = 0;
    const BOOL ok = ReadFile(h.get(), bytes, sizeof(bytes), &size, nullptr);
    if (!ok || !size || size == sizeof(bytes)) return {};
    while (size && (bytes[size - 1] == '\n' || bytes[size - 1] == '\r')) --size;
    wchar_t text[4096];
    const int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, bytes, size, text, 4096);
    std::wstring value(text, n);
    if (n < 4 || value[1] != L':' || value[2] != L'\\' ||
        value.find_first_of(L"\"\r\n") != std::wstring::npos ||
        value.find(L'\0') != std::wstring::npos) return {};
    return value;
}
bool leaf_is(const std::wstring &path, const wchar_t *leaf) {
    const size_t i = path.rfind(L'\\');
    return i != std::wstring::npos && _wcsicmp(path.c_str() + i + 1, leaf) == 0;
}
void disconnect() {
    if (shared) {
        InterlockedExchange(&shared->stop, 1);
        shared.reset();
    }
    mapping.reset();
    published.reset();
    log_file.reset();
}
void connect() {
    wchar_t local[1024]{};
    DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", local, 1024);
    if (!n || n >= 1024) return;
    auto base = std::wstring(local) + L"\\IsaacVision\\TestCapture\\";
    log_path = setting(base, L"logpath.txt");
    if (!leaf_is(log_path, L"log.txt")) return;
#ifndef IV_SMOKE
    auto exe = setting(base, L"worker.txt");
    if (!leaf_is(exe, L"IsaacVision.exe")) return;
#endif
    const auto pid = std::to_wstring(GetCurrentProcessId());
    const auto map_name = L"Local\\IsaacVision.Test.v4." + pid;
    const auto ready_name = L"Local\\IsaacVision.Ready.v4." + pid;
    mapping.reset(CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, total,
                                     map_name.c_str()));
    if (!mapping || GetLastError() == ERROR_ALREADY_EXISTS) { disconnect(); return; }
    published.reset(CreateEventW(nullptr, FALSE, FALSE, ready_name.c_str()));
    if (!published || GetLastError() == ERROR_ALREADY_EXISTS) { disconnect(); return; }
    shared.reset(static_cast<Header *>(MapViewOfFile(mapping.get(), FILE_MAP_ALL_ACCESS, 0, 0, total)));
    if (!shared) { disconnect(); return; }
    memcpy(shared->magic, "IVCAP04", 8);
    shared->count = slots;
    shared->slot_bytes = stride;
    LARGE_INTEGER frequency;
    QueryPerformanceFrequency(&frequency);
    shared->frequency = frequency.QuadPart;
    shared->log_end = -1;
#ifndef IV_SMOKE
    auto args = L"\"" + exe + L"\" --worker " + pid;
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    if (!CreateProcessW(exe.c_str(), args.data(), nullptr, nullptr, FALSE, 0, nullptr,
                        exe.substr(0, exe.rfind(L'\\')).c_str(), &si, &pi)) {
        disconnect();
        return;
    }
    Handle thread(pi.hThread), process(pi.hProcess);
#else
    wchar_t event_name[128]{};
    DWORD length = GetEnvironmentVariableW(L"IV_SMOKE_READY", event_name, 128);
    if (length && length < 128) {
        Handle signal(OpenEventW(EVENT_MODIFY_STATE, FALSE, event_name));
        if (signal) SetEvent(signal.get());
    }
#endif
}
int64_t log_size() {
    if (!log_file) {
        const DWORD now = GetTickCount();
        if (last_open && now - last_open < 1000) return -1;
        last_open = now;
        HANDLE file = CreateFileW(log_path.c_str(), FILE_READ_ATTRIBUTES,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, 0, nullptr);
        if (file == INVALID_HANDLE_VALUE) return -1;
        log_file.reset(file);
    }
    LARGE_INTEGER n;
    if (GetFileSizeEx(log_file.get(), &n)) return n.QuadPart;
    log_file.reset();
    return -1;
}

// GL entry points belong to the current context. Fence polling never waits.
struct GL {
    void (APIENTRY *gen)(GLsizei, GLuint *);
    void (APIENTRY *del)(GLsizei, const GLuint *);
    void (APIENTRY *bind)(GLenum, GLuint);
    void (APIENTRY *allocate)(GLenum, intptr_t, const void *, GLenum);
    void (APIENTRY *update)(GLenum, intptr_t, intptr_t, const void *);
    void (APIENTRY *parameter)(GLenum, GLenum, GLint *);
    void *(APIENTRY *map)(GLenum, intptr_t, intptr_t, GLbitfield);
    GLboolean (APIENTRY *unmap)(GLenum);
    void (APIENTRY *bind_fb)(GLenum, GLuint);
    void *(APIENTRY *fence)(GLenum, GLbitfield);
    GLenum (APIENTRY *poll)(void *, GLbitfield, uint64_t);
    void (APIENTRY *remove)(void *);
    HDC (WINAPI *read_dc)();
    bool load() {
        read_dc = reinterpret_cast<decltype(read_dc)>(wglGetProcAddress("wglGetCurrentReadDCARB"));
        if (reinterpret_cast<intptr_t>(read_dc) >= -1 && reinterpret_cast<intptr_t>(read_dc) <= 3)
            read_dc = nullptr;
#define LOAD(member, name) do { \
    member = reinterpret_cast<decltype(member)>(wglGetProcAddress(name)); \
    if (reinterpret_cast<intptr_t>(member) <= 3 && \
        reinterpret_cast<intptr_t>(member) >= -1) return false; \
} while (false)
        LOAD(gen, "glGenBuffers"); LOAD(del, "glDeleteBuffers");
        LOAD(bind, "glBindBuffer"); LOAD(allocate, "glBufferData");
        LOAD(update, "glBufferSubData");
        LOAD(parameter, "glGetBufferParameteriv");
        LOAD(map, "glMapBufferRange"); LOAD(unmap, "glUnmapBuffer");
        LOAD(bind_fb, "glBindFramebuffer"); LOAD(fence, "glFenceSync");
        LOAD(poll, "glClientWaitSync"); LOAD(remove, "glDeleteSync");
#undef LOAD
        return true;
    }
} gl{};
constexpr GLenum pack = 0x88EB, pack_binding = 0x88ED, read_fb = 0x8CA8, read_binding = 0x8CAA;
struct Readback {
    GLuint pbo = 0;
    uint32_t capacity = 0;
    uint64_t marker = 0;
    void *sync = nullptr;
    bool submitted = false;
};
Readback buffers[slots];
int current = -1;
bool usable = false;

void discard(unsigned i, bool same_context) {
    auto &b = buffers[i];
    if (same_context && b.sync) gl.remove(b.sync);
    if (same_context && b.pbo) gl.del(1, &b.pbo);
    if (frame_at(i)->state == 1) {
        InterlockedExchange(&frame_at(i)->state, 0);
        ++shared->drops;
    }
    b = {};
}
void reset(bool same_context) {
    for (unsigned i = 0; i < slots; ++i) discard(i, same_context);
    current = -1;
    next_due = 0;
    previous_end = -1;
    ivtrace::begin(false);
}
void drain() {
    // Retire the oldest outstanding transfer first, even when GPU completion
    // order differs. At most one CPU pixel copy on each game present.
    int oldest = -1;
    for (unsigned i = 0; i < slots; ++i) {
        if (!buffers[i].submitted) continue;
        if (oldest < 0 || frame_at(i)->present < frame_at(oldest)->present) oldest = i;
    }
    if (oldest < 0) return;
    auto &b = buffers[oldest];
    Frame *f = frame_at(oldest);
    const GLenum ready = gl.poll(b.sync, 0, 0);
    if (ready == 0x911B && shared->presents - f->present < 15) return; // timeout
    if (ready != 0x911A && ready != 0x911C) {
        shared->status = read_error;
        discard(oldest, true);
        return;
    }
    const auto start = ticks();
    GLint last = 0;
    glGetIntegerv(pack_binding, &last);
    gl.bind(pack, b.pbo);
    auto src = gl.map(pack, 0, f->length, 1); // GL_MAP_READ_BIT
    bool success = false;
    if (src) {
        // Do not consume the game's GL error queue. An unchanged sentinel
        // indicates a skipped/failed read; never recycle stale PBO data.
        success = memcmp(src, &b.marker, sizeof(b.marker)) != 0;
        if (success) memcpy(payload(f), src, f->length);
        success = gl.unmap(pack) == GL_TRUE && success;
    }
    gl.bind(pack, last);
    gl.remove(b.sync);
    b.sync = nullptr;
    b.submitted = false;
    f->copy_us = micros(start);
    if (!success) { shared->status = read_error; ++shared->drops; }
    InterlockedExchange(&f->state, success ? 2 : 0);
    if (success) {
        InterlockedExchange64(&shared->last_ready, f->present);
        SetEvent(published.get());
    }
}
void submit(unsigned i, unsigned w, unsigned h, uint64_t now, int64_t before, int64_t end) {
    auto &b = buffers[i];
    auto *f = frame_at(i);
    f->present = shared->presents;
    f->qpc = now;
    f->log_begin = before;
    f->log_end = end;
    f->width = w;
    f->height = h;
    f->length = w * h * 4;
    f->flags = 0;
    f->trace_bytes = static_cast<uint32_t>(ivtrace::finish(payload(f) + f->length, trace_max));
    GLint last_pbo = 0, last_fb = 0, last_read = 0, saved[4]{};
    const GLenum params[] = {GL_PACK_ALIGNMENT, GL_PACK_ROW_LENGTH, GL_PACK_SKIP_ROWS, GL_PACK_SKIP_PIXELS};
    glGetIntegerv(pack_binding, &last_pbo);
    glGetIntegerv(read_binding, &last_fb);
    if (last_fb) gl.bind_fb(read_fb, 0);
    GLboolean dual = GL_FALSE;
    glGetBooleanv(GL_DOUBLEBUFFER, &dual);
    if (!dual) {
        if (last_fb) gl.bind_fb(read_fb, last_fb);
        shared->status = unsupported;
        discard(i, true);
        usable = false;
        return;
    }
    glGetIntegerv(GL_READ_BUFFER, &last_read);
    glReadBuffer(GL_BACK);
    for (int k = 0; k < 4; ++k) {
        glGetIntegerv(params[k], &saved[k]);
        glPixelStorei(params[k], k ? 0 : 4);
    }
    if (!b.pbo) gl.gen(1, &b.pbo);
    if (b.pbo) {
        gl.bind(pack, b.pbo);
        if (b.capacity < f->length) {
            gl.allocate(pack, f->length, nullptr, 0x88E1); // GL_STREAM_READ
            GLint actual = 0;
            gl.parameter(pack, 0x8764, &actual); // GL_BUFFER_SIZE
            b.capacity = actual > 0 ? static_cast<uint32_t>(actual) : 0;
        }
        if (b.capacity >= f->length) {
            b.marker = now ^ UINT64_C(0x7218ABF4EC39D5B6);
            gl.update(pack, 0, sizeof(b.marker), &b.marker);
            glReadPixels(0, 0, w, h, 0x80E1, GL_UNSIGNED_BYTE, nullptr); // GL_BGRA
            b.sync = gl.fence(0x9117, 0); // GL_SYNC_GPU_COMMANDS_COMPLETE
        }
    }
    gl.bind(pack, last_pbo);
    for (int k = 0; k < 4; ++k) glPixelStorei(params[k], saved[k]);
    glReadBuffer(last_read);
    if (last_fb) gl.bind_fb(read_fb, last_fb);
    if (!b.sync) { shared->status = read_error; discard(i, true); return; }
    f->submit_us = micros(now);
    current = static_cast<int>(i);
}
bool active() {
    return shared && !shared->stop && shared->hz > 0 &&
        GetTickCount() - static_cast<DWORD>(shared->heartbeat) < 3000;
}
// All state is owned by one presenting thread. Never wait for another
// swapchain, and never operate on a PBO in a different OpenGL context.
volatile LONG owner = 0;
bool own_thread() {
    return static_cast<DWORD>(owner) == GetCurrentThreadId();
}
bool in_foreground(HWND hwnd) {
#ifdef IV_SMOKE
    // This test build rejects the real game. An invisible synthetic window can
    // exercise large sizes without changing the user's foreground application.
    if (!IsWindowVisible(hwnd) && GetPropW(hwnd, L"IV_SYNTHETIC_HIDDEN")) return true;
#endif
    return GetForegroundWindow() == hwnd && !IsIconic(hwnd) && IsWindowVisible(hwnd);
}
void present(api::command_queue *, api::swapchain *chain, const api::rect *,
             const api::rect *, uint32_t, const api::rect *) {
    HWND hwnd = static_cast<HWND>(chain->get_hwnd());
    HGLRC rc = wglGetCurrentContext();
    if (!hwnd || !rc) return;
    if (!owner && in_foreground(hwnd))
        InterlockedCompareExchange(&owner, static_cast<LONG>(GetCurrentThreadId()), 0);
    if (!own_thread() || (window && hwnd != window)) return;
    if (!tried) {
        if (!in_foreground(hwnd)) return;
        tried = true;
        connected_at = GetTickCount();
        try { connect(); } catch (...) { disconnect(); }
        if (!shared)
            reshade::log::message(reshade::log::level::error, "IsaacVision: worker configuration or startup failed.");
        window = hwnd;
    }
    if (!shared || shared->stop) {
        if (shared && next_due && context == rc) reset(true);
        ivtrace::begin(false);
        return;
    }
    if (!window) window = hwnd;
    const uint64_t now = ticks();
    ++shared->presents;
    if (!context) {
        context = rc;
        usable = gl.load();
    } else if (context != rc) {
        previous_end = -1;
        shared->status = unsupported;
        ivtrace::begin(false);
        return;
    }
    if (current >= 0) { // The previous swap never returned success.
        discard(current, true);
        ++shared->failed_swaps;
        current = -1;
    }
    const auto before = previous_end, end = log_size();
    previous_end = end;
    InterlockedExchange64(&shared->log_end, end);
    const bool focus = in_foreground(hwnd);
    shared->foreground = focus;
    RECT r{};
    GetClientRect(hwnd, &r);
    const unsigned w = r.right, h = r.bottom;
    const auto dimensions = static_cast<LONG64>((static_cast<uint64_t>(h) << 32) | w);
    const bool resized = InterlockedExchange64(&shared->dimensions, dimensions) != dimensions;
    shared->game_hwnd = HandleToLong(hwnd);
    // DLL presence cannot tell whether a notification is actually visible.
    // Never read another frame of a newly detected module until the user
    // acknowledges it. Keep the gate closed even on a transient load.
    LONG seen = shared->overlay_seen;
    if (!(seen & 1) && GetModuleHandleW(L"GameOverlayRenderer.dll")) seen |= 1;
    if (!(seen & 2) && GetModuleHandleW(L"DiscordHook.dll")) seen |= 2;
    if (!(seen & 4) && GetModuleHandleW(L"RTSSHooks.dll")) seen |= 4;
    if (!(seen & 8) && GetModuleHandleW(L"nvspcap.dll")) seen |= 8;
    if (seen != shared->overlay_seen) InterlockedExchange(&shared->overlay_seen, seen);
    LONG status = online;
    if (!usable || WindowFromDC(wglGetCurrentDC()) != hwnd ||
        (gl.read_dc && WindowFromDC(gl.read_dc()) != hwnd)) status = unsupported;
    else if (end < 0) status = no_log;
    else if (w < 2 || h < 2) status = too_large;
    else if (seen & ~shared->overlay_approved) status = overlay;
    else if (!shared->heartbeat) status = waiting;
    else {
        // Check on every present, even at zero requested Hz, so closing
        // the console can resume the worker without a key or Mod callback.
        const auto console = ivconsole::inspect(hwnd);
        if (console == ivconsole::State::visible) status = console_open;
        else if (console == ivconsole::State::unavailable) status = console_unavailable;
    }
    if (status == online) {
        if (!matches_aspect(w, h)) status = wrong_aspect;
        else if (w > 8192 || h > 8192 || static_cast<uint64_t>(w) * h > pixels_max / 4)
            status = too_large;
        // During WM_SIZE the client rectangle may change before the drawable.
        // Check the back buffer before arming a new interval.
        else if (resized || !next_due) {
            const auto back = chain->get_current_back_buffer();
            const auto desc = chain->get_device()->get_resource_desc(back);
            if (desc.texture.width != w || desc.texture.height != h) status = waiting;
        }
    }
    shared->status = status;
    if (resized || !active() || !focus || status != online || before < 0 || end < before) {
        if (next_due) reset(true);
        ivtrace::begin(false);
        return;
    }
    drain();
    // The first interval after resuming started with tracing disarmed.
    if (!next_due && !ivtrace::ready()) return;
    const LONG hz = shared->hz;
    if (hz <= 0) return;
    const auto interval = shared->frequency / std::min<LONG>(hz, 60);
    if (now + interval / 16 >= next_due) {
        next_due = (now > next_due + interval ? now : next_due) + interval;
        unsigned i = 0;
        for (; i < slots; ++i)
            if (InterlockedCompareExchange(&frame_at(i)->state, 1, 0) == 0) break;
        if (i < slots) submit(i, w, h, now, before, end);
        else ++shared->drops;
    }
    ivtrace::begin(false);
    shared->read_us = micros(now);
    shared->peak_us = std::max(shared->peak_us, shared->read_us);
}
unsigned display_state() {
    if (!shared) return ivhud::error;
    const unsigned word = shared->display;
    if (shared->stop) return word == ivhud::stopped || word == ivhud::mod_missing ? word : ivhud::error;
    const DWORD heartbeat = shared->heartbeat;
    if (!heartbeat) return GetTickCount() - connected_at < 5000 ? ivhud::waiting : ivhud::error;
    if (GetTickCount() - heartbeat >= 3000) return ivhud::error;
    if (shared->status == console_open) return ivhud::console;
    if (shared->status == console_unavailable) return ivhud::console_error;
    if (shared->status >= no_log && shared->status != wrong_aspect) return ivhud::error;
    // A disabled observer needs action in the Mods menu even if the
    // assistant is also waiting for consent. Neither warning opens the gate.
    if (word >= ivhud::mod_disabled && word <= ivhud::mod_missing) return word;
    if (shared->overlay_seen & ~shared->overlay_approved) return ivhud::review;
    if (shared->status == wrong_aspect && word != ivhud::paused && word != ivhud::storage)
        return ivhud::aspect;
    return word;
}
void finish_present(api::command_queue *, api::swapchain *chain) {
    if (!own_thread() || !window || chain->get_hwnd() != window) return;
    badge.update(window, in_foreground(window), display_state());
    if (!shared || context != wglGetCurrentContext()) return;
#ifdef IV_SMOKE
    SetPropW(window, L"IV_SMOKE_SUBMITTED", reinterpret_cast<HANDLE>(current >= 0 ? 2 : 1));
    SetPropW(window, L"IV_SMOKE_STATUS", reinterpret_cast<HANDLE>(shared->status + 1));
    SetPropW(window, L"IV_SMOKE_HZ", reinterpret_cast<HANDLE>(shared->hz + 1));
#endif
    if (current >= 0) {
        buffers[current].submitted = true;
        current = -1;
    }
    ivtrace::begin(active() && shared->foreground && shared->status == online);
}
void destroy(api::swapchain *chain, bool resize) {
    if (!own_thread() || chain->get_hwnd() != window) return;
    badge.close();
    if (!shared) return;
    reset(context && context == wglGetCurrentContext());
    context = nullptr;
    if (!resize) {
        shared->game_hwnd = 0;
        window = nullptr;
        shared->foreground = 0;
        InterlockedExchange(&owner, 0);
    }
}
} // namespace

extern "C" __declspec(dllexport) bool AddonInit(HMODULE self, HMODULE host) {
    wchar_t exe[4096]{};
    DWORD n = GetModuleFileNameW(nullptr, exe, 4096);
#ifdef IV_SMOKE
    if (!n || n >= 4096 || !leaf_is(exe, L"iv-smoke.exe")) return false;
#else
    if (!n || n >= 4096 || !leaf_is(exe, L"isaac-ng.exe")) return false;
#endif
    if (!reshade::register_addon(self, host)) return false;
    // Its present callback closes the trace before ours consumes it.
    ivtrace::install();
    reshade::register_event<reshade::addon_event::present>(present);
    reshade::register_event<reshade::addon_event::finish_present>(finish_present);
    reshade::register_event<reshade::addon_event::destroy_swapchain>(destroy);
    return true;
}
extern "C" __declspec(dllexport) void AddonUninit(HMODULE self, HMODULE host) {
    if (own_thread()) badge.close();
    ivtrace::uninstall();
    reshade::unregister_addon(self, host);
    disconnect();
}
