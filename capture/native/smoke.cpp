// IsaacVision synthetic capture smoke window (Win32 x86, OpenGL 1.1 / WGL).
//
// Build:
//   cl /EHsc /MT /O2 /std:c++17 smoke.cpp /link user32.lib gdi32.lib opengl32.lib
//
// This is a standalone ReShade add-on test target. It creates a new relative
// "log.txt" (never overwriting an existing one), shows one synthetic OpenGL
// window, writes the IVOBS1 observer protocol for two fake games, and exits.

#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0601
#endif
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX

#include <windows.h>
#include <GL/gl.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <thread>

#include <fcntl.h>
#include <io.h>

#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#endif

namespace {

int kClientWidth = 854;
int kClientHeight = 480;
constexpr wchar_t kWindowClass[] = L"IsaacVisionSyntheticCaptureSmoke";
constexpr wchar_t kWindowTitle[] = L"IsaacVision synthetic capture test";
// Only the root slot is supplied by the fixture. The add-on follows the same
// pointer and reads the same field as it does for the supported executable.
struct SyntheticGame {
    uint8_t padding[0x1bb80];
    uint32_t console;
};
SyntheticGame game{};
SyntheticGame *game_slot = &game;
// Outer window size requested at creation time; used to lift Windows' default
// maximum tracking size so windows larger than the desktop are not clamped.
int g_window_width = 0;
int g_window_height = 0;

// Timeline, in seconds from the first presented frame.
constexpr double kWarmupSeconds = 2.0;
constexpr double kGame1Seconds = 6.0;
// The wide V10 test resizes and restores during the first single-player run.
constexpr double kWideGame1Seconds = 12.0;
constexpr double kGapSeconds = 0.25;
constexpr double kGame2Seconds = 6.0;
constexpr double kTailSeconds = 0.5;

struct Timeline {
    double game1_start;
    double game1_end;
    double game2_start;
    double game2_end;
    double exit_time;
};

Timeline make_timeline(bool wide) {
    const double game1_seconds = wide ? kWideGame1Seconds : kGame1Seconds;
    const double game1_start = kWarmupSeconds;
    const double game1_end = game1_start + game1_seconds;
    const double game2_start = game1_end + kGapSeconds;
    const double game2_end = game2_start + kGame2Seconds;
    return {game1_start, game1_end, game2_start, game2_end,
            game2_end + kTailSeconds};
}

constexpr double kPi = 3.14159265358979323846;

using Clock = std::chrono::steady_clock;
// 16667 us gives a strict upper bound just under 60 frames per second.
constexpr auto kFramePeriod = std::chrono::microseconds(16667);

enum class Phase {
    Warmup,
    Game1,
    Gap,
    Game2,
    Tail,
    Done,
};

Phase phase_at(const Timeline &timeline, double elapsed) {
    if (elapsed < timeline.game1_start) return Phase::Warmup;
    if (elapsed < timeline.game1_end) return Phase::Game1;
    if (elapsed < timeline.game2_start) return Phase::Gap;
    if (elapsed < timeline.game2_end) return Phase::Game2;
    if (elapsed < timeline.exit_time) return Phase::Tail;
    return Phase::Done;
}

// Drive the extra resizes on the owning thread between swaps. The first one
// (from ultrawide to the preset) must come from the worker in another process.
bool resize_client(HWND hwnd, int width, int height) {
    RECT r{0, 0, width, height};
    return AdjustWindowRectEx(&r, WS_OVERLAPPEDWINDOW, FALSE, 0) &&
        SetWindowPos(hwnd, nullptr, 0, 0, r.right - r.left, r.bottom - r.top,
                     SWP_NOACTIVATE | SWP_NOMOVE | SWP_NOZORDER);
}

unsigned property(HWND hwnd, LPCWSTR name) {
    // The test add-on stores value+1, so a missing property decodes to UINT_MAX.
    return static_cast<unsigned>(reinterpret_cast<uintptr_t>(GetPropW(hwnd, name))) - 1;
}

// Creates a brand-new log.txt in the current working directory. CREATE_NEW
// guarantees that an existing log is never truncated, appended to, or replaced.
FILE *open_new_log() {
    HANDLE handle = CreateFileW(
        L"log.txt",
        GENERIC_WRITE,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr,
        CREATE_NEW,
        FILE_ATTRIBUTE_NORMAL,
        nullptr);
    if (handle == INVALID_HANDLE_VALUE) return nullptr;

    const int fd = _open_osfhandle(
        reinterpret_cast<intptr_t>(handle), _O_WRONLY | _O_BINARY);
    if (fd == -1) {
        CloseHandle(handle);
        DeleteFileW(L"log.txt");
        return nullptr;
    }

    FILE *file = _fdopen(fd, "wb");
    if (!file) {
        _close(fd);
        DeleteFileW(L"log.txt");
        return nullptr;
    }
    return file;
}

bool write_start(FILE *log_file, unsigned long seq) {
    if (std::fprintf(log_file,
                     "[INFO] - IVOBS1|start|%lu|continued=0\n",
                     seq) < 0) {
        return false;
    }
    return std::fflush(log_file) == 0;
}

bool write_frame(FILE *log_file, unsigned long seq, unsigned long game_frame) {
    if (std::fprintf(log_file,
                     "[INFO] - IVOBS1|frame|%lu|single_player=1|game_frame=%lu|"
                     "player_character_id=7|boss_hp_on_bottom=-|coins=3|bombs=1|"
                     "keys=0|paused=0|controls_enabled=1\n",
                     seq, game_frame) < 0) {
        return false;
    }
    return std::fflush(log_file) == 0;
}

bool write_end(FILE *log_file, unsigned long seq) {
    if (std::fprintf(log_file, "[INFO] - IVOBS1|end|%lu\n", seq) < 0) {
        return false;
    }
    return std::fflush(log_file) == 0;
}

LRESULT CALLBACK window_proc(HWND hwnd, UINT message, WPARAM wparam, LPARAM lparam) {
    switch (message) {
    case WM_CLOSE:
        DestroyWindow(hwnd);
        return 0;
    case WM_DESTROY:
        PostQuitMessage(0);
        return 0;
    case WM_GETMINMAXINFO: {
        auto *info = reinterpret_cast<MINMAXINFO *>(lparam);
        if (g_window_width > 0) {
            info->ptMaxTrackSize.x = std::max<LONG>(info->ptMaxTrackSize.x, g_window_width);
        }
        if (g_window_height > 0) {
            info->ptMaxTrackSize.y = std::max<LONG>(info->ptMaxTrackSize.y, g_window_height);
        }
        return 0;
    }
    case WM_ERASEBKGND:
        return 1;
    case WM_PAINT: {
        PAINTSTRUCT paint{};
        BeginPaint(hwnd, &paint);
        EndPaint(hwnd, &paint);
        return 0;
    }
    default:
        return DefWindowProcW(hwnd, message, wparam, lparam);
    }
}

void draw_rect(float x, float y, float width, float height,
               float red, float green, float blue) {
    glColor3f(red, green, blue);
    glBegin(GL_QUADS);
    glVertex2f(x, y);
    glVertex2f(x + width, y);
    glVertex2f(x + width, y + height);
    glVertex2f(x, y + height);
    glEnd();
}

void draw_scene(int width, int height, bool pale, double active_seconds) {
    if (width <= 0 || height <= 0) return;

    glViewport(0, 0, width, height);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    // Top-left origin: y grows downward, matching the intended orientation.
    glOrtho(0.0, static_cast<GLdouble>(width),
            static_cast<GLdouble>(height), 0.0, -1.0, 1.0);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    glDisable(GL_DEPTH_TEST);
    glDisable(GL_BLEND);
    glDisable(GL_CULL_FACE);
    glDisable(GL_DITHER);
    glDisable(GL_LIGHTING);
    glDisable(GL_TEXTURE_2D);
    glDisable(GL_SCISSOR_TEST);
    glShadeModel(GL_FLAT);

    if (pale) {
        glClearColor(0.86f, 0.88f, 0.91f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        return;
    }

    glClearColor(0.055f, 0.065f, 0.09f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);

    // Known corner colors for orientation (top/bottom) and channel checks:
    // top-left red, top-right green, bottom-left blue, bottom-right yellow.
    const float corner_size = 64.0f;
    const float corner_inset = 0.0f;
    draw_rect(corner_inset, corner_inset, corner_size, corner_size,
              1.0f, 0.0f, 0.0f);
    draw_rect(static_cast<float>(width) - corner_inset - corner_size,
              corner_inset, corner_size, corner_size,
              0.0f, 1.0f, 0.0f);
    draw_rect(corner_inset,
              static_cast<float>(height) - corner_inset - corner_size,
              corner_size, corner_size,
              0.0f, 0.0f, 1.0f);
    draw_rect(static_cast<float>(width) - corner_inset - corner_size,
              static_cast<float>(height) - corner_inset - corner_size,
              corner_size, corner_size,
              1.0f, 1.0f, 0.0f);

    // One solid-color rectangle moving smoothly inside the area clear of corners.
    const float fw = static_cast<float>(width);
    const float fh = static_cast<float>(height);
    const float margin_x = std::min(96.0f, fw * 0.25f);
    const float margin_y = std::min(96.0f, fh * 0.25f);
    const float rect_width = std::min(140.0f, std::max(1.0f, fw - 2.0f * margin_x));
    const float rect_height = std::min(90.0f, std::max(1.0f, fh - 2.0f * margin_y));
    const float span_x = std::max(0.0f, fw - 2.0f * margin_x - rect_width);
    const float span_y = std::max(0.0f, fh - 2.0f * margin_y - rect_height);

    const float nx = 0.5f - 0.5f * static_cast<float>(
        std::cos(active_seconds * (2.0 * kPi / 3.0)));
    const float ny = 0.5f - 0.5f * static_cast<float>(
        std::cos(active_seconds * (2.0 * kPi / 2.0)));
    const float x = margin_x + span_x * nx;
    const float y = margin_y + span_y * ny;
    draw_rect(x, y, rect_width, rect_height, 1.0f, 0.38f, 0.04f);
}

// Paces frame starts to at most 60 Hz. Uses a high-resolution waitable timer
// when available and falls back to sleep_until on older Windows versions.
class FramePacer {
public:
    FramePacer() : next_(Clock::now()) {
        timer_ = CreateWaitableTimerExW(
            nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
    }

    ~FramePacer() {
        if (timer_) CloseHandle(timer_);
    }

    FramePacer(const FramePacer &) = delete;
    FramePacer &operator=(const FramePacer &) = delete;

    Clock::time_point wait_next() {
        for (;;) {
            const auto now = Clock::now();
            if (now >= next_) {
                next_ = now + kFramePeriod;
                return now;
            }
            wait_until(next_);
        }
    }

private:
    void wait_until(Clock::time_point deadline) {
        const auto remaining = deadline - Clock::now();
        if (remaining <= Clock::duration::zero()) return;

        if (timer_) {
            const auto nanoseconds =
                std::chrono::duration_cast<std::chrono::nanoseconds>(remaining).count();
            const auto ticks = (nanoseconds + 99) / 100;
            LARGE_INTEGER due{};
            due.QuadPart = -static_cast<LONGLONG>(ticks > 0 ? ticks : 1);
            if (SetWaitableTimer(timer_, &due, 0, nullptr, nullptr, FALSE)) {
                if (WaitForSingleObject(timer_, INFINITE) == WAIT_OBJECT_0) {
                    return;
                }
            }
        }
        std::this_thread::sleep_until(deadline);
    }

    HANDLE timer_ = nullptr;
    Clock::time_point next_;
};

} // namespace

int WINAPI wWinMain(HINSTANCE, HINSTANCE, PWSTR args, int) {
    SetProcessDPIAware();
    const auto wide = wcsstr(args, L"--wide");
    int target_width = 854, target_height = 480;
    if (wide) {
        if (wide[6] == L'=' && (swscanf_s(wide + 7, L"%4dx%4d", &target_width, &target_height) != 2 ||
            target_width < 854 || target_width > 2400 || target_height < 480 || target_height > 1350))
            return 2;
        kClientWidth = 3441;
        kClientHeight = 1358;
    }
    const bool hidden = wcsstr(args, L"--hidden") != nullptr;
    // The V10 wide test must present a normal titled, non-maximized window so
    // the real startup resize accepts it; --hidden --wide keeps it unshown.
    const DWORD window_style =
        hidden && !wide ? WS_POPUP : WS_OVERLAPPEDWINDOW;
    const Timeline timeline = make_timeline(wide != nullptr);

    FILE *log_file = open_new_log();
    if (!log_file) {
        std::fprintf(stderr,
                     "iv-smoke: cannot create a new log.txt; existing logs are never overwritten\n");
        return 1;
    }

    int exit_code = 1;
    bool keep_log = false;
    bool class_registered = false;
    HINSTANCE instance = GetModuleHandleW(nullptr);
    HWND hwnd = nullptr;
    HDC hdc = nullptr;
    HGLRC glrc = nullptr;

    WNDCLASSEXW wc{};
    RECT rect{0, 0, kClientWidth, kClientHeight};
    int window_width = 0;
    int window_height = 0;
    int window_x = 0;
    int window_y = 0;
    PIXELFORMATDESCRIPTOR pfd{};
    int pixel_format = 0;

    wc.cbSize = sizeof(wc);
    wc.style = CS_OWNDC;
    wc.lpfnWndProc = window_proc;
    wc.hInstance = instance;
    wc.hIcon = LoadIconW(nullptr, MAKEINTRESOURCEW(32512));      // IDI_APPLICATION
    wc.hCursor = LoadCursorW(nullptr, MAKEINTRESOURCEW(32512));  // IDC_ARROW
    wc.hbrBackground = nullptr;
    wc.lpszClassName = kWindowClass;
    wc.hIconSm = wc.hIcon;

    if (!RegisterClassExW(&wc)) goto cleanup;
    class_registered = true;

    AdjustWindowRectEx(&rect, window_style, FALSE, 0);
    window_width = rect.right - rect.left;
    window_height = rect.bottom - rect.top;
    window_x = std::max(0, (GetSystemMetrics(SM_CXSCREEN) - window_width) / 2);
    window_y = std::max(0, (GetSystemMetrics(SM_CYSCREEN) - window_height) / 2);
    g_window_width = window_width;
    g_window_height = window_height;

    hwnd = CreateWindowExW(
        0, kWindowClass, kWindowTitle, window_style,
        window_x, window_y, window_width, window_height,
        nullptr, nullptr, instance, nullptr);
    if (!hwnd) goto cleanup;
    if (!SetPropW(hwnd, L"IV_SMOKE_GAME", &game_slot)) goto cleanup;

    {
        RECT created_client{};
        GetClientRect(hwnd, &created_client);
        if (created_client.right - created_client.left != kClientWidth ||
            created_client.bottom - created_client.top != kClientHeight) {
            std::fprintf(stderr,
                         "iv-smoke: client size %ldx%ld, expected %dx%d\n",
                         static_cast<long>(created_client.right - created_client.left),
                         static_cast<long>(created_client.bottom - created_client.top),
                         kClientWidth, kClientHeight);
            goto cleanup;
        }
    }

    hdc = GetDC(hwnd);
    if (!hdc) goto cleanup;

    pfd.nSize = sizeof(pfd);
    pfd.nVersion = 1;
    pfd.dwFlags = PFD_DRAW_TO_WINDOW | PFD_SUPPORT_OPENGL | PFD_DOUBLEBUFFER;
    pfd.iPixelType = PFD_TYPE_RGBA;
    pfd.cColorBits = 32;
    pfd.cDepthBits = 24;
    pfd.cStencilBits = 8;
    pfd.iLayerType = PFD_MAIN_PLANE;

    pixel_format = ChoosePixelFormat(hdc, &pfd);
    if (!pixel_format) goto cleanup;
    if (!SetPixelFormat(hdc, pixel_format, &pfd)) goto cleanup;

    glrc = wglCreateContext(hdc);
    if (!glrc) goto cleanup;
    if (!wglMakeCurrent(hdc, glrc)) goto cleanup;

    // From here on, log.txt is a completed test artifact and is kept on exit.
    keep_log = true;

    // Show and request foreground exactly once. No topmost or recurring focus
    // calls are made, so later focus changes by the user are respected.
    if (hidden) {
        SetPropW(hwnd, L"IV_SYNTHETIC_HIDDEN", reinterpret_cast<HANDLE>(1));
    } else {
        ShowWindow(hwnd, SW_SHOW);
        UpdateWindow(hwnd);
        SetForegroundWindow(hwnd);
        SetFocus(hwnd);
    }

    exit_code = 0;
    {
        FramePacer pacer;
        const auto timeline_start = Clock::now();
        Phase phase = Phase::Warmup;
        unsigned long seq = 0;
        unsigned long game_frame = 0;
        bool observed_recording = false;
        bool observed_disabled = false;
        bool hidden_stole_focus = false;
        enum class Resize { Startup, Recording, Invalid, Restoring, Recovered };
        Resize step = Resize::Startup;
        enum class Console { Before, Opening, Open, Transition, Closing, Invalid, Missing, After, Done };
        Console stage = Console::Before;

        auto pump_messages = [&]() -> bool {
            MSG msg{};
            while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
                if (msg.message == WM_QUIT) return false;
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
            return true;
        };

        while (pump_messages()) {
            const auto frame_start = pacer.wait_next();
            if (!pump_messages()) break;

            const double elapsed =
                std::chrono::duration<double>(frame_start - timeline_start).count();
            const Phase due = phase_at(timeline, elapsed);

            if (due != phase) {
                if (phase == Phase::Game1 || phase == Phase::Game2) {
                    ++seq;
                    if (!write_end(log_file, seq)) {
                        exit_code = 1;
                        break;
                    }
                }
                phase = due;
                if (phase == Phase::Game2) game_frame = 0xc000;
                if (phase == Phase::Game1 || phase == Phase::Game2) {
                    ++seq;
                    if (!write_start(log_file, seq)) {
                        exit_code = 1;
                        break;
                    }
                }
            }
            if (phase == Phase::Done) break;

            if (phase == Phase::Game1 || phase == Phase::Game2) {
                ++seq;
                ++game_frame;
                if (!write_frame(log_file, seq, game_frame)) {
                    exit_code = 1;
                    break;
                }
            }

            RECT client{};
            GetClientRect(hwnd, &client);
            const int client_width = client.right - client.left;
            const int client_height = client.bottom - client.top;

            draw_scene(client_width, client_height,
                       phase == Phase::Warmup, elapsed - timeline.game1_start);
            if (phase == Phase::Game1 || phase == Phase::Game2) {
                // Independently recover the observer number from the picture.
                for (unsigned bit = 0; bit < 16; ++bit) {
                    const float v = (game_frame >> bit) & 1 ? 1.0f : 0.0f;
                    draw_rect(100.0f + bit * 16.0f, 64, 16, 16, v, v, v);
                }
            }
            SwapBuffers(hdc);
            HWND badge = static_cast<HWND>(GetPropW(hwnd, L"IV_HUD_PANEL"));
            const unsigned prop_word = property(hwnd, L"IV_HUD_WORD");
            if (hidden) {
                if (badge && prop_word == 9 && phase == Phase::Warmup) observed_disabled = true;
                if (badge && (prop_word & 255) == 1 && (prop_word >> 8) > 0) {
                    RECT bounds{};
                    const auto flags = GetWindowLongW(badge, GWL_EXSTYLE);
                    const auto required = WS_EX_LAYERED | WS_EX_NOACTIVATE | WS_EX_TRANSPARENT;
                    if ((flags & required) != required || GetWindow(badge, GW_OWNER) != hwnd ||
                        IsWindowVisible(badge) || !GetWindowRect(badge, &bounds) ||
                        bounds.right - bounds.left < 32 || bounds.right - bounds.left > 256 ||
                        bounds.bottom - bounds.top < 10 || bounds.bottom - bounds.top > 48) {
                        exit_code = 3;
                        break;
                    }
                    observed_recording = true;
                }
                if (IsWindowVisible(hwnd) || GetForegroundWindow() == hwnd) {
                    hidden_stole_focus = true;
                }
            }
            const auto status = property(hwnd, L"IV_SMOKE_STATUS");
            const auto hz = property(hwnd, L"IV_SMOKE_HZ");
            const unsigned low = prop_word & 255;
            const bool recording = badge && (low == 1 || low == 8) &&
                (prop_word >> 8) > 0 && status == 1 && hz > 0;
            if (phase == Phase::Game2) {
                // Keep drawing and emitting valid observations throughout.
                // Check the first affected swap even before Python can request 0 Hz.
                if (stage >= Console::Opening && stage <= Console::Missing) {
                    const unsigned expected = stage <= Console::Closing ? 8 : 9;
                    if (status != expected || property(hwnd, L"IV_SMOKE_SUBMITTED") != 0) {
                        exit_code = 20 + static_cast<int>(stage);
                        break;
                    }
                }
                switch (stage) {
                case Console::Before:
                    if (recording && game_frame >= 0xc020) {
                        game_frame = 0xd000;
                        game.console = 1;
                        stage = Console::Opening;
                    }
                    break;
                case Console::Opening:
                    game.console = 2;
                    stage = Console::Open;
                    break;
                case Console::Open:
                    if (badge && low == 14 && hz == 0) {
                        game.console = 3;
                        stage = Console::Transition;
                    }
                    break;
                case Console::Transition:
                    game.console = 4;
                    stage = Console::Closing;
                    break;
                case Console::Closing:
                    game.console = 5; // Unexpected enum must not resume capture.
                    stage = Console::Invalid;
                    break;
                case Console::Invalid:
                    if (badge && low == 15 && hz == 0) {
                        game_slot = nullptr;
                        stage = Console::Missing;
                    }
                    break;
                case Console::Missing:
                    game.console = 0;
                    game_slot = &game;
                    game_frame = 0xe000;
                    stage = Console::After;
                    break;
                case Console::After:
                    if (recording) stage = Console::Done;
                    break;
                case Console::Done: break;
                }
            }
            if (wide && step != Resize::Recovered) {
                const bool target = client_width == target_width && client_height == target_height;
                if (step == Resize::Startup) {
                    if (target) step = Resize::Recording;
                    else if (client_width != kClientWidth || client_height != kClientHeight) {
                        exit_code = 6;
                        break;
                    }
                }
                if (phase != Phase::Game1) continue;
                // Mark each phase in the high two bits of both the log and the
                // pixel ID. Archive checks need no timing or directory ordering.
                if (step == Resize::Recording && target && recording) {
                    if (!resize_client(hwnd, 1024, 768)) { exit_code = 7; break; }
                    game_frame = 0x4000;
                    step = Resize::Invalid;
                } else if (step == Resize::Invalid && client_width == 1024 && client_height == 768 &&
                           badge && low == 13 && status == 7 && hz == 0) {
                    if (!resize_client(hwnd, target_width, target_height)) { exit_code = 8; break; }
                    game_frame = 0x8000;
                    step = Resize::Restoring;
                } else if (step == Resize::Restoring && target && recording) {
                    step = Resize::Recovered;
                }
            }
        }
        if (wide && !exit_code && step != Resize::Recovered)
            exit_code = 10 + static_cast<int>(step);
        if (!exit_code && stage != Console::Done)
            exit_code = 30 + static_cast<int>(stage);
        if (hidden && !observed_recording && !exit_code) exit_code = 4;
        if (hidden && !observed_disabled && !exit_code) exit_code = 5;
        if (hidden && hidden_stole_focus && !exit_code) exit_code = 15;
        if (hidden && hidden_stole_focus && exit_code == 15) {
            std::fprintf(stderr, "iv-smoke: hidden window became visible or foreground\n");
        }
    }

cleanup:
    if (glrc) {
        wglMakeCurrent(nullptr, nullptr);
        wglDeleteContext(glrc);
    }
    if (hdc && hwnd) ReleaseDC(hwnd, hdc);
    if (hwnd) DestroyWindow(hwnd);
    if (class_registered) UnregisterClassW(kWindowClass, instance);
    if (log_file) {
        std::fflush(log_file);
        std::fclose(log_file);
    }
    if (!keep_log) DeleteFileW(L"log.txt");
    return exit_code;
}
