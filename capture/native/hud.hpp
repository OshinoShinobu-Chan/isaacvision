#pragma once

// An owned Windows surface, never an OpenGL draw or a read/modify/write of
// game pixels. Even a retained or partially redrawn back buffer stays clean.
namespace ivhud {
enum : unsigned { waiting, recording, review, paused, stalled, storage, error, stopped, slow,
                  mod_disabled, mods_off, mod_silent, mod_missing, aspect, console, console_error };

struct Badge {
    HWND panel = nullptr;
    DWORD last = 0;
    unsigned previous = ~0u;
    int scale = 0;
    POINT position{};
    SIZE size{};
    SIZE aspect_client{};

    void close() {
        if (panel && IsWindow(panel)) DestroyWindow(panel);
        *this = {};
    }

    bool paint(unsigned word, int font_size, const RECT &client) {
        const unsigned state = word & 255, hz = (word >> 8) & 255;
        constexpr COLORREF orange = RGB(255, 176, 38), red = RGB(255, 78, 85);
        COLORREF color = red;
        wchar_t rate[48]{};
        const wchar_t *label = L"采集异常";
        switch (state) {
        case waiting: label = L"等待单人局"; color = RGB(198, 220, 237); break;
        case slow:
        case recording:
            swprintf_s(rate, L"%s  %u Hz", state == slow ? L"采集偏慢" : L"采集中", hz);
            label = hz ? rate : L"采集中";
            color = state == slow ? orange : RGB(79, 243, 163);
            break;
        case review: label = L"暂停 · 请在助手确认"; color = orange; break;
        case paused: label = L"采集暂停"; color = orange; break;
        case console: label = L"采集暂停 · 控制台已打开"; color = orange; break;
        case console_error: label = L"采集暂停 · 无法确认控制台状态"; break;
        case stalled: label = L"未收到有效帧"; break;
        case storage: label = L"采集空间不足"; break;
        case stopped: label = L"采集已停止"; break;
        case mod_disabled: label = L"观察 Mod 已禁用"; break;
        case mods_off: label = L"请开启 Mods"; break;
        case mod_silent: label = L"未收到 Mod 数据"; break;
        case mod_missing: label = L"请修复观察 Mod"; break;
        case aspect:
            label = L"采集暂停 · 请调至 16:9";
            if (client.right >= 400) {
                swprintf_s(rate, L"采集暂停 · %ld×%ld 请调至 16:9", client.right, client.bottom);
                label = rate;
            }
            color = orange;
            break;
        }
        HDC dc = CreateCompatibleDC(nullptr);
        if (!dc) return false;
        HFONT font = CreateFontW(-font_size, 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE, FALSE,
                                DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                                ANTIALIASED_QUALITY, DEFAULT_PITCH, L"Microsoft YaHei UI");
        if (!font) { DeleteDC(dc); return false; }
        HGDIOBJ old_font = SelectObject(dc, font);
        SIZE text{};
        const int len = static_cast<int>(wcslen(label)), pad = font_size / 2;
        GetTextExtentPoint32W(dc, label, len, &text);
        SIZE extent{text.cx + 4 * pad, text.cy + pad};
        BITMAPINFO info{};
        info.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
        info.bmiHeader.biWidth = extent.cx;
        info.bmiHeader.biHeight = -extent.cy;
        info.bmiHeader.biPlanes = 1;
        info.bmiHeader.biBitCount = 32;
        void *bits = nullptr;
        HBITMAP image = CreateDIBSection(dc, &info, DIB_RGB_COLORS, &bits, nullptr, 0);
        bool ok = false;
        if (image) {
            HGDIOBJ old_image = SelectObject(dc, image);
            RECT rect{0, 0, extent.cx, extent.cy};
            SetDCBrushColor(dc, RGB(14, 20, 29));
            FillRect(dc, &rect, static_cast<HBRUSH>(GetStockObject(DC_BRUSH)));
            const int y = (extent.cy - pad) / 2;
            RECT mark{pad, y, 2 * pad, y + pad};
            SetDCBrushColor(dc, color);
            FillRect(dc, &mark, static_cast<HBRUSH>(GetStockObject(DC_BRUSH)));
            SetBkMode(dc, TRANSPARENT);
            SetTextColor(dc, color);
            TextOutW(dc, 3 * pad, pad / 2, label, len);
            POINT origin{};
            BLENDFUNCTION blend{AC_SRC_OVER, 0, 236, 0};
            ok = UpdateLayeredWindow(panel, nullptr, nullptr, &extent, dc, &origin, 0, &blend, ULW_ALPHA) != FALSE;
            if (ok) size = extent;
            SelectObject(dc, old_image);
            DeleteObject(image);
        }
        SelectObject(dc, old_font);
        DeleteObject(font);
        DeleteDC(dc);
        return ok;
    }

    void update(HWND game, bool foreground, unsigned word) {
        if (!foreground) {
            if (panel && IsWindowVisible(panel)) ShowWindow(panel, SW_HIDE);
            return;
        }
        const DWORD now = GetTickCount();
        // Do not let the rate-label throttle hide a short console interruption.
        const bool console_changed = word != previous &&
            (word == console || word == console_error || previous == console || previous == console_error);
        if (!console_changed && now - last < 100) return;
        last = now;
        RECT client{};
        POINT point{};
        if (!GetClientRect(game, &client) || !ClientToScreen(game, &point) ||
            client.right < 220 || client.bottom < 100) {
            if (panel) ShowWindow(panel, SW_HIDE);
            return;
        }
        if (!panel) {
            // Standard class: no callback into unloaded add-on code. An owned
            // popup follows its owner in the Z order, without global topmost.
            panel = CreateWindowExW(WS_EX_LAYERED | WS_EX_TOOLWINDOW | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE,
                                    L"STATIC", nullptr, WS_POPUP, 0, 0, 0, 0,
                                    game, nullptr, GetModuleHandleW(nullptr), nullptr);
            if (!panel) return;
        }
        const int font_size = std::clamp<int>(client.bottom / 64, 13, 22);
        const bool resized = word == aspect &&
            (aspect_client.cx != client.right || aspect_client.cy != client.bottom);
        if (previous != word || scale != font_size || resized) {
            if (!paint(word, font_size, client)) {
                ShowWindow(panel, SW_HIDE);
                return;
            }
            previous = word;
            scale = font_size;
            aspect_client = {client.right, client.bottom};
        }
        point.x += (client.right - size.cx) / 2;
        point.y += font_size / 3;
        bool show = IsWindowVisible(game) != FALSE;
#ifdef IV_SMOKE
        SetPropW(game, L"IV_HUD_PANEL", panel);
        SetPropW(game, L"IV_HUD_WORD", reinterpret_cast<HANDLE>(word + 1));
        if (GetPropW(game, L"IV_SYNTHETIC_HIDDEN")) {
            // Exercise real GDI composition without making the test visible.
            show = false;
        }
#endif
        if (point.x != position.x || point.y != position.y || (show && !IsWindowVisible(panel))) {
            SetWindowPos(panel, nullptr, point.x, point.y, 0, 0,
                         SWP_NOACTIVATE | SWP_NOSIZE | SWP_NOZORDER | (show ? SWP_SHOWWINDOW : 0));
            position = point;
        }
    }
};
} // namespace ivhud
