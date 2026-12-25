"""Windows setup UI. Installation and file checks live outside the Tk event loop."""

from __future__ import annotations

import os
from pathlib import Path
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import webbrowser

from . import CAPTURE_VERSION, consent, reinstall, setup
from .aspect import WINDOW_SIZES
from .bridge import overlay_names
from .discovery import find_game
from .installation import read_binding
from .paths import data_root, prepare_data


_WINDOW_CHOICES = {
    ("保持当前窗口" if size is None else f"{size[0]}×{size[1]}"): key
    for key, size in WINDOW_SIZES.items()
}


class Wizard:
    """Manage installation, launch and live consent from a single Tk window.

    Notes:
        Only the Tk thread touches widgets. The background installer completes
        before the UI can launch Steam or permit another installation.

    Attributes:
        bundle (Path): Absolute directory of the running assistant.
        root (Path): Local data directory belonging to this copy.
        window (tk.Tk): Main window, owned by the caller until closed.
        game_var (tk.StringVar): Selected game directory, empty if unknown.
        codec_var (tk.StringVar): Selected codec, ``hevc`` or ``lossless``.
        codec_buttons (dict[str, ttk.Radiobutton]): Visible choices keyed by codec.
        codec_hint (tk.StringVar): Save progress or instructions for the next launch.
        window_size_combo (ttk.Combobox): Read-only client size selector. Defaults
            to keeping the current size; changes are saved on launch.
        agree (tk.BooleanVar): Explicit first-install consent.
        notice (tk.StringVar): Current installation or recording status.
        risk_text (tk.StringVar): Warning for the displayed overlay request.
        heading (ttk.Label): Application name and version.
        risk_panel (tk.Frame): Visible only for an outstanding request.
        confirm_button (tk.Button): Approves the displayed request only.
        divider (ttk.Separator): Insertion point for the warning panel.
        install_options (ttk.Frame): First-install controls.
        reshade_site_button (ttk.Button | None): Download link if setup is missing.
        buttons (ttk.Frame): Action row.
        launch_button (ttk.Button): Launch without changing the installation.
        install_button (ttk.Button): Begin installation or confirmed replacement.
        update_button (ttk.Button): Update a recognized old add-on.
        uninstall_button (ttk.Button): Confirm removal of this installation.
    """

    def __init__(self, bundle: Path, *, inspect_installation: bool = True):
        self.bundle = bundle.resolve()
        self.root = self.bundle / "data"
        self._busy = self._installed = self._live = False
        self._binding: dict | None = None
        self._displayed = self._sent = self._pressed = None
        self.window = tk.Tk()
        self.window.title(f"IsaacVision V{CAPTURE_VERSION} · 单人试采")
        self.window.minsize(660, 500)
        try:
            import tkinter.font as tkfont
            font = tkfont.nametofont("TkDefaultFont", root=self.window)
            font.configure(family="Microsoft YaHei UI", size=10)
            self.window.option_add("*Font", font)
        except tk.TclError:
            pass
        self.game_var = tk.StringVar(self.window, value=str(find_game() or "") if inspect_installation else "")
        self.codec_var = tk.StringVar(self.window, value="hevc")
        self.codec_hint = tk.StringVar(self.window)
        self.agree = tk.BooleanVar(self.window, value=False)
        self.notice = tk.StringVar(self.window)
        self.risk_text = tk.StringVar(self.window)
        self._build()
        if inspect_installation:
            self._refresh(load_window_size=True)
        else:
            self.install_options.pack(fill="x", before=self.buttons)

    def _selected_window_size(self) -> str | None:
        return _WINDOW_CHOICES.get(self.window_size_combo.get())

    def _refresh(self, *, load_window_size: bool = False) -> None:
        if self._busy:
            return
        self.install_button.state(["!disabled"])
        self.window_size_combo.state(["!disabled"])
        for button in self.codec_buttons.values():
            button.state(["!disabled"])
        self.update_button.pack_forget()
        self._installed = False
        self.risk_panel.pack_forget()
        self._displayed = None
        try:
            config = setup.installation(self.bundle)
        except RuntimeError as exc:
            self._binding = None
            self.codec_hint.set("首次安装时保存所选格式。")
            self.launch_button.state(["disabled"])
            self.install_options.pack(fill="x", before=self.buttons)
            self.notice.set(str(exc) if (setup.ROOT / "worker.txt").exists() else
                            "当前未启用  ·  首次使用请点击「安装并启动」。可直接回看本目录中的数据。")
            return
        self.install_options.pack_forget()
        self._binding = config
        self.game_var.set(config["game_dir"])
        self.codec_var.set(config["codec"])
        if load_window_size:
            self.window_size_combo.current(tuple(_WINDOW_CHOICES.values()).index(config.get("window_size", "keep")))
        self.codec_hint.set("退出游戏后点选即可自动保存，下次启动游戏生效。")
        try:
            update = setup.needs_update(Path(config["game_dir"]))
        except OSError:
            update = False
        if update:
            self.launch_button.state(["disabled"])
            self.update_button.pack(anchor="w", before=self.buttons)
            self.notice.set("旧版采集插件缺少控制台检测。请点击「更新采集插件」，无需重装。")
            return
        self.launch_button.state(["!disabled"])
        self._installed = True
        codec = "HEVC 有损" if config["codec"] == "hevc" else "无损"
        mode = " · 复用已有 ReShade" if config.get("reshade_mode") == "reuse" else ""
        self._summary = f"已启用 · {codec}{mode} · 日常使用点「只启动」；「安装并启动」会提示重装。\n"
        self.notice.set(self._summary + self._status())
        self._sync_status()

    def _sync_status(self) -> None:
        if self._busy or not self._installed:
            return
        try:
            root = data_root(self.bundle)
            status = consent.read_status(root)
            prompt = consent.current(root, status)
        except (OSError, ValueError):
            status, prompt = {}, None
        if prompt != self._displayed:
            self._displayed = prompt
            self.risk_panel.pack_forget()
            if prompt:
                names = "、".join(overlay_names(prompt[1]))
                self.risk_text.set(f"采集已暂停  ·  检测到 {names} 叠加层组件\n"
                                   "录入风险：通知和弹窗可能出现在录像中。仅授权本次游戏的上述组件。")
                self.confirm_button.configure(command=lambda: self._confirm_risk(prompt))
                self.risk_panel.pack(fill="x", before=self.divider, pady=(0, 12))
        if prompt:
            self._live = True
            self.confirm_button.configure(state="disabled" if prompt == self._sent else "normal")
            message = "确认已发送，等待采集程序响应。" if prompt == self._sent else "请核对下方风险提示。暂不确认时将保持暂停。"
            self.notice.set(self._summary + (status.get("mod_warning") or message))
        elif status.get("native") or self._live or status.get("status") == "error":
            self._live = bool(status.get("native"))
            if status.get("overlay_token"):
                self.notice.set(self._summary + "等待采集程序更新状态，旧确认已失效。")
            elif status:
                self.notice.set(self._summary + self._status(status))

    def _confirm_risk(self, prompt: tuple[str, int]) -> None:
        if prompt != self._displayed or self._busy or self._pressed not in (None, prompt):
            return
        self.confirm_button.configure(state="disabled")
        try:
            if consent.confirm(data_root(self.bundle), prompt):
                self._sent = prompt
        except (OSError, ValueError):
            pass
        self._sync_status()

    def watch_status(self) -> None:
        self._sync_status()
        self.window.after(500, self.watch_status)

    def _risk_press(self, event) -> None:
        self._pressed = self._displayed

    def _risk_release(self, event) -> None:
        self.window.after_idle(setattr, self, "_pressed", None)

    def _status(self, status: dict | None = None) -> str:
        try:
            if status is None:
                status = consent.read_status(data_root(self.bundle))
            text = status["status"]
            if "右键托盘" in text or "右键托盘" in str(status.get("detail", "")):
                return "上次因疑似叠加层暂停。下次启动时，请在本窗口确认风险。"
            if text == "error":
                return "上次采集出错：" + status.get("detail", "请查看 status.json")[:130]
            if text in {"game_exit", "user_stop"}:
                last = status.get("last_segment", {})
                if status.get("detail"):
                    return "已结束  ·  " + status["detail"][:120]
                frames = last.get("sealed_frames", last.get("frames", 0))
                if frames == 0:
                    if last.get("native_session", {}).get("status") == 2:
                        return "上次因疑似叠加层暂停。下次启动时，请在本窗口确认风险。"
                    return "未保存画面。请确认已启用 IsaacVision Observer，并检查游戏日志中的 IVOBS1 记录。"
                return (f"上次采集已结束  ·  末段 {frames} 帧  ·  "
                        f"{last.get('sample_hz', 0)} Hz  ·  {last.get('bytes', 0) / 1e6:.1f} MB")
            return "最近状态：" + text
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return "进入游戏后可在画面顶部查看采集状态。"

    def _build(self) -> None:
        frame = ttk.Frame(self.window, padding=20)
        frame.pack(fill="both", expand=True)
        self.heading = ttk.Label(frame, text=f"IsaacVision V{CAPTURE_VERSION}   /   单人试采",
                                 font=("Microsoft YaHei UI", 16, "bold"))
        self.heading.pack(anchor="w")
        ttk.Label(frame, textvariable=self.notice, wraplength=660, foreground="#145c65").pack(anchor="w", pady=(6, 12))
        self.risk_panel = tk.Frame(frame, bg="#fff1dd", highlightbackground="#e47831", highlightthickness=1)
        tk.Label(self.risk_panel, textvariable=self.risk_text, bg="#fff1dd", fg="#972c0c",
                 justify="left", wraplength=450).pack(side="left", padx=10, pady=10)
        self.confirm_button = tk.Button(self.risk_panel, text="确认风险并继续采集",
                                        bg="#b1360c", fg="white", activebackground="#8f2908",
                                        activeforeground="white", relief="flat", padx=12, pady=7)
        self.confirm_button.bind("<ButtonPress-1>", self._risk_press)
        self.confirm_button.bind("<ButtonRelease-1>", self._risk_release)
        self.confirm_button.pack(side="right", padx=10, pady=8)
        self.divider = ttk.Separator(frame)
        self.divider.pack(fill="x")
        formats = ttk.Frame(frame)
        formats.pack(fill="x", pady=(12, 4))
        ttk.Label(formats, text="采集格式：").pack(side="left")
        self.codec_buttons = {}
        for codec, label in (("hevc", "HEVC 有损（推荐，需 NVIDIA）"), ("lossless", "无损（占用较大）")):
            button = ttk.Radiobutton(formats, text=label, variable=self.codec_var,
                                     value=codec, command=self._select_codec)
            button.pack(side="left", padx=(0, 12))
            self.codec_buttons[codec] = button
        ttk.Label(frame, textvariable=self.codec_hint, foreground="#145c65").pack(anchor="w")
        sizes = ttk.Frame(frame)
        sizes.pack(fill="x", pady=(8, 0))
        ttk.Label(sizes, text="窗口尺寸：").pack(side="left")
        self.window_size_combo = ttk.Combobox(sizes, values=tuple(_WINDOW_CHOICES),
                                             state="readonly", width=16)
        self.window_size_combo.current(0)
        self.window_size_combo.pack(side="left", padx=(0, 8))
        ttk.Label(sizes, text="偏离 16:9 时暂停采集，恢复比例后自动继续。").pack(side="left")
        ttk.Label(frame, text="点启动时保存。每次启动只调整一次普通窗口，从 Steam 启动也生效。",
                  foreground="#145c65").pack(anchor="w", pady=(2, 0))
        text = (
            "插件只读游戏内的控制台开关状态。打开控制台时暂停采集，完全收起后自动继续。\n"
            "请启用 IsaacVision Observer，其他 Mod 无需卸载。关闭叠加层和滤镜。"
            "发现叠加层组件时会暂停采集，请在本窗口确认风险后继续。"
            "启动时可能短暂显示 ReShade 提示。工具不改存档，不要求全成就；启用 Mod 可能影响成就。\n\n"
            "仅在本机保存游戏画面（含文字）、绘制摘要、观察 Mod 的日志字段和技术统计。"
            "不录桌面、音频或按键，不上传。每局最多约 20 GB，仅用于试采检查。"
            "托盘可暂停或停止录制；观察 Mod 仍会写游戏日志，彻底停用请卸载。"
        )
        ttk.Label(frame, text=text, wraplength=660, justify="left").pack(anchor="w", pady=(10, 14))
        ttk.Label(frame, text=f"数据目录：{self.root}", wraplength=660).pack(anchor="w", pady=(0, 8))
        ttk.Label(frame, text="ReShade 完整加载项版仅适用于单人游戏。用于多人游戏可能导致封禁。",
                  foreground="#943e0b", wraplength=660).pack(anchor="w", pady=(0, 10))
        self.install_options = ttk.Frame(frame)
        row = ttk.Frame(self.install_options)
        row.pack(fill="x", pady=(0, 8))
        ttk.Label(row, text="游戏目录：").pack(side="left")
        ttk.Entry(row, textvariable=self.game_var, width=48).pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="手选…", command=self._choose).pack(side="left", padx=5)
        ttk.Button(row, text="自动查找", command=lambda: self.game_var.set(str(find_game() or ""))).pack(side="left")
        self.reshade_site_button = None
        if self._local_installer_missing():
            missing = ttk.Frame(self.install_options)
            missing.pack(fill="x", pady=(0, 8))
            ttk.Label(missing, text="「安装并启动」会检测已有 ReShade 和采集组件。重装前会单独确认。"
                      "未安装时请从官网下载 ReShade 6.9.1 with full add-on support，按提示选择 EXE。",
                      foreground="#943e0b", wraplength=480, justify="left").pack(side="left", fill="x", expand=True)
            self.reshade_site_button = ttk.Button(missing, text="打开 ReShade 官网", command=self._open_reshade_site)
            self.reshade_site_button.pack(side="left", padx=(8, 0))
        ttk.Checkbutton(self.install_options, text="我了解风险，同意安装本地采集组件并仅在单人模式试采。",
                        variable=self.agree).pack(anchor="w")
        self.update_button = ttk.Button(frame, text="更新采集插件", command=self._update)
        buttons = self.buttons = ttk.Frame(frame)
        buttons.pack(fill="x", pady=(16, 0))
        self.launch_button = ttk.Button(buttons, text="只启动", command=self._launch)
        self.launch_button.pack(side="left")
        self.install_button = ttk.Button(buttons, text="安装并启动", command=self._install)
        self.install_button.pack(side="left", padx=(8, 0))
        self.uninstall_button = ttk.Button(buttons, text="卸载 / 停用", command=self._uninstall)
        self.uninstall_button.pack(side="left", padx=8)
        ttk.Button(buttons, text="回看试采", command=self._preview).pack(side="left", padx=(0, 8))
        ttk.Button(buttons, text="打开数据目录", command=self._open_data).pack(side="left")
        ttk.Button(buttons, text="刷新状态", command=self._refresh).pack(side="right")

    def _preview(self) -> None:
        from .preview import open_preview
        try:
            open_preview(self.window, data_root(self.bundle) / "runs")
        except (OSError, ValueError) as exc:
            messagebox.showerror("无法回看", str(exc), parent=self.window)

    def _choose(self) -> None:
        selected = filedialog.askdirectory(title="选择含 isaac-ng.exe 的游戏目录")
        if selected:
            self.game_var.set(selected)

    def _local_installer_missing(self) -> bool:
        return not (self.bundle / setup.INSTALLER_RELATIVE).is_file()

    def _open_reshade_site(self) -> None:
        webbrowser.open("https://reshade.me/")

    def _update(self) -> None:
        if not messagebox.askyesno("更新采集插件", "只替换游戏目录中已识别的旧版 IsaacVision.addon32（缺少控制台检测）。"
                                   "\n保留 ReShade、配置、其他 Mod 和采集数据。确认更新？", parent=self.window):
            return
        try:
            setup.update_addon(self.bundle)
        except (OSError, RuntimeError, ValueError) as exc:
            messagebox.showerror("未能更新插件", str(exc), parent=self.window)
        self._refresh()

    def _launch(self, *, installed: bool = False, window_size: str | None = None) -> None:
        size = window_size if window_size is not None else self._selected_window_size()
        if size is None:
            messagebox.showerror("无法启动", "窗口尺寸选项无效，请重新选择后再启动。",
                                 parent=self.window)
            return
        try:
            setup.launch_game(self.bundle, window_size=size)
        except (OSError, RuntimeError, ValueError) as exc:
            messagebox.showerror("安装成功，但未能启动游戏" if installed else "无法启动",
                                 str(exc), parent=self.window)
            self._refresh()
            return
        self.launch_button.state(["disabled"])
        self.install_button.state(["disabled"])
        self.window_size_combo.state(["disabled"])
        for button in self.codec_buttons.values():
            button.state(["disabled"])
        self.window.after(5000, self._refresh)
        self.notice.set("已向 Steam 发送启动请求。请留意游戏顶部状态，如有叠加层风险请回到此窗口确认。")

    def _select_codec(self) -> None:
        binding = self._binding
        codec = self.codec_var.get()
        if self._busy or binding is None or codec == binding["codec"]:
            return
        self._run_change(lambda: setup.switch_codec(self.bundle, codec, expected=binding),
                         installing=False)

    def _install(self) -> None:
        window_size = self._selected_window_size()
        if window_size is None:
            messagebox.showerror("无法安装", "窗口尺寸选项无效，请重新选择。",
                                 parent=self.window)
            return
        game = Path(self.game_var.get())
        if not self.agree.get():
            try:
                if game != Path(setup.installation(self.bundle)["game_dir"]):
                    raise RuntimeError
            except RuntimeError:
                messagebox.showwarning("需要同意", "请先阅读并勾选同意。", parent=self.window)
                return
        if not setup.is_supported_game(game):
            messagebox.showerror("无法安装", "目录中的 isaac-ng.exe 未通过 SHA256 核验。", parent=self.window)
            return
        try:
            if setup.game_running():
                raise RuntimeError("请先退出游戏，再安装并启动。")
            mode = setup.install_mode(game.resolve())
            if mode == "reinstall" and self._local_installer_missing():
                reinstall.check_targets(self.bundle, game, self.codec_var.get())
        except (OSError, RuntimeError, ValueError) as exc:
            messagebox.showerror("安装路径或组件检查未通过", str(exc), parent=self.window)
            return
        if mode != "reinstall" and not messagebox.askyesno(
            "复用已有 ReShade" if mode == "reuse" else "安装采集组件",
            ("已核验游戏目录中的 ReShade 6.9.1 完整加载项版。将保留原配置和预设，请关闭滤镜与叠加层。"
             "\n确认添加采集插件和观察 Mod，并通过 Steam 启动游戏？" if mode == "reuse" else
             "请关闭 Steam 及第三方叠加层。官方安装器会尝试联网读取兼容性列表。"
             "\n确认安装 ReShade 6.9.1、采集插件和观察 Mod，并通过 Steam 启动游戏？"),
            parent=self.window,
        ):
            return
        installer = None
        if mode != "reuse" and self._local_installer_missing():
            selected = filedialog.askopenfilename(
                parent=self.window,
                title=("重装前选择官方安装器（取消会保留原安装）" if mode == "reinstall"
                       else "选择已下载的 ReShade 6.9.1 完整加载项版安装器"),
                filetypes=[("ReShade 安装器", "*.exe"), ("所有文件", "*.*")],
            )
            if not selected:
                return
            installer = Path(selected)
        codec = self.codec_var.get()
        plan = None
        if mode == "reinstall":
            try:
                plan = reinstall.prepare(self.bundle, game, codec, installer or self.bundle / setup.INSTALLER_RELATIVE)
            except (RuntimeError, OSError, ValueError) as exc:
                messagebox.showerror("重装检查未通过", str(exc), parent=self.window)
                return
            if not messagebox.askyesno("确认卸载并重装（不备份）", plan.prompt(),
                                       icon=messagebox.WARNING, default=messagebox.NO, parent=self.window):
                return

        def install() -> None:
            setup.check_encoder(codec)
            if plan is not None:
                reinstall.replace_confirmed(plan)
            else:
                setup.install(self.bundle, game, codec, installer_path=installer, expected_mode=mode)

        self._run_change(install, installing=True, window_size=window_size)

    def _run_change(self, action, *, installing: bool, window_size: str | None = None) -> None:
        errors = []
        selected = self.codec_var.get()

        def work() -> None:
            try:
                action()
            except Exception as exc:
                errors.append(str(exc) or type(exc).__name__)

        def complete() -> None:
            if thread.is_alive():
                self.window.after(150, complete)
                return
            self.window.protocol("WM_DELETE_WINDOW", self.window.destroy)
            self._busy = False
            self.uninstall_button.state(["!disabled"])
            self.update_button.state(["!disabled"])
            if errors and self._binding:
                self.codec_var.set(self._binding["codec"])
            self._refresh()
            if errors:
                messagebox.showerror("安装未完成" if installing else "未能切换采集格式",
                                     errors[0], parent=self.window)
            elif installing:
                self._launch(installed=True, window_size=window_size)
            elif self._binding and self._binding["codec"] == selected:
                label = "HEVC 有损" if selected == "hevc" else "无损"
                self.codec_hint.set(f"已保存：{label}。下次启动游戏生效，无需重装。")

        self._busy = True
        for button in (self.launch_button, self.install_button, self.update_button,
                       self.uninstall_button, self.window_size_combo, *self.codec_buttons.values()):
            button.state(["disabled"])
        self.window.protocol("WM_DELETE_WINDOW", lambda: None)
        if installing:
            self.notice.set("正在检查编码器并安装，完成前请勿启动游戏。")
        else:
            self.codec_hint.set("正在检查并保存采集格式，请稍候再启动游戏。")
        thread = threading.Thread(target=work)
        try:
            thread.start()
        except RuntimeError as exc:
            errors.append(str(exc))
        complete()

    def _uninstall(self) -> None:
        try:
            binding = read_binding(setup.ROOT, self.bundle, uninstall=True)
        except RuntimeError as exc:
            messagebox.showerror("卸载未完成", str(exc), parent=self.window)
            return
        if not messagebox.askyesno("卸载/停用", f"助手目录：{binding['bundle']}\n游戏目录：{binding['game_dir']}\n"
                                    "移除本工具安装且哈希匹配的组件？采集数据会保留。"
                                    "复用或归属不明的 ReShade 及其配置会保留原位。",
                                    default=messagebox.NO, parent=self.window):
            return

        def confirm_backup(path: Path) -> bool:
            return messagebox.askyesno(
                "核对 ReShade 文件",
                f"此文件是在安装后新增或替换的，无法确认归属：\n{path}\n\n"
                "是否在原目录改名为 .bak 备份？选「否」会保留原名，可能阻止再次安装。"
                "如果不确定，请选「否」。", default=messagebox.NO, parent=self.window,
            )

        try:
            result = setup.uninstall(self.bundle, confirm_backup=confirm_backup, expected=binding)
            messagebox.showinfo("卸载结果", result, parent=self.window)
            self.agree.set(False)
        except (OSError, ValueError, RuntimeError) as exc:
            messagebox.showerror("卸载未完成", str(exc), parent=self.window)
        self._refresh()

    def _open_data(self) -> None:
        try:
            os.startfile(str(prepare_data(self.bundle)))
        except (OSError, ValueError) as exc:
            messagebox.showerror("无法打开数据目录", str(exc), parent=self.window)


def manage(bundle: Path) -> int:
    """Open the consent-first wizard and return its process exit status."""
    try:
        resolved, _ = setup.valid_bundle(bundle, require_installer=False)
        with consent.assistant_open(resolved / "data"):
            wizard = Wizard(resolved)
            wizard.watch_status()
            wizard.window.mainloop()
        return 0
    except Exception as exc:
        try:
            messagebox.showerror("IsaacVision", str(exc))
        except tk.TclError:
            pass
        return 1
