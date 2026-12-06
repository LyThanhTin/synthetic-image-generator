"""Tkinter front-end for previewing scenes and generating datasets."""
import queue
import subprocess
import sys
import threading
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

ROOT = Path(__file__).resolve().parents[2]

class GeneratorApp:
    def __init__(self, master):
        self.master = master
        master.title("Synthetic Image Generator")
        master.geometry("760x650")
        master.minsize(680, 560)
        self.proc = None
        self.events = queue.Queue()

        self.scene = tk.StringVar(value="config/demo_scene.yaml")
        self.output = tk.StringVar(value="data/generated")
        self.samples = tk.StringVar(value="20")
        self.width = tk.StringVar(value="640")
        self.height = tk.StringVar(value="480")
        self.seed = tk.StringVar(value="42")
        self.count = tk.StringVar(value="8")
        self.random_scene = tk.BooleanVar(value=False)
        self.vary = tk.BooleanVar(value=True)

        frame = ttk.Frame(master, padding=16)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="Synthetic Image Generator", font=("Segoe UI", 18, "bold")).pack(anchor="w")
        ttk.Label(frame, text="Configure a scene, generate RGB + ground-truth data, and inspect the run log.").pack(anchor="w", pady=(2, 14))

        form = ttk.Frame(frame)
        form.pack(fill="x")
        self._path_row(form, 0, "Scene YAML", self.scene, self._browse_scene)
        self._path_row(form, 1, "Output folder", self.output, self._browse_output)
        fields = [
            ("Samples", self.samples), ("Image width", self.width),
            ("Image height", self.height), ("Random seed", self.seed),
            ("Random scene object count", self.count),
        ]
        for i, (label, var) in enumerate(fields, start=2):
            ttk.Label(form, text=label).grid(row=i, column=0, sticky="w", pady=5)
            ttk.Entry(form, textvariable=var, width=18).grid(row=i, column=1, sticky="w", pady=5)
        form.columnconfigure(1, weight=1)
        options = ttk.Frame(frame)
        options.pack(fill="x", pady=10)
        ttk.Checkbutton(options, text="Generate random scenes instead of YAML scene", variable=self.random_scene).pack(anchor="w")
        ttk.Checkbutton(options, text="Vary camera, background and lighting (seeded)", variable=self.vary).pack(anchor="w")

        actions = ttk.Frame(frame)
        actions.pack(fill="x", pady=(2, 10))
        self.run_btn = ttk.Button(actions, text="Generate Dataset", command=self.start)
        self.run_btn.pack(side="left")
        ttk.Button(actions, text="Preview Scene", command=self.preview).pack(side="left", padx=8)
        ttk.Button(actions, text="Open Output Folder", command=self.open_output).pack(side="left")
        self.progress = ttk.Progressbar(frame, mode="indeterminate")
        self.progress.pack(fill="x", pady=(0, 10))
        ttk.Label(frame, text="Execution log", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        self.log = tk.Text(frame, height=16, wrap="word", state="disabled")
        self.log.pack(fill="both", expand=True, pady=(4, 0))
        self._append("Ready. Use Preview Scene to check the OpenGL renderer before generating a dataset.")
        master.after(100, self._poll)

    def _path_row(self, parent, row, label, var, command):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=5)
        ttk.Entry(parent, textvariable=var).grid(row=row, column=1, sticky="ew", padx=(0, 8), pady=5)
        ttk.Button(parent, text="Browse…", command=command).grid(row=row, column=2, pady=5)

    def _browse_scene(self):
        value = filedialog.askopenfilename(filetypes=[("YAML scene", "*.yaml *.yml"), ("All files", "*.*")], initialdir=ROOT)
        if value:
            self.scene.set(os.path.relpath(value, ROOT))

    def _browse_output(self):
        value = filedialog.askdirectory(initialdir=ROOT)
        if value:
            self.output.set(os.path.relpath(value, ROOT))

    def _append(self, message):
        self.log.configure(state="normal")
        self.log.insert("end", message.rstrip() + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _validated_args(self):
        try:
            samples, width, height = int(self.samples.get()), int(self.width.get()), int(self.height.get())
            seed, count = int(self.seed.get()), int(self.count.get())
        except ValueError as exc:
            raise ValueError("Samples, width, height, seed and object count must be integers.") from exc
        if samples < 1 or width < 64 or height < 64 or count < 1:
            raise ValueError("Samples/object count must be >= 1 and image dimensions must be >= 64.")
        return samples, width, height, seed, count

    def _launch(self, args):
        if self.proc and self.proc.poll() is None:
            messagebox.showwarning("Busy", "A process is already running.")
            return
        self.run_btn.configure(state="disabled")
        self.progress.start(10)
        self._append("$ " + " ".join(args))
        def worker():
            try:
                self.proc = subprocess.Popen(args, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                             text=True, encoding="utf-8", errors="replace", bufsize=1)
                for line in self.proc.stdout:
                    self.events.put(line.rstrip())
                code = self.proc.wait()
                self.events.put(f"[process exited with code {code}]")
            except Exception as exc:
                self.events.put(f"[launch error] {exc}")
            self.events.put("__DONE__")
        threading.Thread(target=worker, daemon=True).start()

    def start(self):
        try:
            samples, width, height, seed, count = self._validated_args()
        except ValueError as exc:
            messagebox.showerror("Invalid settings", str(exc))
            return
        args = [sys.executable, "-m", "src.main", "--generate", "--output", self.output.get(),
                "--samples", str(samples), "--width", str(width), "--height", str(height),
                "--seed", str(seed), "--count", str(count)]
        if self.random_scene.get():
            args.append("--random")
        else:
            args.extend(["--scene", self.scene.get()])
        if self.vary.get():
            args.append("--vary")
        self._launch(args)

    def preview(self):
        args = [sys.executable, "-m", "src.main"]
        if self.random_scene.get():
            args.extend(["--random", "--count", self.count.get(), "--seed", self.seed.get()])
        else:
            args.extend(["--scene", self.scene.get()])
        self._launch(args)

    def open_output(self):
        path = (ROOT / self.output.get()).resolve()
        path.mkdir(parents=True, exist_ok=True)
        if sys.platform == "win32":
            import os
            os.startfile(path)
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])

    def _poll(self):
        try:
            while True:
                item = self.events.get_nowait()
                if item == "__DONE__":
                    self.progress.stop()
                    self.run_btn.configure(state="normal")
                else:
                    self._append(item)
        except queue.Empty:
            pass
        self.master.after(100, self._poll)

def main():
    root = tk.Tk()
    GeneratorApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()
