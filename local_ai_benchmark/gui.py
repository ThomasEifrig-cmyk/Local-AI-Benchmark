"""Tk desktop dashboard. All inference and disk writes run off the UI thread."""
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from . import __version__
from .engine import LocalClient, PROMPTS
from .resources import hardware
from .runner import RunConfig, run_benchmark, summarize

BG="#10151f"; PANEL="#182131"; INSET="#111a28"; FG="#edf3fb"; MUTED="#97a8be"
BLUE="#58a6ff"; GREEN="#67d5b5"; LINE="#2d3b50"; ORANGE="#f0bd76"

def format_metric(value, precision=2):
    if value is None:
        return "—"
    return f"{value:.{precision}f}"

def median_for(row, key):
    value=row.get(key)
    return value.get("median") if value else None

class App:
    def __init__(self, root):
        self.root=root
        self.events=queue.Queue()
        self.cancel=threading.Event()
        self.busy=False
        self.closing=False
        self.models=[]
        self.loaded_endpoint=None
        self.samples=[]
        self.last_report=None
        self.output=Path.cwd()/"results"
        self.backend=tk.StringVar(value="ollama")
        self.port=tk.StringVar(value="11434")
        self.repeats=tk.StringVar(value="3")
        self.warmups=tk.StringVar(value="1")
        self.tokens=tk.StringVar(value="128")
        self.monitor=tk.BooleanVar(value=True)
        self.prompt_vars={key:tk.BooleanVar(value=True) for key in PROMPTS}
        self.status=tk.StringVar(value="Connect to a local inference runtime")
        self.detail=tk.StringVar(value="No benchmark has been run.")
        self.path_text=tk.StringVar(value=str(self.output))
        self.progress_value=tk.DoubleVar(value=0)
        self.label_values={k:tk.StringVar(value="—") for k in ("rate","latency","samples","failures")}
        self._style()
        self._build()
        self.port.trace_add("write",self._endpoint_changed)
        self.backend.trace_add("write",self._backend_changed)
        self.root.protocol("WM_DELETE_WINDOW",self._close)
        self.root.after(70,self._poll)

    def _style(self):
        self.root.title(f"Local AI Benchmark • v{__version__}")
        self.root.geometry("1190x790")
        self.root.minsize(1000,680)
        self.root.configure(bg=BG)
        s=ttk.Style(self.root)
        s.theme_use("clam")
        s.configure(".",background=BG,foreground=FG,font=("Segoe UI",10),bordercolor=LINE)
        s.configure("TFrame",background=BG)
        s.configure("Panel.TFrame",background=PANEL)
        s.configure("TLabel",background=BG,foreground=FG)
        s.configure("Panel.TLabel",background=PANEL,foreground=FG)
        s.configure("Muted.TLabel",background=PANEL,foreground=MUTED,font=("Segoe UI",9))
        s.configure("Heading.TLabel",background=BG,foreground=FG,font=("Segoe UI",23,"bold"))
        s.configure("Section.TLabel",background=PANEL,foreground=FG,font=("Segoe UI",12,"bold"))
        s.configure("Metric.TLabel",background=PANEL,foreground=FG,font=("Segoe UI",22,"bold"))
        s.configure("TButton",background=INSET,foreground=FG,relief="flat",padding=(10,8))
        s.map("TButton",background=[("active",LINE),("disabled",PANEL)],foreground=[("disabled",MUTED)])
        s.configure("Primary.TButton",background=BLUE,foreground=BG,font=("Segoe UI",10,"bold"),padding=(10,9))
        s.map("Primary.TButton",background=[("active","#7bb9ff"),("disabled",LINE)],foreground=[("disabled",MUTED)])
        for k in ("TCombobox","TEntry","TSpinbox"):
            s.configure(k,fieldbackground=INSET,background=INSET,foreground=FG,arrowcolor=MUTED,
                        bordercolor=LINE,insertcolor=FG,padding=5)
        s.map("TCombobox",fieldbackground=[("readonly",INSET)],foreground=[("readonly",FG)])
        s.configure("Panel.TCheckbutton",background=PANEL,foreground=FG,indicatorcolor=INSET)
        s.map("Panel.TCheckbutton",indicatorcolor=[("selected",BLUE)],background=[("active",PANEL)])
        s.configure("Treeview",background=INSET,fieldbackground=INSET,foreground=FG,rowheight=29,borderwidth=0)
        s.configure("Treeview.Heading",background=PANEL,foreground=MUTED,relief="flat",padding=5)
        s.map("Treeview",background=[("selected","#274c73")],foreground=[("selected",FG)])
        s.configure("Horizontal.TProgressbar",troughcolor=INSET,background=GREEN,bordercolor=INSET,lightcolor=GREEN,darkcolor=GREEN)

    def _panel(self,parent,**kwargs):
        return ttk.Frame(parent,style="Panel.TFrame",padding=kwargs.pop("padding",16),**kwargs)
    def _label(self,parent,text,style="Panel.TLabel",**kwargs):
        return ttk.Label(parent,text=text,style=style,**kwargs)
    def _build(self):
        shell=ttk.Frame(self.root,padding=(24,18))
        shell.pack(fill="both",expand=True)
        header=ttk.Frame(shell);header.pack(fill="x",pady=(0,16))
        ttk.Label(header,text="Local AI Benchmark",style="Heading.TLabel").pack(side="left")
        ttk.Label(header,text=f"v{__version__}  •  Local only",foreground=MUTED).pack(side="right")
        body=ttk.Frame(shell);body.pack(fill="both",expand=True)
        body.columnconfigure(0,weight=0,minsize=300)
        body.columnconfigure(1,weight=1)
        body.rowconfigure(0,weight=1)
        left=self._panel(body,padding=14);left.grid(row=0,column=0,sticky="nsew",padx=(0,14))
        left.columnconfigure(0,weight=1)
        self._label(left,"Benchmark setup","Section.TLabel").grid(row=0,column=0,sticky="w",pady=(0,12))
        self._label(left,"Runtime","Muted.TLabel").grid(row=1,column=0,sticky="w")
        endpoints=ttk.Frame(left,style="Panel.TFrame");endpoints.grid(row=2,column=0,sticky="ew",pady=(4,9))
        endpoints.columnconfigure(0,weight=1)
        self.backend_widget=ttk.Combobox(endpoints,textvariable=self.backend,values=("ollama","llamacpp"),state="readonly",width=15)
        self.backend_widget.grid(row=0,column=0,sticky="ew",padx=(0,6))
        self.port_widget=ttk.Entry(endpoints,textvariable=self.port,width=7)
        self.port_widget.grid(row=0,column=1)
        self.refresh_button=ttk.Button(left,text="Find installed models",command=self._refresh)
        self.refresh_button.grid(row=3,column=0,sticky="ew",pady=(0,10))
        self._label(left,"Models • select one or more","Muted.TLabel").grid(row=4,column=0,sticky="w")
        model_box=ttk.Frame(left,style="Panel.TFrame")
        model_box.grid(row=5,column=0,sticky="nsew",pady=(5,10));left.rowconfigure(5,weight=1)
        self.model_list=tk.Listbox(model_box,selectmode="extended",exportselection=False,bg=INSET,fg=FG,
            selectbackground="#274c73",selectforeground=FG,highlightthickness=1,highlightbackground=LINE,relief="flat",height=5,font=("Segoe UI",10))
        self.model_list.pack(side="left",fill="both",expand=True)
        scroll=ttk.Scrollbar(model_box,command=self.model_list.yview);scroll.pack(side="right",fill="y");self.model_list.config(yscrollcommand=scroll.set)
        self.model_list.bind("<<ListboxSelect>>",lambda _:self._button_states())
        settings=ttk.Frame(left,style="Panel.TFrame");settings.grid(row=6,column=0,sticky="ew")
        settings.columnconfigure(1,weight=1)
        self.setting_widgets=[]
        for i,(label,var,lo,hi) in enumerate([("Repeats",self.repeats,1,30),("Warmups",self.warmups,0,5),("Max output tokens",self.tokens,1,4096)]):
            self._label(settings,label,"Muted.TLabel").grid(row=i,column=0,sticky="w",pady=3)
            sp=ttk.Spinbox(settings,from_=lo,to=hi,textvariable=var,width=7)
            sp.grid(row=i,column=1,sticky="e",padx=(6,0),pady=3);self.setting_widgets.append(sp)
        self._label(left,"Prompt suite","Muted.TLabel").grid(row=7,column=0,sticky="w",pady=(9,3))
        prompt_box=ttk.Frame(left,style="Panel.TFrame");prompt_box.grid(row=8,column=0,sticky="ew")
        for i,(key,label) in enumerate([("explain","Explain"),("code","Coding"),("reason","Reasoning")]):
            check=ttk.Checkbutton(prompt_box,text=label,variable=self.prompt_vars[key],style="Panel.TCheckbutton")
            check.grid(row=0,column=i,sticky="w",padx=(0,7));self.setting_widgets.append(check)
        check=ttk.Checkbutton(left,text="Sample system resources",variable=self.monitor,style="Panel.TCheckbutton")
        check.grid(row=9,column=0,sticky="w",pady=(9,3));self.setting_widgets.append(check)
        self.path_button=ttk.Button(left,text="Choose report folder…",command=self._folder)
        self.path_button.grid(row=10,column=0,sticky="ew",pady=(7,4))
        ttk.Label(left,textvariable=self.path_text,style="Muted.TLabel",wraplength=260).grid(row=11,column=0,sticky="w",pady=(0,10))
        buttons=ttk.Frame(left,style="Panel.TFrame");buttons.grid(row=12,column=0,sticky="ew");buttons.columnconfigure(0,weight=1)
        self.start_button=ttk.Button(buttons,text="Run benchmark",style="Primary.TButton",command=self._start)
        self.start_button.grid(row=0,column=0,sticky="ew",padx=(0,6))
        self.stop_button=ttk.Button(buttons,text="Stop",command=self._stop);self.stop_button.grid(row=0,column=1,sticky="ew")

        right=ttk.Frame(body);right.grid(row=0,column=1,sticky="nsew")
        right.columnconfigure(0,weight=1);right.rowconfigure(2,weight=1)
        overview=ttk.Frame(right);overview.grid(row=0,column=0,sticky="ew",pady=(0,12))
        for i,(k,label) in enumerate([("rate","Best decode median (tok/s)"),("latency","Lowest E2E median (s)"),("samples","Completed samples"),("failures","Failed attempts")]):
            overview.columnconfigure(i,weight=1,uniform="kpi")
            card=self._panel(overview,padding=(12,13));card.grid(row=0,column=i,sticky="nsew",padx=(0,8 if i<3 else 0))
            ttk.Label(card,textvariable=self.label_values[k],style="Metric.TLabel").pack(anchor="w")
            self._label(card,label,"Muted.TLabel",wraplength=140).pack(anchor="w")
        chart=self._panel(right,padding=14);chart.grid(row=1,column=0,sticky="ew",pady=(0,12))
        self._label(chart,"Decode speed comparison","Section.TLabel").pack(anchor="w")
        self._label(chart,"Median output tokens per second • higher is faster","Muted.TLabel").pack(anchor="w",pady=(0,4))
        self.canvas=tk.Canvas(chart,bg=PANEL,height=132,highlightthickness=0)
        self.canvas.pack(fill="x");self.canvas.bind("<Configure>",lambda _:self._draw_chart())
        results=self._panel(right,padding=14);results.grid(row=2,column=0,sticky="nsew")
        results.columnconfigure(0,weight=1);results.rowconfigure(1,weight=1)
        self._label(results,"Per-model measurements","Section.TLabel").grid(row=0,column=0,sticky="w",pady=(0,8))
        columns=("model","count","decode","first","e2e")
        self.table=ttk.Treeview(results,columns=columns,show="headings",height=4)
        labels=("Model","Runs","Decode tok/s","First text s","E2E s")
        widths=(185,58,98,95,85)
        for key,label,width in zip(columns,labels,widths):
            self.table.heading(key,text=label);self.table.column(key,width=width,minwidth=45,stretch=key=="model",anchor="w" if key=="model" else "e")
        self.table.grid(row=1,column=0,sticky="nsew")
        scr=ttk.Scrollbar(results,command=self.table.yview);scr.grid(row=1,column=1,sticky="ns");self.table.configure(yscrollcommand=scr.set)
        self._label(results,"Progress & resources","Section.TLabel").grid(row=2,column=0,sticky="w",pady=(12,5))
        ttk.Label(results,textvariable=self.detail,style="Muted.TLabel",wraplength=590).grid(row=3,column=0,sticky="w")
        ttk.Progressbar(results,variable=self.progress_value,maximum=100).grid(row=4,column=0,sticky="ew",pady=(8,0))
        hw=hardware()
        ram=(f"{hw['ram_bytes']/1024**3:.1f} GiB RAM" if hw.get("ram_bytes") else "RAM unknown")
        footer=ttk.Frame(shell);footer.pack(fill="x",pady=(12,0))
        ttk.Label(footer,textvariable=self.status,foreground=GREEN).pack(side="left")
        ttk.Label(footer,text=f"{hw['os']} • {hw['architecture']} • {ram}",foreground=MUTED).pack(side="right")
        self._button_states();self._draw_chart()

    def _endpoint_changed(self,*_):
        if not self.busy:
            self.loaded_endpoint=None
            self.models=[]
            self.model_list.delete(0,"end")
            self._button_states()

    def _backend_changed(self,*_):
        if not self.busy:
            self.port.set("11434" if self.backend.get()=="ollama" else "8080")
            self._endpoint_changed()

    def _endpoint(self):
        port=int(self.port.get())
        if not 1<=port<=65535: raise ValueError("Port must be between 1 and 65535.")
        return self.backend.get(),port

    def _button_states(self):
        if not hasattr(self,"start_button"):return
        for widget in [self.port_widget,self.refresh_button,self.path_button,*self.setting_widgets]:
            widget.configure(state="disabled" if self.busy else "normal")
        self.backend_widget.configure(state="disabled" if self.busy else "readonly")
        self.model_list.configure(state="disabled" if self.busy else "normal")
        self.start_button.configure(state="normal" if not self.busy and self.loaded_endpoint and self.model_list.curselection() else "disabled")
        self.stop_button.configure(state="normal" if self.busy and getattr(self,"running",False) and not self.cancel.is_set() else "disabled")

    def _launch(self,func):
        self.busy=True;self._button_states()
        def worker():
            try:func()
            except Exception as exc:self.events.put(("error",str(exc)))
        threading.Thread(target=worker,daemon=True).start()

    def _refresh(self):
        try:endpoint=self._endpoint()
        except ValueError as exc:messagebox.showerror("Invalid runtime",str(exc));return
        self.running=False;self.status.set("Checking local runtime…")
        self.loaded_endpoint=None;self.models=[];self.model_list.delete(0,"end")
        def task():
            models=LocalClient(*endpoint,timeout=10).models()
            self.events.put(("models",(endpoint, models)))
        self._launch(task)

    def _folder(self):
        directory=filedialog.askdirectory(initialdir=str(self.output.parent))
        if directory:self.output=Path(directory);self.path_text.set(directory)

    def _start(self):
        try:
            endpoint=self._endpoint()
            if endpoint!=self.loaded_endpoint:raise ValueError("Refresh installed models first.")
            models=tuple(self.models[i] for i in self.model_list.curselection())
            config=RunConfig(backend=endpoint[0],port=endpoint[1],models=models,repeats=int(self.repeats.get()),
                warmups=int(self.warmups.get()),max_tokens=int(self.tokens.get()),monitor=self.monitor.get(),
                prompts=tuple(k for k,v in self.prompt_vars.items() if v.get()),output=self.output)
        except (ValueError,TypeError) as exc:messagebox.showerror("Invalid settings",str(exc));return
        self.cancel=threading.Event();self.running=True;self.samples=[];self.last_report=None;self.failures=0
        self.progress_value.set(0);self.status.set("Running benchmark…");self.detail.set("Preparing selected models.")
        self._update_results()
        def task():
            report,files=run_benchmark(config,cancel=self.cancel,progress=lambda e:self.events.put(("progress",e)))
            self.events.put(("done",(report,files)))
        self._launch(task)

    def _stop(self):
        self.cancel.set();self.status.set("Stopping after the current request…");self._button_states()

    def _close(self):
        if self.busy:
            if not self.closing and messagebox.askyesno("Active operation","Stop safely and close when the current request finishes?"):
                self.closing=True;self.cancel.set();self.status.set("Closing after current request…")
            return
        self.root.destroy()

    def _poll(self):
        try:
            for _ in range(250):
                event,data=self.events.get_nowait()
                if event=="models":
                    self.busy=False;self.loaded_endpoint,entries=data;self.models=[e["id"] for e in entries]
                    self.model_list.configure(state="normal");self.model_list.delete(0,"end")
                    for model in self.models:self.model_list.insert("end",model)
                    if self.models:self.model_list.selection_set(0)
                    self.status.set(f"Connected • {len(self.models)} local model(s)")
                    self._button_states()
                elif event=="progress":
                    self.progress_value.set(100*data["completed"]/max(1,data["total"]))
                    kind=data["kind"]
                    if kind=="working":
                        self.detail.set(f"{data['model']} • {data['phase']} #{data['repetition']}")
                    elif kind=="sample":
                        self.samples.append(data["sample"]);self._update_results()
                    elif kind=="failure":
                        self.failures+=1;self.detail.set(data["failure"]["error"][:220]);self._update_results()
                elif event=="done":
                    self.busy=False;self.running=False
                    self.last_report,files=data;report=self.last_report
                    self.samples=report["samples"];self.failures=len(report["failures"])
                    self._update_results()
                    label="Stopped" if report["interrupted"] else "Completed with errors" if self.failures else "Completed"
                    self.status.set(f"{label} • {len(self.samples)} samples • {self.failures} failures")
                    resource_text=[]
                    for model,resources in list(report["resources"].items())[:2]:
                        cpu=resources.get("cpu_percent")
                        ram=resources.get("ram_used_bytes")
                        gpu=resources.get("gpus",[])
                        resource_text.append(f"{model}: CPU {format_metric(cpu['peak'],1) if cpu else '—'}% peak, RAM {format_metric(ram['peak']/1024**3,1) if ram else '—'} GiB peak, {len(gpu)} GPU(s) sampled.")
                    self.detail.set("Saved: "+str(files[0]) + ("\n"+"\n".join(resource_text) if resource_text else "") + ("\nSee JSON for all model resource summaries." if len(report["resources"])>2 else ""))
                    self._button_states()
                elif event=="error":
                    self.busy=False;self.running=False;self.status.set("Operation failed")
                    self.detail.set(data[:300]);self._button_states()
        except queue.Empty:pass
        if self.closing and not self.busy:self.root.destroy();return
        self.root.after(70,self._poll)

    def _update_results(self):
        rows=summarize(self.samples)
        rates=[x for r in rows if (x:=median_for(r,"decode_tokens_per_s")) is not None]
        lat=[x for r in rows if (x:=median_for(r,"e2e_s")) is not None]
        self.label_values["rate"].set(format_metric(max(rates) if rates else None,1))
        self.label_values["latency"].set(format_metric(min(lat) if lat else None))
        self.label_values["samples"].set(str(len(self.samples)))
        self.label_values["failures"].set(str(getattr(self,"failures",0)))
        self.table.delete(*self.table.get_children())
        for row in rows:
            self.table.insert("","end",values=(row["model"],row["successful_samples"],format_metric(median_for(row,"decode_tokens_per_s")),format_metric(median_for(row,"first_visible_text_s")),format_metric(median_for(row,"e2e_s"))))
        self._draw_chart()

    def _draw_chart(self):
        c=self.canvas;c.delete("all")
        rows=[(r["model"],median_for(r,"decode_tokens_per_s")) for r in summarize(self.samples)]
        rows=sorted([(m,v) for m,v in rows if v is not None],key=lambda item:item[1],reverse=True)
        w=max(c.winfo_width(),380);h=max(c.winfo_height(),132)
        if not rows:
            c.create_text(w/2,h/2,text="Run a benchmark to compare model speeds",fill=MUTED,font=("Segoe UI",10));return
        top=5;left=min(145,w/3);right=w-66;max_value=max(v for _,v in rows)
        visible=rows[:5]
        for i,(name,value) in enumerate(visible):
            y=top+i*24
            c.create_text(0,y+9,text=name if len(name)<=19 else name[:17]+"…",fill=FG,anchor="w",font=("Segoe UI",9))
            c.create_rectangle(left,y+2,right,y+16,fill=INSET,outline="")
            c.create_rectangle(left,y+2,left+(right-left)*value/max(max_value,0.001),y+16,fill=BLUE,outline="")
            c.create_text(right+8,y+9,text=format_metric(value,1),fill=FG,anchor="w",font=("Segoe UI",9))
        if len(rows)>5:c.create_text(w-2,h-1,text=f"Top 5 of {len(rows)}",fill=MUTED,anchor="se",font=("Segoe UI",8))

def launch():
    try:root=tk.Tk()
    except tk.TclError as exc:
        print(f"Desktop display unavailable: {exc}")
        return 1
    App(root)
    root.mainloop()
    return 0
