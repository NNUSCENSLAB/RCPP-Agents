"""同一 CLI 会话的原生窗口，按窗口尺寸排版。"""
import math
import sys
import tkinter as tk
from tkinter import font
from time import monotonic

from .map import COLORS
from .session import Session, TABS
from .trace import GREEN, GREY, ORANGE, RED, WHITE

MONO = "Cascadia Mono" if sys.platform == "win32" else "monospace"
SANS = "Segoe UI" if sys.platform == "win32" else "sans-serif"

LOGO = (
    "  ########      ",
    " ##########     ",
    " ##      ## #  #",
    " ##      ## #  #",
    " ########## ####",
    " ###### ###  ## ",
    " #####  ###   # ",
    " ####   ##### # ",
    " ###     ## # # ",
    " #####  ### # # ",
    " ##### #### ### ",
    " #### #####     ",
    " ##########     ",
    "############    ",
)


class TerminalWindow(Session):
    def __init__(self, root, argv=None, args=None):
        if sys.platform == "win32":
            import ctypes
            ctypes.windll.user32.SetProcessDPIAware()
        self.win = tk.Tk()
        self.win.title("RCPP-Agents")
        self.win.geometry("1200x750")
        self.win.minsize(870, 570)
        self.c = tk.Canvas(self.win, bg="black", highlightthickness=0)
        self.c.pack(fill="both", expand=True)
        self.entry = tk.Entry(self.c, bg="#0e0e0e", fg=WHITE, insertbackground=WHITE,
                              bd=0, highlightthickness=0, selectbackground="#555555")
        self.canvas_map = tk.Canvas(self.c, bg="black", highlightthickness=0, cursor="crosshair")
        self.hint = False
        self.entry.bind("<Return>", self.send)
        self.entry.bind("<FocusIn>", lambda _: self.clear_hint())
        self.win.bind("<KeyPress>", self.key)
        self.win.bind("<Control-q>", lambda _: self.win.destroy())
        self.c.bind("<MouseWheel>", self.wheel)
        self.c.bind("<Button-1>", self.click)
        self.canvas_map.bind("<Button-1>", self.select_point)
        self.canvas_map.bind("<MouseWheel>", self.wheel)
        self.c.bind("<Configure>", self.resize)
        self.fonts = {}
        self.pane = "right"
        self.positions = {}
        self.last_focus = None
        self.camera = None
        self.setup(root, argv, args)
        self.win.update_idletasks()
        self.resize()
        self.pulse()

    def run(self):
        self.win.mainloop()

    def resize(self, event=None):
        self.width, self.height = self.c.winfo_width(), self.c.winfo_height()
        self.scale = min(1.35, self.width/1200, self.height/750)
        self.w, self.h = self.width/self.scale, self.height/self.scale
        self.fonts.clear()
        self.dirty = True

    def typeface(self, size, bold=False, sans=False):
        key = (size, bold, sans)
        if key not in self.fonts:
            self.fonts[key] = font.Font(family=SANS if sans else MONO, size=-max(1, round(size*self.scale)),
                                        weight="bold" if bold else "normal")
        return self.fonts[key]

    def label(self, x, y, text, color=WHITE, size=17, bold=False, sans=False, anchor="w", tag="body"):
        self.c.create_text(round(x*self.scale), round(y*self.scale), text=text, fill=color, anchor=anchor,
                           font=self.typeface(size, bold, sans), tags=tag)

    def box(self, x, y, width, height, color, radius=0, tag="body"):
        s = self.scale
        if radius:
            r = radius
            coords = (x+r,y,x+width-r,y,x+width,y,x+width,y+r,x+width,y+height-r,
                      x+width,y+height,x+width-r,y+height,x+r,y+height,x,y+height,
                      x,y+height-r,x,y+r,x,y)
            self.c.create_polygon(*[v*s for v in coords], smooth=True, fill=color, tags=tag)
        else:
            self.c.create_rectangle(x*s,y*s,(x+width)*s,(y+height)*s,fill=color,outline="",tags=tag)

    def wrap(self, text, width, size=17, sans=False):
        f = self.typeface(size, sans=sans)
        limit = max(40, width*self.scale)
        while f.measure(text) > limit:
            n = max(1, int(len(text)*limit/f.measure(text)))
            while n > 1 and f.measure(text[:n]) > limit:
                n -= 1
            space = text.rfind(" ", 0, n+1)
            if space > n//2:
                n = space
            yield text[:n]
            text = text[n:].lstrip()
        yield text

    def pulse(self):
        self.tick()
        self.prompt()
        self.win.after(80, self.pulse)

    def paint(self):
        self.c.delete("body")
        self.mid = 0 if self.expanded else round(self.w*.471)
        m = self.mid
        self.box(0, 0, self.w, 37, "#101010")
        self.box(0, 36, self.w, 1, "#292929")
        if m:
            self.header(0, m, "#", self.left_title)
            self.box(m, 0, 1, self.h, "#292929")
            self.chat()
        else:
            self.entry.place_forget()
        self.header(m, self.w-m, ">_", self.right_title)
        for i, row in enumerate(LOGO):
            for j, pixel in enumerate(row):
                if pixel == "#":
                    self.box(m+19+j*3, 60+i*3, 3, 3, ORANGE)
        self.label(m+80, 69, "RCPP-Agents", "#ffffff", 20, True)
        self.label(m+235, 70, self.run_type, GREY)
        self.label(m+80, 96, next(self.wrap(self.subtitle, self.w-m-100, 16)), GREY, 16)
        if self.tab == "m" and self.trace.map.points:
            self.draw_map()
        else:
            self.canvas_map.place_forget()
            self.log()
        self.box(m+16, self.h-103, self.w-m-32, 1, "#373737")
        self.box(m+16, self.h-50, self.w-m-32, 1, "#373737")
        self.label(m+20, self.h-25, self.status_line, GREY, 15)
        self.label(self.w-20, self.h-25, self.footer, GREEN if self.footer == "done" else GREY, 15, anchor="e")
        self.win.title("RCPP-Agents" + (f"   /   {self.folder.name}" if self.folder else ""))

    def header(self, x, width, icon, title):
        self.box(x+1, 0, 214, 36, "#191919")
        self.label(x+15, 18, icon, ORANGE, 15, True)
        self.label(x+47, 18, next(self.wrap(title, 138, 15, True)), WHITE, 15, sans=True)
        self.label(x+191, 18, "×    +", GREY)
        self.label(x+width-45, 14, "...", GREY, 16)

    def chat(self):
        m, h = self.mid, self.h
        self.box(16,h-124,m-32,105,"#0e0e0e",12)
        self.entry.configure(font=self.typeface(18,sans=True))
        self.entry.place(x=round(31*self.scale), y=round((h-111)*self.scale),
                         width=round((m-62)*self.scale), height=round(26*self.scale))
        self.label(31,h-49,"+",GREY,21)
        self.label(66,h-50,"Local replay" if self.replay else "Planning CLI",GREY,15,sans=True)
        self.label(m-148,h-50,self.topic,GREY,15,sans=True)
        s = self.scale
        self.c.create_oval((m-64)*s,(h-66)*s,(m-32)*s,(h-34)*s,fill=WHITE,outline="",tags="body")
        self.label(m-48,h-51,"↑","#111111",21,True,anchor="center")
        if self.request:
            lines = list(self.wrap(self.request,m-77,18,True))
            if len(lines)>3:
                lines = lines[:2]+["..." + lines[-1][-35:]]
            span = max(self.typeface(18,sans=True).measure(x) for x in lines)/self.scale
            self.box(m-48-span,65,span+30,22+24*len(lines),"#1b1b1b",12)
            for i,line in enumerate(lines):
                self.label(m-33-span,88+i*24,line,sans=True,size=18)
            first = 151 + 24*(len(lines)-1)
        else:
            first = 75
        rows, y = [], 0
        for text, color in self.trace.panels["a"]:
            detail = color == GREY
            if rows and not detail:
                y += 18
            size = 16 if detail else 18
            for line in self.wrap(text,m-74,size,not detail):
                rows.append((y, line, color))
                y += 25
        if self.trace.result:
            y += 22
            for paragraph in self.trace.result.splitlines():
                for line in self.wrap(paragraph,m-48,18,True):
                    rows.append((y,line,WHITE))
                    y += 27
        offset = self.scroll_offset("a", y, h-128-first)
        for pos, line, color in rows:
            yy = pos+first-offset
            if not first-2 <= yy <= h-145:
                continue
            if color == WHITE:
                if " with the budget" in line:
                    gain, rest = line.split(" ", 1)
                    self.label(24,yy,gain,GREEN if float(gain)>0 else WHITE,18,True)
                    self.label(115,yy,rest,WHITE,18,sans=True)
                else:
                    self.label(24,yy,line,WHITE,18,sans=True)
            elif color == GREY:
                self.label(53,yy,line,GREY,16)
            else:
                self.label(23,yy,"✓" if color == GREEN else "×" if color == RED else "*",color,18)
                self.label(53,yy,line,WHITE,18,sans=True)
        if self.trace.current and y + first - offset < h-145 and not self.offsets.get("a"):
            self.label(23,first+y-offset,"*",ORANGE,19,True)
            self.label(53,first+y-offset,self.trace.current,WHITE,18,sans=True)

    def scroll_offset(self, key, length, capacity):
        end = max(0, length - capacity)
        self.offsets[key] = max(0,min(end,self.offsets.get(key,0)))
        return end - self.offsets[key]

    def log(self):
        m = self.mid
        rows = []
        if self.folder:
            prefix = "replay" if self.replay else "plan watch"
            rows.extend((line, WHITE) for line in self.wrap(f"> rcpp {prefix} {self.folder.name}",self.w-m-50))
            rows.append(("", GREY))
        for text, color in self.trace.panels[self.tab]:
            rows.extend((line,color) for line in self.wrap(text,self.w-m-50))
        spacing = 25 if self.h >= 740 else 26
        capacity = int((self.h-247)/spacing)
        start = self.scroll_offset(self.tab,len(rows),capacity)
        for i,(line,color) in enumerate(rows[start:start+capacity]):
            y = 143+i*spacing
            if line.startswith(("+  ","-  ")):
                self.box(m+16,y-13,self.w-m-32,26,"#0b2515" if line[0]=="+" else "#271112")
            self.label(m+23,y,line,color,17,color==ORANGE or line.startswith("✓"))

    def prompt(self):
        self.c.delete("prompt")
        x, y = self.mid+20, self.h-77
        self.label(x,y,">",WHITE,20,True,tag="prompt")
        if self.activity:
            spin = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"[int(monotonic()*10)%10]
            self.label(x+25,y,spin+"   "+self.activity,ORANGE,tag="prompt")
        elif int(monotonic()*2)%2 == 0 or self.finished:
            self.box(x+26,y-10,10,20,WHITE,tag="prompt")

    def draw_map(self):
        t, m, h = self.trace, self.mid, self.h
        data = t.map
        w = self.w-m-32
        heading = t.map_heading
        self.label(m+23, 142, next(self.wrap(heading,w-20)))
        xs, ys = zip(*data.points.values())
        cx, cy = (min(xs)+max(xs))/2, (min(ys)+max(ys))/2
        ratio = max(.01, math.cos(math.radians(cy)))
        zoom = data.zoom
        if data.focus != self.last_focus:
            self.last_focus = data.focus
            self.camera = monotonic() if data.focus and self.speed <= 2 else None
        if data.focus in data.points:
            amount = 1 if self.camera is None else min(1, (monotonic()-self.camera)/.85)
            eased = amount*amount*(3-2*amount)
            tx,ty = data.points[data.focus]
            cx,cy = cx+(tx-cx)*eased, cy+(ty-cy)*eased
            zoom = 1+(zoom-1)*eased
            if amount < 1:
                self.win.after(35, self.refresh_map)
            else:
                self.camera = None
        self.label(m+39,172,f"{abs(cy):.2f} {'N' if cy>=0 else 'S'}     {abs(cx):.2f} {'E' if cx>=0 else 'W'}",GREY,15)
        self.label(self.w-28,172,t.area.upper()+"   N ^",GREY,15,anchor="e")
        ch = h-365
        c = self.canvas_map
        s = self.scale
        c.place(x=round((m+16)*s),y=round(191*s),width=round(w*s),height=round(ch*s))
        c.delete("all")
        k = min((w-24)/max(.000001,(max(xs)-min(xs))*ratio),(ch-25)/max(.000001,max(ys)-min(ys))) * zoom
        def project(pt):
            return ((w/2+(pt[0]-cx)*k*ratio+data.dx*6)*s, (ch/2+(cy-pt[1])*k+data.dy*6)*s)
        for road in data.roads:
            if len(road)>1:
                c.create_line(*[project(p) for p in road], fill="#292d2f",width=max(1,1.7*s))
        # 分阶段地图只对入选和正在调整的车位着色，避免净空通过的绿色混入第一阶段。
        colors = {} if data.plan else data.screened.copy()
        for i,group in enumerate(data.plan[:data.phase]):
            colors.update(dict.fromkeys(group,COLORS[i]))
        for diff in data.pending[:data.phase]:
            colors.update(dict.fromkeys(diff["remove"],RED))
            colors.update(dict.fromkeys(diff["add"],ORANGE))
        self.positions.clear()
        radius = (2 if len(xs)>800 else 3)*s
        for rid,pt in data.points.items():
            x,y = project(pt)
            if 0 <= x <= w*s and 0 <= y <= ch*s:
                self.positions[rid] = x,y
                background = data.plan and rid not in colors
                r = radius * .6 if background else radius
                c.create_rectangle(x-r,y-r,x+r,y+r, fill=colors.get(rid,"#555d60" if background else "#858989"),
                                   outline="",tags="inactive" if background else "active")
        if data.plan:
            c.tag_raise("active")
        if data.focus in self.positions:
            x,y = self.positions[data.focus]
            c.create_oval(x-13*s,y-13*s,x+13*s,y+13*s,outline=ORANGE,width=2)
            c.create_text(x+24*s,y,text=data.focus,fill=ORANGE,font=self.typeface(16,True),anchor="w")
        if data.plan:
            for i,group in enumerate(data.plan):
                x = m+31+151*i
                color = COLORS[i] if i<data.phase else GREY
                self.box(x,h-161,13,13,color,2)
                self.label(x+20,h-154,f"Phase {i+1}  {len(group)}",WHITE if i<data.phase else GREY,16)
            self.label(self.w-25,h-154,f"Total {sum(map(len,data.plan[:data.phase]))}",WHITE,16,anchor="e")
            self.label(m+31,h-128,"1-3 phases    +/- zoom    arrows pan    0 reset",GREY,15)
        elif data.screened:
            self.label(m+45,h-155,"clear" if t.archived else "eligible",GREEN,16)
            self.label(m+45,h-130,"failed clearance" if t.archived else "excluded",RED,16)
            if data.focus:
                detail = t.grid + " to grid" if t.grid and t.grid_site == data.focus else "E for evidence"
                self.label(m+245,h-151,data.focus+"   "+detail,WHITE,15)
        else:
            self.label(m+31,h-145,"Select a site to inspect its coordinates",GREY,15)

    def refresh_map(self):
        self.dirty = True

    def clear_hint(self):
        if self.hint:
            self.entry.delete(0,"end")
            self.entry.configure(fg=WHITE)
            self.hint = False

    def focus_input(self):
        self.clear_hint()
        self.expanded = False
        self.dirty = True
        self.win.after_idle(self.entry.focus_set)

    def focus_details(self):
        self.pane = "right"
        self.c.focus_set()
        if not self.entry.get():
            self.hint = True
            self.entry.configure(fg="#737374")
            self.entry.insert(0,"Ask a follow-up" if self.folder else "Type /help for commands")

    def send(self, event=None):
        if self.hint:
            self.focus_input()
            return "break"
        value = self.entry.get()
        self.entry.delete(0,"end")
        self.submit(value)
        return "break"

    def select_point(self,event):
        if not self.positions:
            return
        rid = min(self.positions, key=lambda name: math.dist(self.positions[name],(event.x,event.y)))
        if math.dist(self.positions[rid],(event.x,event.y)) < 14:
            self.trace.inspect(rid)
            self.follow, self.tab, self.dirty = False, "m", True
            self.focus_details()

    def wheel(self,event):
        left = event.widget != self.canvas_map and event.x < self.mid*self.scale
        key = "a" if left else self.tab
        if key=="m":
            self.navigate("plus" if event.delta>0 else "minus")
        else:
            self.offsets[key] = self.offsets.get(key,0) + (75 if left else 3)*(1 if event.delta>0 else -1)
            self.dirty = True

    def click(self,event):
        x,y = event.x/self.scale,event.y/self.scale
        self.focus_details()
        if y<37:
            left = x < self.mid
            dx = x if left else x-self.mid
            if 180<=dx<218:
                if left:
                    self.navigate("f")
                elif self.expanded:
                    self.navigate("f")
                else:
                    self.navigate("a")
            elif left and x<self.mid-56:
                self.focus_input()
            else:
                menu=tk.Menu(self.win,tearoff=False)
                for key,title in TABS.items():
                    menu.add_command(label=title+"    "+key.upper(),command=lambda k=key:self.navigate(k))
                menu.add_command(label="Follow    A",command=lambda:self.navigate("a"))
                menu.add_command(label="Commands",command=lambda:self.submit("/help"))
                menu.tk_popup(event.x_root,event.y_root)
        elif x<self.mid:
            self.pane = "left"
            if y>self.h-124:
                if x>self.mid-75 and y>self.h-80:
                    self.send()
                    return
                elif x<60 and y>self.h-80:
                    self.submit("/help")
                self.focus_input()
        elif y>self.h-104:
            self.focus_input()

    def key(self,event):
        k = event.keysym.lower()
        if k=="escape":
            self.focus_details()
        elif k=="tab":
            self.pane = "left" if self.pane=="right" and not self.expanded else "right"
            self.c.focus_set()
        elif event.widget is self.entry:
            return
        elif k=="q":
            self.win.destroy()
        elif k in ("return","slash"):
            self.focus_input()
            if k=="slash":
                self.entry.insert(0,"/")
        elif k in ("prior","next"):
            key = "a" if self.pane=="left" else self.tab
            self.offsets[key] = self.offsets.get(key,0) + (250 if key=="a" else 10)*(1 if k=="prior" else -1)
            self.dirty = True
        else:
            self.navigate("equals_sign" if k=="equal" else k)
        return "break"
