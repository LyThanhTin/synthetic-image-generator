"""Small OpenGL editor panel rendered with Pillow + OpenGL (no GUI framework)."""
import ctypes
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from OpenGL import GL

VERTEX_SHADER = """#version 330 core
layout(location=0) in vec2 position;
layout(location=1) in vec2 texcoord;
out vec2 uv;
void main(){ uv=texcoord; gl_Position=vec4(position,0.0,1.0); }
"""
FRAGMENT_SHADER = """#version 330 core
in vec2 uv;
uniform sampler2D panel_texture;
out vec4 color;
void main(){ color=texture(panel_texture,uv); }
"""


class EditorOverlay:
    WIDTH = 780
    PANEL_WIDTH = 390
    HEIGHT = 900

    def __init__(self):
        # Bundle a consistent, readable geometric UI font so Windows machines do
        # not silently fall back to different system fonts.
        font_dir = Path(__file__).resolve().parents[2] / "assets" / "fonts"
        regular_path = font_dir / "CourierPrime-Regular.ttf"
        bold_path = font_dir / "CyberformDemo-Oblique.otf"
        try:
            self.font = ImageFont.truetype(str(regular_path), 15)
            self.font_bold = ImageFont.truetype(str(bold_path), 16)
            self.font_small = ImageFont.truetype(str(regular_path), 14)
        except OSError:
            self.font = ImageFont.load_default()
            self.font_bold = self.font
            self.font_small = self.font
        self.program = self._program()
        self.texture = GL.glGenTextures(1)
        self.vao = GL.glGenVertexArrays(1)
        self.vbo = GL.glGenBuffers(1)
        GL.glBindVertexArray(self.vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, 4 * 4 * 4, None, GL.GL_DYNAMIC_DRAW)
        GL.glEnableVertexAttribArray(0)
        GL.glVertexAttribPointer(0, 2, GL.GL_FLOAT, False, 16, ctypes.c_void_p(0))
        GL.glEnableVertexAttribArray(1)
        GL.glVertexAttribPointer(1, 2, GL.GL_FLOAT, False, 16, ctypes.c_void_p(8))
        GL.glBindVertexArray(0)
        GL.glUseProgram(self.program)
        GL.glUniform1i(GL.glGetUniformLocation(self.program, "panel_texture"), 0)
        GL.glUseProgram(0)
        self.hitboxes = []
        self.scroll_offset = 0
        self._upload(self._build_image([], None, {}, "Ready", {}, (0.05, 0.07, 0.1, 1.0)))

    def _program(self):
        shaders = []
        for kind, source in ((GL.GL_VERTEX_SHADER, VERTEX_SHADER), (GL.GL_FRAGMENT_SHADER, FRAGMENT_SHADER)):
            shader = GL.glCreateShader(kind)
            GL.glShaderSource(shader, source)
            GL.glCompileShader(shader)
            if not GL.glGetShaderiv(shader, GL.GL_COMPILE_STATUS):
                log = GL.glGetShaderInfoLog(shader).decode("utf-8", errors="replace")
                raise RuntimeError(f"Editor UI shader compilation failed: {log}")
            shaders.append(shader)
        program = GL.glCreateProgram()
        for shader in shaders:
            GL.glAttachShader(program, shader)
        GL.glLinkProgram(program)
        for shader in shaders:
            GL.glDeleteShader(shader)
        if not GL.glGetProgramiv(program, GL.GL_LINK_STATUS):
            raise RuntimeError(GL.glGetProgramInfoLog(program).decode("utf-8", errors="replace"))
        return program

    def _build_image(self, objects, selected_index, lighting, status, camera, background, mode="scene", gen=None, preview_mode="lit", environment=None, normalize_imports=True):
        # Deep navy gradient with restrained scanline/grid accents: Cybercore Y2K, not visual clutter.
        image = Image.new("RGBA", (self.WIDTH, self.HEIGHT), (7, 13, 31, 250))
        draw = ImageDraw.Draw(image)
        for yy in range(self.HEIGHT):
            t = yy / max(1, self.HEIGHT - 1)
            draw.line((0, yy, self.WIDTH, yy),
                      fill=(int(8 + 5*t), int(15 + 7*t), int(35 + 17*t), 250))
        self.hitboxes = []
        gen = gen or {}
        environment = environment or {"mode":"solid","preset":"blue_sky","fit":"cover"}

        def text(x, y, value, fill=(224, 235, 248, 255), font=None, max_width=None):
            # Keep every label inside its own 390 px panel. Long paths/status text
            # are shortened rather than drawing over neighboring controls.
            font = font or self.font
            value = str(value).replace("\n", " ")
            panel_right = 378 if x < 390 else 768
            limit = max_width if max_width is not None else max(8, panel_right - x)
            if draw.textlength(value, font=font) > limit:
                ellipsis = "…"
                while value and draw.textlength(value + ellipsis, font=font) > limit:
                    value = value[:-1]
                value = value.rstrip() + ellipsis
            draw.text((x, y), value, font=font, fill=fill)

        def heading(x, y, value):
            # Compact section label with a luminous cyan marker and thin technical rule.
            draw.rounded_rectangle((x+14, y+2, x+18, y+18), radius=2, fill=(0, 220, 255, 255))
            text(x+27, y, value.upper(), (107, 222, 255, 255), self.font_bold)
            draw.line((x+14, y+24, x+376, y+24), fill=(38, 91, 142, 255), width=1)
            draw.line((x+14, y+25, x+92, y+25), fill=(35, 154, 255, 210), width=2)

        def button(x, y, w, h, label, action, fill=(20, 55, 94, 255)):
            draw.rounded_rectangle((x, y, x+w, y+h), radius=6, fill=fill, outline=(40, 151, 224, 255), width=1)
            draw.line((x+7, y+1, x+w-7, y+1), fill=(107, 219, 255, 110), width=1)
            button_font = self.font_small if w < 100 or len(label) > 16 else self.font
            while len(label) > 3 and draw.textlength(label, font=button_font) > w-14:
                label = label[:-2].rstrip() + "…"
                if draw.textlength(label, font=button_font) <= w-14:
                    break
            bbox = draw.textbbox((0, 0), label, font=button_font)
            tw, th = bbox[2]-bbox[0], bbox[3]-bbox[1]
            text(x+(w-tw)//2, y+(h-th)//2-1, label, font=button_font, max_width=w-10)
            self.hitboxes.append((x, y, x+w, y+h, action))

        draw.rectangle((0, 0, self.WIDTH, 48), fill=(13, 30, 66, 255))
        draw.line((0, 47, self.WIDTH, 47), fill=(25, 154, 255, 255), width=2)
        # Small Y2K pixel motif in the title bar.
        for gx in range(5):
            for gy in range(3):
                if (gx + gy) % 2 == 0:
                    draw.rectangle((350+gx*7, 10+gy*7, 353+gx*7, 13+gy*7), fill=(35, 174, 255, 190))
        text(16, 7, "SYNTHETIC IMAGE GENERATOR", (157, 229, 255, 255))
        text(16, 28, f"{len(objects)} OBJECTS  /  OPENGL WORKSPACE", (137, 174, 211, 255))
        button(405, 10, 105, 27, "SCENE MODE", ("mode", "scene"), (13, 105, 170, 255) if mode == "scene" else (20,48,82,255))
        button(520, 10, 140, 27, "GENERATE MODE", ("mode", "generate"), (13, 105, 170, 255) if mode == "generate" else (20,48,82,255))
        draw.rectangle((0, 49, 389, 899), fill=(8, 18, 39, 228))
        draw.rectangle((390, 49, 779, 899), fill=(9, 20, 44, 228))
        draw.line((389, 49, 389, 899), fill=(32, 117, 184, 255), width=2)
        draw.line((391, 49, 391, 899), fill=(22, 63, 108, 255), width=1)

        if mode == "scene":
            # LEFT: scene and object management
            heading(0, 58, "SCENE HIERARCHY")
            self.scroll_offset = max(0, min(self.scroll_offset, max(0, len(objects)-7)))
            visible_count = min(7, max(0, len(objects)-self.scroll_offset))
            for row in range(visible_count):
                index = self.scroll_offset + row
                obj = objects[index]
                y = 86 + row*29
                active = index == selected_index
                draw.rounded_rectangle((14, y, 376, y+25), radius=5,
                    fill=(14, 69, 112, 255) if active else (11, 27, 51, 255),
                    outline=(37, 174, 242, 255) if active else (24, 65, 104, 255), width=1)
                text(22, y+7, f"{obj.name[:25]}  #{obj.instance_id}")
                button(324, y+2, 46, 21, "ON" if obj.visible else "OFF", ("visibility", index),
                       (8, 117, 123, 255) if obj.visible else (112, 54, 86, 255))
                self.hitboxes.append((14, y, 320, y+25, ("select", index)))
            button(14, 297, 78, 24, "UP", ("hierarchy_scroll", -1))
            button(100, 297, 78, 24, "DOWN", ("hierarchy_scroll", 1))
            text(190, 304, f"{self.scroll_offset+1 if objects else 0}-{self.scroll_offset+visible_count}/{len(objects)}", (119, 163, 202, 255))
            button(14, 331, 110, 27, "IMPORT", ("import",), (13, 91, 159, 255))
            button(132, 331, 105, 27, "DUPLICATE", ("duplicate",))
            button(245, 331, 125, 27, "RENAME (F2)", ("rename",))
            button(14, 361, 356, 24,
                   "IMPORT NORMALIZATION: AUTO" if normalize_imports else "IMPORT NORMALIZATION: ORIGINAL",
                   ("normalize_toggle",),
                   (8, 111, 129, 255) if normalize_imports else (91, 62, 54, 255))
            selected = objects[selected_index] if objects and selected_index is not None and 0 <= selected_index < len(objects) else None
            heading(0, 390, "OBJECT TRANSFORM")
            if selected:
                text(16, 421, f"{selected.name[:26]} | instance {selected.instance_id}")
                text(16, 441, f"Class: {selected.metadata.get('category_name','Unassigned')} | ID {selected.category_id}", (139, 174, 207, 255))
                for component, label, step, base_y in (("position","Position",0.1,472),("rotation","Rotation",5.0,552)):
                    for axis_index, axis in enumerate("XYZ"):
                        y=base_y+axis_index*25
                        value=getattr(selected.transform,component)[axis_index]
                        text(18,y+6,f"{label} {axis}: {value:.2f}" if component=="position" else f"{label} {axis}: {value:.1f}")
                        button(290,y,34,22,"-",("transform",component,axis_index,-step))
                        button(332,y,34,22,"+",("transform",component,axis_index,step))
                text(18, 635, f"Scale: {selected.transform.scale[0]:.2f}, {selected.transform.scale[1]:.2f}, {selected.transform.scale[2]:.2f}")
                button(290, 629, 34, 22, "-", ("scale", -0.05)); button(332,629,34,22,"+",("scale",0.05))
                button(14, 665, 112, 26, "DELETE", ("delete",), (132, 43, 76, 255))
                button(136, 665, 112, 26, "RESET TRS", ("reset_transform",))
                button(14, 694, 356, 26, "IMPORT TEXTURE...", ("import_texture",), (13, 91, 159, 255))
                heading(0, 726, "MATERIAL")
                material=selected.metadata.get("material",{})
                color=list(material.get("color",[0.75,0.78,0.86])); color=(color+[1,1,1])[:3]
                for row,(label,idx) in enumerate((("Red",0),("Green",1),("Blue",2))):
                    y=754+row*25; text(18,y+5,f"{label}: {float(color[idx]):.2f}")
                    button(290,y,34,22,"-",("material_color",idx,-0.05)); button(332,y,34,22,"+",("material_color",idx,0.05))
                text(18, 834, f"Pattern: {material.get('pattern','solid')}")
                button(290, 827, 80, 24, "CYCLE", ("material_pattern",))
            else:
                text(18, 427, "Import an OBJ/PLY model to begin.", (139, 174, 207, 255))
            button(14, 862, 356, 22, "SAVE SCENE", ("save",), (8, 111, 129, 255))

            # RIGHT: scene-wide settings. Spacing is deliberately generous so
            # shortcuts, file actions and status never collide at 900 px height.
            heading(390, 58, "SCENE SETTINGS")
            for row,key in enumerate(("ambient","diffuse","specular")):
                y=94+row*39; text(408,y+7,f"{key.title()}: {float(lighting.get(key,0)):.2f}")
                button(680,y,34,25,"-",("light",key,-0.05)); button(722,y,34,25,"+",("light",key,0.05))
            heading(390, 225, "CAMERA")
            text(408, 260, f"Field of view: {float(camera.get('fov',45)):.1f} deg")
            button(680, 253, 34, 25, "-", ("camera_fov",-2.0)); button(722,253,34,25,"+",("camera_fov",2.0))
            heading(390, 315, "ENVIRONMENT BACKGROUND")
            bg_rgb=tuple(max(0,min(255,int(float(v)*255))) for v in background[:3])
            draw.rounded_rectangle((410,350,454,382),radius=5,fill=(*bg_rgb,255),outline=(150,170,190,255))
            mode_label = "IMAGE" if environment.get("mode") == "image" else "SOLID COLOR"
            text(466, 357, f"Mode: {mode_label}", (183, 211, 235, 255), self.font_small)
            preset_label = str(environment.get("preset", "blue_sky")).replace("_", " ").title()
            button(408, 392, 160, 30, "MODE: " + mode_label, ("background_mode_cycle",))
            button(578, 392, 170, 30, "NEXT: " + preset_label[:12].upper(), ("background_preset_cycle",))
            button(408, 430, 210, 30, "IMPORT IMAGE...", ("background_import",), (13,91,159,255))
            button(628, 430, 120, 30, str(environment.get("fit", "cover")).upper(), ("background_fit_cycle",))
            text(408, 470, "Masks & depth stay object-only.", (139, 174, 207, 255), self.font_small)
            heading(390, 505, "RENDER PREVIEW")
            preview_label = "TEXTURE PREVIEW" if preview_mode == "texture" else "LIT PREVIEW"
            button(408, 535, 340, 34, preview_label + "  |  TOGGLE", ("preview_mode",), (13,105,150,255) if preview_mode == "texture" else (31,91,121,255))
            text(408, 578, "Texture: raw albedo, no lighting or tint.", (139, 174, 207, 255), self.font_small)
            heading(390, 610, "VIEWPORT SHORTCUTS")
            for i,line in enumerate(("7: Translate | 8/R: Rotate | 9: Scale", "G: Toggle gizmo | F: Focus selected", "Shift+D: Duplicate | F2: Rename", "Ctrl+Z / Ctrl+Y: Undo / Redo", "Drag OBJ/PLY files into viewport")):
                text(408, 640+i*20, line, (183, 211, 235, 255), self.font_small)
            button(408, 752, 160, 28, "OPEN YAML...", ("open_yaml",), (31,91,121,255))
            button(578, 752, 170, 28, "SAVE AS...", ("save_as",), (31,91,121,255))
            button(408, 790, 340, 32, "EXPORT CURRENT SCENE", ("export",), (31,91,121,255))
            text(408, 865, status[:70], (139, 174, 207, 255), self.font_small)
        else:
            heading(0, 58, "GENERATION SOURCE")
            random_mode=bool(gen.get("random_mode",False))
            button(14, 92, 160, 32, "YAML SCENE" if random_mode else "YAML SCENE", ("gen_source","yaml"), (8, 111, 129, 255) if not random_mode else (17, 45, 79, 255))
            button(184, 92, 186, 32, "RANDOM MODELS" if random_mode else "RANDOM MODELS", ("gen_source","random"), (8, 111, 129, 255) if random_mode else (17, 45, 79, 255))
            text(18, 145, f"Scene: {str(gen.get('scene_path','config/demo_scene.yaml'))[:43]}", (183, 211, 235, 255))
            button(14, 170, 356, 30, "BROWSE YAML SCENE...", ("browse_scene",))
            text(18, 226, f"Models selected: {len(gen.get('model_paths',[]))}", (183, 211, 235, 255))
            button(14, 250, 356, 30, "ADD OBJ/PLY MODELS...", ("browse_models",))
            text(18, 310, "RANDOM SCENE OBJECT COUNT", (106,220,255,255))
            text(18, 345, f"Instances: {gen.get('count',8)}")
            button(290, 338, 34, 26, "-", ("gen_value","count",-1)); button(332,338,34,26,"+",("gen_value","count",1))
            text(18, 390, "OUTPUT SETTINGS", (106,220,255,255))
            text(18, 422, f"Samples: {gen.get('samples',20)}")
            button(290,415,34,26,"-",("gen_value","samples",-1)); button(332,415,34,26,"+",("gen_value","samples",1))
            text(18, 463, f"Resolution: {gen.get('width',640)} x {gen.get('height',480)}")
            button(220, 456, 34, 26, "W-", ("gen_value","width",-1)); button(260,456,34,26,"W+",("gen_value","width",1))
            button(300, 456, 34, 26, "H-", ("gen_value","height",-1)); button(340,456,30,26,"H+",("gen_value","height",1))
            text(18, 505, f"Seed: {gen.get('seed',42)}")
            button(290,498,34,26,"-",("gen_value","seed",-1)); button(332,498,34,26,"+",("gen_value","seed",1))
            button(14, 548, 170, 30, "VARY: ON" if gen.get('vary',True) else "VARY: OFF", ("gen_toggle","vary"), (8, 111, 129, 255) if gen.get('vary',True) else (91,62,54,255))
            text(18, 604, f"Output: {str(gen.get('output','data/generated'))[:42]}", (183, 211, 235, 255))
            button(14, 630, 356, 30, "CHOOSE OUTPUT FOLDER...", ("browse_output",))
            heading(390, 58, "SCENE PREVIEW")
            preview_name = gen.get("preview_name", "No preview loaded")
            preview_count = gen.get("preview_count", 0)
            text(408, 98, str(preview_name), (183, 211, 235, 255))
            text(408, 128, f"Preview objects: {preview_count}", (139, 174, 207, 255))
            button(408, 158, 340, 30, "REGENERATE PREVIEW", ("preview_refresh",), (31,91,121,255))
            text(408, 202, "Orbit: left-drag | Pan: right-drag | Zoom: scroll", (139, 174, 207, 255), self.font_small)
            heading(390, 245, "GENERATION SUMMARY")
            source="Random placement from selected models" if random_mode else "Saved YAML scene configuration"
            text(408, 282, source, (183, 211, 235, 255), self.font_small)
            text(408, 315, f"Samples: {gen.get('samples',20)}")
            text(408, 345, f"Image size: {gen.get('width',640)} x {gen.get('height',480)}")
            text(408, 375, f"Seed: {gen.get('seed',42)} | Variation: {'ON' if gen.get('vary',True) else 'OFF'}")
            if random_mode:
                text(408, 405, f"Random object count: {gen.get('count',8)}")
            text(408, 435, f"Output folder: {gen.get('output','data/generated')}", (139, 174, 207, 255), self.font_small)
            heading(390, 500, "RUN DATASET GENERATION")
            button(408, 545, 340, 56, "GENERATE DATASET", ("generate",), (31,91,121,255))
            text(408, 625, "OpenGL capture + annotation pipeline", (183, 211, 235, 255), self.font_small)
            text(408, 648, "RGB, masks, depth, boxes, COCO and YOLO.", (183, 211, 235, 255), self.font_small)
            text(408, 710, status[:70], (139, 174, 207, 255), self.font_small)
            button(408, 790, 340, 38, "BACK TO SCENE MODE", ("mode","scene"))
        draw.rectangle((0, 887, self.WIDTH, 899), fill=(8, 22, 47, 245))
        draw.line((0, 887, self.WIDTH, 887), fill=(27, 117, 180, 255), width=1)
        return image

    def _upload(self, image):
        pixels = np.ascontiguousarray(np.flipud(np.asarray(image, dtype=np.uint8)))
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.texture)
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, self.WIDTH, self.HEIGHT, 0,
                        GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, pixels)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)

    def refresh(self, objects, selected_index, lighting, status, camera, background, mode="scene", gen=None, preview_mode="lit", environment=None, normalize_imports=True):
        self._upload(self._build_image(objects, selected_index, lighting, status, camera, background, mode, gen, preview_mode, environment, normalize_imports))

    def draw(self, framebuffer_width, framebuffer_height):
        panel_w = min(self.PANEL_WIDTH, framebuffer_width // 2)
        old_depth, old_blend = GL.glIsEnabled(GL.GL_DEPTH_TEST), GL.glIsEnabled(GL.GL_BLEND)
        GL.glDisable(GL.GL_DEPTH_TEST); GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        GL.glUseProgram(self.program); GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.texture); GL.glBindVertexArray(self.vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo)
        # Draw the left and right control panels, leaving the viewport unobstructed in the middle.
        for side in (0, 1):
            x0 = -1.0 if side == 0 else 1.0 - 2.0 * panel_w / max(framebuffer_width, 1)
            x1 = -1.0 + 2.0 * panel_w / max(framebuffer_width, 1) if side == 0 else 1.0
            u0, u1 = (0.0, 0.5) if side == 0 else (0.5, 1.0)
            quad = np.array([[x0,-1.0,u0,0.0],[x1,-1.0,u1,0.0],[x0,1.0,u0,1.0],[x1,1.0,u1,1.0]],dtype=np.float32)
            GL.glBufferSubData(GL.GL_ARRAY_BUFFER, 0, quad); GL.glDrawArrays(GL.GL_TRIANGLE_STRIP,0,4)
        GL.glBindVertexArray(0); GL.glUseProgram(0)
        if old_depth: GL.glEnable(GL.GL_DEPTH_TEST)
        if not old_blend: GL.glDisable(GL.GL_BLEND)

    def action_at(self, x, y):
        for x0, y0, x1, y1, action in reversed(self.hitboxes):
            if x0 <= x <= x1 and y0 <= y <= y1:
                return action
        return None

    def release(self):
        GL.glDeleteTextures(1, [self.texture])
        GL.glDeleteBuffers(1, [self.vbo])
        GL.glDeleteVertexArrays(1, [self.vao])
        GL.glDeleteProgram(self.program)
