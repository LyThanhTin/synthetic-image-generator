"""OpenGL translate gizmo and screen-space axis math."""
import ctypes
import numpy as np
try:
    from OpenGL import GL
except ImportError:  # Keep the projection math testable without a graphics runtime.
    GL = None

AXES = ((np.array([1.,0.,0.]), (1.,.18,.16)), (np.array([0.,1.,0.]), (.2,.95,.35)), (np.array([0.,0.,1.]), (.2,.55,1.)))
VS = '''#version 330 core
layout(location=0) in vec3 p; layout(location=1) in vec3 c;
uniform mat4 projection; uniform mat4 view; out vec3 color;
void main(){color=c; gl_Position=projection*view*vec4(p,1.0);}'''
FS = '''#version 330 core
in vec3 color; out vec4 fragColor; void main(){fragColor=vec4(color,1.0);}'''

def project_world(point, projection, view, width, height):
    clip=np.asarray(projection,dtype=float)@np.asarray(view,dtype=float)@np.array([*point,1.])
    if clip[3] <= 1e-8: return None
    n=clip[:3]/clip[3]
    if not np.all(np.isfinite(n)): return None
    return np.array([(n[0]+1)*width*.5,(1-n[1])*height*.5])

def pick_axis(cursor, origin, projection, view, width, height, axis_length=1., threshold=14.):
    start=project_world(origin,projection,view,width,height)
    if start is None: return None
    best=None
    for i,(direction,_color) in enumerate(AXES):
        end=project_world(np.asarray(origin)+direction*axis_length,projection,view,width,height)
        if end is None: continue
        v=end-start; denom=float(v@v)
        if denom<1e-6: continue
        t=float((np.asarray(cursor)-start)@v/denom)
        if t<.05 or t>1.15: continue
        d=float(np.linalg.norm(np.asarray(cursor)-(start+np.clip(t,0,1)*v)))
        if d<=threshold and (best is None or d<best[0]): best=(d,i,v)
    return (best[1],best[2]) if best else None

def drag_axis_delta(mouse_delta, projected_axis, axis_length=1.):
    v=np.asarray(projected_axis,dtype=float); denom=float(v@v)
    return 0. if denom<1e-8 else float(np.asarray(mouse_delta,dtype=float)@v/denom*axis_length)


def pick_rotation_ring(cursor, origin, projection, view, width, height, radius=0.9, threshold=10.):
    """Pick the closest projected point on one of three world-space rotation rings."""
    best = None
    t = np.linspace(0.0, 2.0*np.pi, 96, endpoint=False)
    basis = ((1, 2), (0, 2), (0, 1))
    for axis, (u, v) in enumerate(basis):
        points = []
        for angle in t:
            p = np.asarray(origin, dtype=float).copy()
            p[u] += radius*np.cos(angle); p[v] += radius*np.sin(angle)
            q = project_world(p, projection, view, width, height)
            if q is not None: points.append(q)
        if len(points) < 3: continue
        points = np.asarray(points)
        distances = np.linalg.norm(points-np.asarray(cursor), axis=1)
        index = int(np.argmin(distances)); distance = float(distances[index])
        if distance <= threshold and (best is None or distance < best[0]):
            best = (distance, axis)
    return best[1] if best else None


def screen_angle(point, center):
    d = np.asarray(point, dtype=float)-np.asarray(center, dtype=float)
    return float(np.arctan2(-d[1], d[0]))

class TranslateGizmo:
    def __init__(self):
        if GL is None:
            raise RuntimeError("PyOpenGL is required to create the translate gizmo")
        shaders=[]
        for kind,src in ((GL.GL_VERTEX_SHADER,VS),(GL.GL_FRAGMENT_SHADER,FS)):
            sh=GL.glCreateShader(kind); GL.glShaderSource(sh,src); GL.glCompileShader(sh)
            if not GL.glGetShaderiv(sh,GL.GL_COMPILE_STATUS): raise RuntimeError(GL.glGetShaderInfoLog(sh).decode())
            shaders.append(sh)
        self.program=GL.glCreateProgram()
        for sh in shaders: GL.glAttachShader(self.program,sh)
        GL.glLinkProgram(self.program)
        for sh in shaders: GL.glDeleteShader(sh)
        if not GL.glGetProgramiv(self.program,GL.GL_LINK_STATUS): raise RuntimeError(GL.glGetProgramInfoLog(self.program).decode())
        self.ploc=GL.glGetUniformLocation(self.program,'projection'); self.vloc=GL.glGetUniformLocation(self.program,'view')
        self.vao=GL.glGenVertexArrays(1); self.vbo=GL.glGenBuffers(1)
        GL.glBindVertexArray(self.vao); GL.glBindBuffer(GL.GL_ARRAY_BUFFER,self.vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER,6*6*4,None,GL.GL_DYNAMIC_DRAW)
        GL.glEnableVertexAttribArray(0); GL.glVertexAttribPointer(0,3,GL.GL_FLOAT,False,24,ctypes.c_void_p(0))
        GL.glEnableVertexAttribArray(1); GL.glVertexAttribPointer(1,3,GL.GL_FLOAT,False,24,ctypes.c_void_p(12)); GL.glBindVertexArray(0)
    def draw(self,origin,projection,view,length=1.,mode="translate"):
        rows=[]
        if mode in ("translate", "scale"):
            for axis,color in AXES:
                a=np.asarray(origin,dtype=np.float32); b=a+axis.astype(np.float32)*length
                rows.extend([(*a,*color),(*b,*color)])
        else:
            # Three colored great-circle rings, sampled in the corresponding world planes.
            t=np.linspace(0.0,2.0*np.pi,96,endpoint=True)
            basis=((1,2),(0,2),(0,1))
            for axis,((u,v),_unused) in enumerate(zip(basis,AXES)):
                color=AXES[axis][1]
                points=[]
                for angle in t:
                    p=np.asarray(origin,dtype=np.float32).copy()
                    p[u]+=length*np.cos(angle); p[v]+=length*np.sin(angle)
                    points.append(p)
                for a,b in zip(points[:-1],points[1:]): rows.extend([(*a,*color),(*b,*color)])
        data=np.asarray(rows,dtype=np.float32); depth=GL.glIsEnabled(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_DEPTH_TEST); GL.glUseProgram(self.program)
        GL.glUniformMatrix4fv(self.ploc,1,GL.GL_TRUE,np.asarray(projection,dtype=np.float32)); GL.glUniformMatrix4fv(self.vloc,1,GL.GL_TRUE,np.asarray(view,dtype=np.float32))
        GL.glBindVertexArray(self.vao); GL.glBindBuffer(GL.GL_ARRAY_BUFFER,self.vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER,data.nbytes,data,GL.GL_DYNAMIC_DRAW)
        GL.glLineWidth(3. if mode != "rotate" else 2.)
        GL.glDrawArrays(GL.GL_LINES,0,len(data)); GL.glLineWidth(1.)
        GL.glBindVertexArray(0); GL.glUseProgram(0)
        if not depth: GL.glDisable(GL.GL_DEPTH_TEST)
    def release(self):
        GL.glDeleteBuffers(1,[self.vbo]); GL.glDeleteVertexArrays(1,[self.vao]); GL.glDeleteProgram(self.program)
