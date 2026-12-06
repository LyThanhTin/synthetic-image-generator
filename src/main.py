"""Interactive scene preview: YAML scene -> cached CPU assets -> GPU meshes -> GLSL."""
import argparse, sys
from pathlib import Path
from src.assets.loaders import load_obj, load_ply

ROOT=Path(__file__).resolve().parents[1]

def parse_args():
    p=argparse.ArgumentParser(description="Synthetic Image Generator - scene preview")
    p.add_argument("--scene",default="config/demo_scene.yaml",help="YAML scene file")
    p.add_argument("--model",help="Preview one OBJ/PLY model instead of a scene")
    p.add_argument("--random",action="store_true",help="Generate a deterministic random scene")
    p.add_argument("--count",type=int,default=8,help="Number of instances in random mode")
    p.add_argument("--seed",type=int,default=7,help="Random scene seed")
    p.add_argument("--generate",action="store_true",help="Generate dataset files using off-screen OpenGL")
    p.add_argument("--output",default="data/generated",help="Dataset output directory")
    p.add_argument("--samples",type=int,default=1,help="Number of generated scenes")
    p.add_argument("--width",type=int,default=640,help="Output image width")
    p.add_argument("--height",type=int,default=480,help="Output image height")
    p.add_argument("--vary", action="store_true", help="Vary camera, background and lighting reproducibly across samples")
    p.add_argument("--editor", action="store_true", help="Launch the interactive OpenGL scene editor")
    return p.parse_args()

def create_window(width=1280,height=720):
    # Keep GLFW lazy-loaded for --help/--ui, but import it before creating a preview window.
    import glfw
    if not glfw.init(): raise RuntimeError("GLFW initialization failed")
    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR,3); glfw.window_hint(glfw.CONTEXT_VERSION_MINOR,3)
    glfw.window_hint(glfw.OPENGL_PROFILE,glfw.OPENGL_CORE_PROFILE)
    if sys.platform=="darwin": glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT,glfw.TRUE)
    window=glfw.create_window(width,height,"Synthetic Image Generator - Scene Preview",None,None)
    if not window: glfw.terminate(); raise RuntimeError("Could not create OpenGL 3.3 Core window")
    glfw.make_context_current(window); glfw.swap_interval(1); return window

def read_mesh(path):
    suffix=path.suffix.lower()
    if suffix==".obj": return load_obj(path)
    if suffix==".ply": return load_ply(path)
    raise ValueError(f"Unsupported model format: {path.suffix}")

def main():
    args=parse_args()
    if args.editor:
        from src.editor.editor import SceneEditor
        SceneEditor(scene_path=args.scene).run()
        return
    if args.generate:
        from src.dataset.generator import generate_dataset
        generate_dataset(scene_path=args.scene if not args.random and not args.model else None,
                         output=args.output, samples=args.samples, width=args.width, height=args.height,
                         seed=args.seed, count=args.count, vary=args.vary)
        return
    # Import graphics dependencies only after argument parsing so --help and --ui
    # remain available even before OpenGL packages/context are initialized.
    import glfw
    from OpenGL import GL
    from src.renderer.gpu_mesh import GPUMesh
    from src.renderer.math3d import look_at, perspective
    from src.renderer.renderer import Renderer
    from src.renderer.background import BackgroundRenderer
    from src.scene import load_scene, make_random_scene

    if args.model:
        model=Path(args.model); model=model if model.is_absolute() else ROOT/model
        scene=make_random_scene([model],count=1,seed=args.seed)
        scene.objects[0].transform.position=(0,0,0); scene.objects[0].transform.scale=(1,1,1)
    elif args.random:
        scene=make_random_scene([ROOT/"assets/models/cube.obj",ROOT/"assets/models/cube.ply"],count=args.count,seed=args.seed)
    else:
        scene=load_scene(ROOT/args.scene if not Path(args.scene).is_absolute() else args.scene)
    # Resolve paths relative to repository root, then load each unique asset once.
    asset_cache={}
    for obj in scene.objects:
        path=Path(obj.model_path); path=path if path.is_absolute() else ROOT/path
        if not path.exists(): raise FileNotFoundError(path)
        key=str(path.resolve())
        if key not in asset_cache: asset_cache[key]=read_mesh(path)
        obj.metadata["_resolved_model_path"]=key
    window=create_window(); renderer=None; background_renderer=None; gpu_cache={}
    pitch,yaw,zoom=-12.0,20.0,float(scene.camera.get("position",[0,0,8])[2])
    try:
        print(f"OpenGL: {GL.glGetString(GL.GL_VERSION).decode()}")
        print(f"Scene: {scene.name} | instances={len(scene.objects)} | unique assets={len(asset_cache)}")
        renderer=Renderer()
        background_renderer=BackgroundRenderer()
        for key,mesh_data in asset_cache.items(): gpu_cache[key]=GPUMesh(mesh_data)
        def on_key(w,key,_sc,action,_mods):
            nonlocal pitch,yaw,zoom
            if action not in (glfw.PRESS,glfw.REPEAT): return
            if key==glfw.KEY_ESCAPE: glfw.set_window_should_close(w,True)
            elif key==glfw.KEY_LEFT: yaw-=5
            elif key==glfw.KEY_RIGHT: yaw+=5
            elif key==glfw.KEY_UP: pitch=min(85,pitch+5)
            elif key==glfw.KEY_DOWN: pitch=max(-85,pitch-5)
            elif key in (glfw.KEY_EQUAL,glfw.KEY_KP_ADD): zoom=max(2,zoom-.25)
            elif key in (glfw.KEY_MINUS,glfw.KEY_KP_SUBTRACT): zoom=min(30,zoom+.25)
            elif key==glfw.KEY_R: pitch,yaw,zoom=-12,20,8
        glfw.set_key_callback(window,on_key)
        while not glfw.window_should_close(window):
            glfw.poll_events(); width,height=glfw.get_framebuffer_size(window)
            if not width or not height: continue
            GL.glViewport(0,0,width,height)
            bg=scene.background_color; GL.glClearColor(*bg)
            GL.glClear(GL.GL_COLOR_BUFFER_BIT|GL.GL_DEPTH_BUFFER_BIT)
            background_renderer.set_environment(scene.environment, args.scene)
            background_renderer.draw(width, height, scene.environment)
            projection=perspective(float(scene.camera.get("fov",45)),width/height,.1,100)
            view=look_at((0,0,zoom),(0,0,0))
            for obj in scene.visible_objects():
                key=obj.metadata["_resolved_model_path"]
                renderer.render(gpu_cache[key], projection, view @ obj.transform.matrix(),
                                material=obj.metadata.get("material", {}), lighting=scene.lighting)
            glfw.swap_buffers(window)
    finally:
        for mesh in gpu_cache.values(): mesh.release()
        if background_renderer: background_renderer.release()
        if renderer: renderer.release()
        glfw.destroy_window(window); glfw.terminate()

if __name__=="__main__": main()
