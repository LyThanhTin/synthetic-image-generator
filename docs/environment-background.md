# Environment Background

The scene supports a visual 2D image background rendered behind 3D geometry.

## Editor controls

In Scene Mode, the environment controls allow you to:

- Switch between `Solid` and `Image` background modes.
- Cycle through built-in image presets.
- Import a custom background image.
- Switch between `Cover` and `Stretch` image fitting.

Built-in presets:

- Blue Sky
- Cloudy Sky
- Sunset
- Mountain
- Space
- Studio

Supported custom image formats: PNG, JPG/JPEG, BMP, and TGA, subject to Pillow decoder support.

## Scene YAML

```yaml
scene:
  background_color: [0.08, 0.10, 0.14, 1.0]
  environment:
    mode: image          # solid | image
    preset: blue_sky     # blue_sky, cloudy_sky, sunset, mountain, space, studio, custom
    image_path: null     # optional custom absolute or scene-relative path
    fit: cover           # cover | stretch
```

- `solid` uses `background_color`.
- `image` uses a built-in preset when `image_path` is null, otherwise it loads the custom image.
- `cover` preserves aspect ratio and crops the excess.
- `stretch` fills the viewport without preserving aspect ratio.
- Custom image paths are stored in the scene YAML. Keep the image at that path when reopening the scene.

## Rendering and ground truth

The image is rendered in the RGB pass behind scene geometry. It does not write depth and is not included in instance IDs, per-instance masks, bounding boxes, or object annotations.

For depth output, background pixels remain zero. The environment image does not illuminate objects; it is a visual background, not an HDRI, skybox, or image-based lighting system.
