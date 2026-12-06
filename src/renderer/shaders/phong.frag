#version 330 core

precision mediump float;

in vec3 normal_interp;
in vec3 vertPos;
in vec3 colorInterp;
in vec3 objectPosition;
in vec2 texcoordInterp;

uniform sampler2D diffuse_texture;
uniform int has_diffuse_texture;
uniform int preview_mode; // 0=lit, 1=raw texture/material preview
uniform vec3 base_color;
uniform int pattern_mode; // 0=solid, 1=checker, 2=stripes
uniform float pattern_scale;
uniform mat3 K_materials;
uniform mat3 I_light;
uniform float shininess;
uniform vec3 light_pos;
uniform float ambient_level;
uniform float diffuse_level;
uniform float specular_level;

out vec4 fragColor;

void main() {
    vec3 N = normalize(normal_interp);
    vec3 L = normalize(light_pos - vertPos);
    vec3 V = normalize(-vertPos);
    vec3 R = reflect(-L, N);

    float diff = max(dot(N, L), 0.0);
    float spec = diff > 0.0 ? pow(max(dot(R, V), 0.0), shininess) : 0.0;

    vec3 source_albedo = has_diffuse_texture == 1
        ? texture(diffuse_texture, texcoordInterp).rgb
        : base_color * colorInterp;

    if (preview_mode == 1) {
        fragColor = vec4(has_diffuse_texture == 1
            ? texture(diffuse_texture, texcoordInterp).rgb
            : base_color, 1.0);
        return;
    }

    float pattern = 1.0;
    vec3 cell = floor(objectPosition * max(pattern_scale, 0.01));
    if (pattern_mode == 1) {
        pattern = mod(cell.x + cell.y + cell.z, 2.0) < 1.0 ? 0.72 : 1.0;
    } else if (pattern_mode == 2) {
        pattern = mod(cell.x + cell.z, 2.0) < 1.0 ? 0.65 : 1.0;
    }

    if (has_diffuse_texture == 1) {
        // Keep the source texture hue/saturation: illumination is a neutral
        // scalar, not a coloured material/light multiplication.
        float ambient_level = clamp(I_light[2][0], 0.0, 1.0);
        float diffuse_level = max(I_light[0][0], 0.0);
        float illumination = clamp(ambient_level + diffuse_level * diff, 0.25, 1.35);
        float specular_level = max(I_light[1][0], 0.0) * spec * 0.12;
        vec3 rgb = source_albedo * illumination + vec3(specular_level);
        fragColor = vec4(clamp(rgb * pattern, 0.0, 1.0), 1.0);
    } else {
        // Untextured models continue to use their base/material and vertex colors.
        vec3 g = vec3(diff, spec, 1.0);
        vec3 rgb = (matrixCompMult(K_materials, I_light) * g) * source_albedo * pattern;
        fragColor = vec4(rgb, 1.0);
    }
}
