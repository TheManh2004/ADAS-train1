"""GLSL cho cảnh 3D. Một hàm chiếu sáng dùng chung cho xe, nhà, mặt đường, cỏ và cây."""

MAX_LAMPS, MAX_SPOTS, MAX_MASKS = 14, 8, 8

SCENE_VERT = """#version 330
uniform mat4 p3d_ModelViewProjectionMatrix, p3d_ModelMatrix;
uniform vec4 p3d_ColorScale;
in vec4 p3d_Vertex; in vec3 p3d_Normal; in vec2 p3d_MultiTexCoord0; in vec4 p3d_Color;
out vec3 wpos, wnormal; out vec2 uv; out vec4 vcolor;
void main() {
    vec4 w = p3d_ModelMatrix * p3d_Vertex;
    wpos = w.xyz;
    wnormal = transpose(inverse(mat3(p3d_ModelMatrix))) * p3d_Normal;
    uv = p3d_MultiTexCoord0;
    vcolor = p3d_Color * p3d_ColorScale;
    gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex;
}
"""

COMMON = """#version 330
#define PI 3.14159265
in vec3 wpos, wnormal; in vec2 uv; in vec4 vcolor;
out vec4 o_color;
uniform vec3 eye, sun_dir, sun_col, fog_col;
uniform float fog_density, wet, night, time;
uniform sampler2D env_map, env_diffuse;
uniform float env_gain, env_lods, env_yaw;
uniform sampler2DShadow shadow_map;
uniform mat4 shadow_mat;
uniform int lamp_count, spot_count, mask_count;
uniform vec4 beam_mask[%d];   // khoảng góc phải tắt
uniform float high_beam;
vec4 mirror = vec4(0.0);       // ảnh soi gương trên đường ướt, a: mức dùng
uniform vec4 lamp_pos[%d];
uniform vec4 spot_pos[%d], spot_dir[%d], spot_col[%d];

vec2 equirect(vec3 d) {
    return vec2(fract((atan(d.x, d.y) + env_yaw) / (2.0 * PI) + 0.5), asin(clamp(d.z, -1.0, 1.0)) / PI + 0.5);
}
float hash(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
}
float fbm(vec2 p) { return 0.5 * noise(p) + 0.25 * noise(p * 2.1 + 7.0) + 0.15 * noise(p * 4.3 + 3.0) + 0.1 * noise(p * 8.7); }

// Hệ trục cho normal map, tính từ đạo hàm màn hình nên không cần tangent trong mô hình.
vec3 bump(vec3 n, vec2 coord, vec3 map, float strength) {
    vec3 dp1 = dFdx(wpos), dp2 = dFdy(wpos);
    vec2 d1 = dFdx(coord), d2 = dFdy(coord);
    vec3 a = cross(dp2, n), b = cross(n, dp1);
    vec3 t = a * d1.x + b * d2.x, bt = a * d1.y + b * d2.y;
    float m = max(dot(t, t), dot(bt, bt));
    if (m < 1e-20) return n;
    float k = inversesqrt(m);
    vec3 v = map * 2.0 - 1.0;
    return normalize(t * k * v.x * strength + bt * k * v.y * strength + n * v.z);
}

float shadow(vec3 n) {
    vec4 p = shadow_mat * vec4(wpos + n * 0.06, 1.0);
    vec3 c = p.xyz * 0.5 + 0.5;
    if (any(lessThan(c, vec3(0.0))) || any(greaterThan(c, vec3(1.0)))) return 1.0;
    float texel = 1.0 / 4096.0, sum = 0.0;
    for (int x = -1; x <= 1; x++) for (int y = -1; y <= 1; y++)
        sum += texture(shadow_map, vec3(c.xy + vec2(x, y) * texel * 1.3, c.z - 0.0006));
    vec2 e = smoothstep(0.42, 0.5, abs(c.xy - 0.5));
    return mix(sum / 9.0, 1.0, max(e.x, e.y));
}

struct Surface { vec3 albedo; vec3 normal; float rough; float metal; float ao; float coat; vec3 glow; };

vec3 direct(Surface s, vec3 v, vec3 l, vec3 f0) {
    vec3 h = normalize(l + v);
    float nl = max(dot(s.normal, l), 0.0), nv = max(dot(s.normal, v), 0.02);
    float nh = max(dot(s.normal, h), 0.0), vh = max(dot(v, h), 0.0);
    float a = max(s.rough * s.rough, 0.004), a2 = a * a;
    float d = nh * nh * (a2 - 1.0) + 1.0;
    float D = a2 / (PI * d * d), k = (s.rough + 1.0) * (s.rough + 1.0) / 8.0;
    float G = 0.25 / ((nl * (1.0 - k) + k) * (nv * (1.0 - k) + k));
    vec3 F = f0 + (1.0 - f0) * pow(1.0 - vh, 5.0);
    return (s.albedo * (1.0 - s.metal) * (1.0 - F) / PI + min(D * G, 60.0) * F) * nl;
}

vec3 sky(vec3 d, float rough) { return textureLod(env_map, equirect(d), sqrt(rough) * env_lods).rgb * env_gain; }

vec3 light(Surface s) {
    vec3 v = normalize(eye - wpos);
    vec3 f0 = mix(vec3(0.04), s.albedo, s.metal);
    float nv = max(dot(s.normal, v), 0.0);
    vec3 c = direct(s, v, sun_dir, f0) * sun_col * shadow(normalize(wnormal));
    // Ánh sáng môi trường lấy từ ảnh bầu trời.
    vec3 r = reflect(-v, s.normal);
    r.z = abs(r.z);
    vec4 q = s.rough * vec4(-1, -0.0275, -0.572, 0.022) + vec4(1, 0.0425, 1.04, -0.04);
    float g = min(q.x * q.x, exp2(-9.28 * nv)) * q.x + q.y;
    vec2 ab = vec2(-1.04, 1.04) * g + q.zw;
    vec3 diffuse = texture(env_diffuse, equirect(s.normal)).rgb * env_gain;
    c += (diffuse * s.albedo * (1.0 - s.metal) + mix(sky(r, s.rough), mirror.rgb, mirror.a) * (f0 * ab.x + ab.y)) * s.ao;
    if (s.coat > 0.0) {  // lớp sơn bóng
        float f = 0.04 + 0.96 * pow(1.0 - nv, 5.0);
        c = mix(c, sky(r, 0.03), f * s.coat);
    }
    for (int i = 0; i < lamp_count; i++) {  // đèn đường chiếu xuống
        vec3 d = lamp_pos[i].xyz - wpos;
        float r2 = dot(d, d);
        if (r2 > 1400.0) continue;
        vec3 l = d / sqrt(r2);
        float cone = smoothstep(0.25, 0.8, l.z), fade = 1.0 - r2 / 1400.0;
        c += direct(s, v, l, f0) * vec3(1.0, 0.82, 0.60) * lamp_pos[i].w * cone * fade * fade / (r2 + 4.0);
    }
    for (int i = 0; i < spot_count; i++) {  // đèn pha: vùng sáng dẹt, cắt ngang ở mép trên
        vec3 d = spot_pos[i].xyz - wpos;
        float r2 = dot(d, d);
        if (r2 > spot_pos[i].w * spot_pos[i].w) continue;
        vec3 l = d / sqrt(r2), fwd = spot_dir[i].xyz;
        vec3 side = normalize(vec3(fwd.y, -fwd.x, 0.0));
        float ahead = dot(-l, fwd), across = dot(-l, side), up = dot(-l, cross(side, fwd));
        if (ahead <= 0.0) continue;
        float beam = exp(-pow(across / 0.42, 2.0)) * smoothstep(spot_dir[i].w, spot_dir[i].w - 0.05, up) * smoothstep(-0.5, -0.02, up);
        float edge = 1.0 - r2 / (spot_pos[i].w * spot_pos[i].w);
        c += direct(s, v, l, f0) * spot_col[i].rgb * beam * edge * edge / (r2 * 0.35 + 45.0);
    }
    if (high_beam > 0.0 && spot_count > 0) {  // chiếu xa của xe mình, chừa các khoảng có xe khác
        vec3 d = spot_pos[0].xyz - wpos;
        float r2 = dot(d, d);
        vec3 l = d / sqrt(r2), fwd = spot_dir[0].xyz, side = normalize(vec3(fwd.y, -fwd.x, 0.0));
        float ahead = dot(-l, fwd), across = dot(-l, side), up = -l.z;
        if (ahead > 0.0 && r2 < 32400.0) {
            float az = atan(across, ahead), open = 1.0;
            for (int i = 0; i < mask_count; i++)
                open *= 1.0 - smoothstep(beam_mask[i].x - 0.012, beam_mask[i].x, az) * (1.0 - smoothstep(beam_mask[i].y, beam_mask[i].y + 0.012, az));
            float beam = exp(-pow(az / 0.48, 2.0)) * smoothstep(0.17, 0.02, up) * smoothstep(-0.3, -0.01, up);
            float edge = 1.0 - r2 / 32400.0;
            c += direct(s, v, l, f0) * vec3(0.96, 0.98, 1.0) * high_beam * open * beam * edge / (r2 * 0.12 + 60.0);
        }
    }
    c += s.glow;
    float dist = length(eye - wpos);
    vec3 haze = mix(fog_col, sun_col * 0.12 + fog_col, pow(max(dot(-v, sun_dir), 0.0), 8.0) * (1.0 - night));
    return mix(haze, c, exp(-pow(dist * fog_density, 1.5)));
}
""" % (MAX_MASKS, MAX_LAMPS, MAX_SPOTS, MAX_SPOTS, MAX_SPOTS)

# Xe, nhà đã gộp lưới (xem baking.py): vật liệu nằm trong từng đỉnh.
BAKED_VERT = SCENE_VERT.replace("void main() {", "in vec4 surface; flat out vec4 surf;\nvoid main() {\n    surf = surface;")
BAKED_FRAG = COMMON + """
uniform sampler2DArray surfaces;
uniform vec4 lights;    // đèn hậu, phanh
uniform float windows;  // độ sáng cửa sổ nhà ban đêm
flat in vec4 surf;
void main() {
    Surface s;
    s.albedo = vcolor.rgb * texture(surfaces, vec3(uv, surf.x)).rgb;
    s.normal = normalize(gl_FrontFacing ? wnormal : -wnormal);
    int part = int(surf.w + 0.001);
    s.rough = clamp(surf.y * mix(1.0, 0.45, wet), 0.04, 1.0);
    s.metal = surf.z;
    s.ao = 1.0;
    s.coat = fract(surf.w + 0.001);
    s.glow = vec3(0.0);
    if (part == 1) s.glow = vec3(1.0, 0.95, 0.82) * (0.25 + night * 5.0);
    if (part == 2) s.glow = vec3(1.0, 0.03, 0.02) * (lights.x * 0.8 + lights.y * 5.0);
    if (part == 3) {  // kính nhà
        vec2 wall = normalize(vec2(-s.normal.y, s.normal.x) + 1e-4);
        vec2 cell = vec2(dot(wpos.xy, wall) / 1.7, wpos.z / 2.4), q = fract(cell);
        float room = hash(floor(cell) + floor(wall * 7.0));
        float on = step(0.62, room) * (0.35 + 1.5 * fract(room * 57.0)) * step(0.08, q.x) * step(q.x, 0.92) * step(0.15, q.y) * step(q.y, 0.9);
        s.albedo *= 0.35; s.rough = 0.08;
        s.glow = vec3(1.0, 0.72, 0.38) * on * night * windows;
    }
    o_color = vec4(light(s), 1.0);
}
"""

# Vật tự dựng (xe máy, người, cọc tiêu, cột đèn, biển báo): màu theo đỉnh, có thể kèm một ảnh.
MODEL_FRAG = COMMON + """
uniform sampler2D p3d_Texture0;
uniform vec4 look;      // độ nhám, lớp bóng, có ảnh, độ phản quang
void main() {
    vec4 base = vcolor;
    if (look.z > 0.5) base *= texture(p3d_Texture0, uv);
    if (base.a < 0.5) discard;
    Surface s = Surface(base.rgb, normalize(gl_FrontFacing ? wnormal : -wnormal), look.x * mix(1.0, 0.45, wet), 0.0, 1.0, look.y, base.rgb * look.w);
    o_color = vec4(light(s), 1.0);
}
"""

# Mặt đường: uv.x = d, uv.y = s (mét). Vạch kẻ được vẽ trong shader nên luôn sắc nét.
ROAD_FRAG = COMMON + """
uniform sampler2D tex_color, tex_normal, tex_arm;
uniform sampler2D reflection; uniform vec2 screen; uniform float mirror_on;
uniform vec4 road;   // nửa bề rộng, bề rộng làn, dải phân cách, lề
float band(float x, float center, float width) {
    float w = max(fwidth(x), 0.001);
    return clamp((width * 0.5 - abs(x - center)) / w + 0.5, 0.0, 1.0) * min(1.0, width / w * 1.5);
}
void main() {
    float d = uv.x, s_ = uv.y;
    vec2 t = uv / 3.2;
    vec3 color = mix(texture(tex_color, t).rgb, texture(tex_color, t * 0.37 + 0.31).rgb, 0.45);
    vec3 arm = texture(tex_arm, t).rgb;
    float opp = -road.x - road.z;                       // mép trong chiều ngược lại
    float in_lane = d > -road.x ? d + road.x : opp - d;  // khoảng cách tới mép trái từng chiều
    bool lanes = in_lane > 0.0 && in_lane < road.x * 2.0;
    float lane_x = fract(in_lane / road.y);
    float tracks = lanes ? exp(-pow((abs(lane_x - 0.5) - 0.24) * 9.0, 2.0)) : 0.0;
    float stain = fbm(vec2(d * 0.7, s_ * 0.05)), patches = fbm(uv * 0.13);
    color *= 0.62 + 0.3 * patches + 0.12 * stain;
    color *= 1.0 - 0.16 * tracks;
    if (!lanes) color = mix(color, color * vec3(1.18, 1.14, 1.05), 0.7);
    // Vết nứt và đường vá
    float crack = smoothstep(0.018, 0.0, abs(noise(uv * vec2(0.5, 0.35) + 9.0) - 0.5)) * step(0.62, noise(uv * 0.05 + 3.0));
    color *= 1.0 - 0.45 * crack;

    float worn = 0.72 + 0.28 * smoothstep(0.25, 0.6, fbm(uv * vec2(5.0, 1.6)));
    float yellow = band(d, -road.x + 0.15, 0.16) + band(d, opp - 0.15, 0.16);
    float white = band(d, road.x - 0.15, 0.16) + band(d, opp - road.x * 2.0 + 0.15, 0.16);
    float dash_w = max(fwidth(s_), 0.001), m = mod(s_, 9.0);
    float dash = clamp(min(m, 3.0 - m) / dash_w + 0.5, 0.0, 1.0);
    dash = mix(dash, 0.33, smoothstep(2.0, 6.0, dash_w));
    for (int i = 1; i < 3; i++) {
        white += band(d, -road.x + road.y * float(i), 0.16) * dash;
        white += band(d, opp - road.y * float(i), 0.16) * dash;
    }
    float paint = clamp(yellow + white, 0.0, 1.0) * worn;
    color = mix(color, yellow > white ? vec3(0.78, 0.5, 0.06) : vec3(0.8), paint);

    Surface s;
    s.albedo = color;
    s.ao = arm.r;
    s.metal = 0.0; s.coat = 0.0; s.glow = vec3(0.0);
    s.rough = mix(arm.g, 0.6, paint * 0.6) * (1.0 - 0.08 * tracks);
    float near = 1.0 - smoothstep(25.0, 90.0, length(eye - wpos));
    s.normal = bump(normalize(wnormal), t, texture(tex_normal, t).xyz, 0.8 * near * (1.0 - 0.75 * wet));
    if (wet > 0.0) {  // nước đọng trong vệt bánh và chỗ trũng
        float pool = smoothstep(0.42, 0.62, fbm(uv * vec2(0.45, 0.16)) + 0.12 * tracks);
        s.albedo *= mix(1.0, 0.5, wet);
        s.rough = mix(s.rough, mix(0.34, 0.05, pool), wet);
        vec2 q = floor(wpos.xy * 5.0); vec2 f = fract(wpos.xy * 5.0) - 0.5;
        float ring = fract(time * 1.6 + hash(q)), r = length(f + 0.3 * (hash(q + 7.0) - 0.5));
        float wave = sin((r - ring * 0.5) * 60.0) * smoothstep(0.06, 0.0, abs(r - ring * 0.5)) * (1.0 - ring);
        s.normal = normalize(mix(s.normal, vec3(0, 0, 1), pool * wet) + vec3(f / max(r, 0.01) * wave * 0.22 * pool * near * wet, 0.0));
    }
    if (wet * mirror_on > 0.0) {  // nhòe theo chiều dọc như vệt đèn trên đường mưa
        vec2 p = gl_FragCoord.xy / screen;
        p = vec2(p.x, 1.0 - p.y) + s.normal.xy * vec2(0.05, 0.09);
        float jitter = hash(gl_FragCoord.xy) - 0.5, reach = s.rough * 0.075;
        vec3 sum = vec3(0.0); float total = 0.0;
        for (int i = -4; i <= 4; i++) {
            float k = (float(i) + jitter) / 4.5, w = exp(-k * k * 2.0);
            sum += min(textureLod(reflection, clamp(p + vec2(0.0, k * reach), 0.002, 0.998), s.rough * 7.0).rgb, vec3(12.0)) * w;
            total += w;
        }
        mirror = vec4(sum / total, wet);
    }
    // Sơn phản quang khi đèn pha chiếu vào
    s.glow = night * paint * color * 0.10 * smoothstep(75.0, 8.0, length(eye - wpos));
    o_color = vec4(light(s), 1.0);
}
"""

GROUND_FRAG = COMMON + """
uniform sampler2D tex_color, tex_normal, tex_arm;
uniform vec4 tile;   // x: số lần lặp trên mỗi mét, y: 1 là cỏ, z: độ sáng
void main() {
    vec2 t = uv * tile.x;
    vec3 color = mix(texture(tex_color, t).rgb, texture(tex_color, t * 0.23 + 0.17).rgb, 0.5);
    if (tile.y > 0.5) {
        float big = fbm(wpos.xy * 0.02);
        color = mix(color * vec3(0.62, 0.86, 0.42), color * vec3(0.95, 0.98, 0.6), big);
    }
    Surface s;
    s.albedo = color * tile.z * mix(1.0, 0.65, wet);
    s.normal = bump(normalize(wnormal), t, texture(tex_normal, t).xyz, 1.0);
    vec3 arm = texture(tex_arm, t).rgb;
    s.ao = arm.r; s.rough = mix(arm.g, arm.g * 0.6, wet); s.metal = 0.0; s.coat = 0.0; s.glow = vec3(0.0);
    o_color = vec4(light(s), 1.0);
}
"""

TREE_FRAG = COMMON + """
uniform sampler2D p3d_Texture0;
void main() {
    vec4 c = texture(p3d_Texture0, uv);
    float a = clamp((c.a - 0.45) / max(fwidth(c.a), 0.0001) + 0.5, 0.0, 1.0);
    if (a < 0.05) discard;
    Surface s;
    s.albedo = c.rgb * vcolor.rgb;
    // Tán cây tròn: pháp tuyến hướng ra ngoài và lên trên thay vì vuông góc với tấm ảnh.
    vec3 side = normalize(cross(vec3(0, 0, 1), normalize(wnormal)));
    s.normal = normalize(side * (uv.x - 0.5) * 1.6 + vec3(0, 0, uv.y * 1.2 + 0.1) + normalize(eye - wpos) * 0.45);
    s.rough = 0.9; s.metal = 0.0; s.ao = 0.55 + 0.45 * uv.y; s.coat = 0.0;
    s.glow = s.albedo * sun_col * 0.05 * pow(max(dot(normalize(wpos - eye), sun_dir), 0.0), 3.0);
    o_color = vec4(light(s), a);
}
"""

SKY_VERT = """#version 330
uniform mat4 p3d_ModelViewProjectionMatrix; in vec4 p3d_Vertex; out vec3 dir;
void main() { dir = p3d_Vertex.xyz; gl_Position = (p3d_ModelViewProjectionMatrix * p3d_Vertex).xyww; }
"""
SKY_FRAG = """#version 330
#define PI 3.14159265
in vec3 dir; out vec4 o_color;
uniform sampler2D env_map; uniform float env_gain, env_yaw, sky_haze; uniform vec3 fog_col;
void main() {
    vec3 d = normalize(dir);
    vec2 c = vec2(fract((atan(d.x, d.y) + env_yaw) / (2.0 * PI) + 0.5), asin(max(d.z, 0.004)) / PI + 0.5);
    vec3 sky = textureLod(env_map, c, 0.0).rgb * env_gain;
    o_color = vec4(mix(sky, fog_col, clamp(exp(-max(d.z, 0.0) * sky_haze), 0.0, 1.0)), 1.0);
}
"""

# Vật tự phát sáng hoặc lớp phủ trong suốt (dải dẫn đường, quầng đèn).
FLAT_VERT = """#version 330
uniform mat4 p3d_ModelViewProjectionMatrix; uniform vec4 p3d_ColorScale;
in vec4 p3d_Vertex; in vec4 p3d_Color; in vec2 p3d_MultiTexCoord0; out vec4 c; out vec2 uv;
void main() { c = p3d_Color * p3d_ColorScale; uv = p3d_MultiTexCoord0; gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex; }
"""
FLAT_FRAG = """#version 330
in vec4 c; in vec2 uv; out vec4 o_color; void main() { o_color = c; }
"""
GLOW_FRAG = """#version 330
in vec4 c; in vec2 uv; out vec4 o_color;
void main() { float r = length(uv - 0.5) * 2.0; float k = pow(max(1.0 - r, 0.0), 3.0) + 2.0 * smoothstep(0.12, 0.0, r); o_color = vec4(c.rgb * k * c.a, 1.0); }
"""

SHADOW_VERT = """#version 330
uniform mat4 p3d_ModelViewProjectionMatrix; in vec4 p3d_Vertex; in vec2 p3d_MultiTexCoord0; out vec2 uv;
void main() { uv = p3d_MultiTexCoord0; gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex; }
"""
SHADOW_FRAG = """#version 330
in vec2 uv; uniform sampler2D p3d_Texture0; uniform float cutout; out vec4 o_color;
void main() { if (cutout > 0.5 && texture(p3d_Texture0, uv).a < 0.5) discard; o_color = vec4(1.0); }
"""

POST_VERT = """#version 330
uniform mat4 p3d_ModelViewProjectionMatrix; in vec4 p3d_Vertex; in vec2 p3d_MultiTexCoord0; out vec2 uv;
void main() { uv = p3d_MultiTexCoord0; gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex; }
"""
# Thu nhỏ dần rồi cộng lại để ra quầng sáng mềm quanh vật chói.
DOWN_FRAG = """#version 330
in vec2 uv; out vec4 o_color; uniform sampler2D src; uniform float threshold;
void main() {
    vec2 px = 1.0 / vec2(textureSize(src, 0)); vec3 sum = vec3(0.0); float total = 0.0;
    for (int x = -2; x <= 2; x++) for (int y = -2; y <= 2; y++) {
        float w = exp(-float(x * x + y * y) * 0.35);
        sum += min(texture(src, uv + vec2(x, y) * px * 1.5).rgb, vec3(30.0)) * w; total += w;
    }
    vec3 c = sum / total; float l = max(c.r, max(c.g, c.b));
    o_color = vec4(c * max(l - threshold, 0.0) / max(l, 0.0001), 1.0);
}
"""
FINAL_FRAG = """#version 330
in vec2 uv; out vec4 o_color;
uniform sampler2D scene, bloom1, bloom2, bloom3;
uniform float exposure, bloom_gain, rain, time, speed;
float hash(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
vec3 aces(vec3 x) { return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0); }
void main() {
    vec3 c = texture(scene, uv).rgb;
    c += (texture(bloom1, uv).rgb + texture(bloom2, uv).rgb + texture(bloom3, uv).rgb) * bloom_gain;
    if (rain > 0.0) for (int i = 0; i < 3; i++) {
        float z = 1.0 + float(i) * 0.8;
        vec2 p = (uv - vec2(0.5, 0.35)); p.x += p.x * p.y * speed * 0.02;
        p = p * vec2(110.0, 5.0) * z + vec2(float(i) * 17.0, time * (13.0 + 4.0 * float(i)));
        vec2 id = floor(p), f = fract(p);
        float drop = step(0.86, hash(id)) * smoothstep(0.5, 0.0, abs(f.x - 0.5)) * smoothstep(0.0, 0.5, f.y) * smoothstep(1.0, 0.6, f.y);
        c += drop * 0.10 / z * (0.25 + dot(c, vec3(0.33)));
    }
    c = aces(c * exposure);
    c = pow(c, vec3(1.0 / 2.2));
    vec2 q = uv - 0.5;
    c *= 1.0 - dot(q, q) * 0.45;
    c += (hash(uv * 900.0 + fract(time)) - 0.5) * 0.012;
    o_color = vec4(c, 1.0);
}
"""
