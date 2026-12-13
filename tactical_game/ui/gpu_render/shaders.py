"""GLSL 3.30 shaders: one sun with soft shadows, sky light, haze, the sky itself, glow and colour grading."""

COMMON = """
uniform vec3 u_eye;
uniform vec3 u_sun_dir;
uniform float u_time;
uniform mat4 u_light;
uniform sampler2DShadow u_shadow;
uniform int u_shadow_taps;
uniform float u_haze_start;

vec3 lin(vec3 c) { return pow(max(c, vec3(0.0)), vec3(2.2)); }

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
}

float shadow_at(vec3 p, vec3 n) {
    float graze = 1.0 - clamp(dot(n, u_sun_dir), 0.0, 1.0);            // surfaces the sun skims need more room
    vec4 q = u_light * vec4(p + n * (0.045 + 0.10 * graze * graze * graze), 1.0);
    vec3 s = q.xyz / q.w * 0.5 + 0.5;
    if (s.x <= 0.0 || s.x >= 1.0 || s.y <= 0.0 || s.y >= 1.0 || s.z >= 1.0) return 1.0;
    s.z -= 0.0018;
    float spin = fract(52.9829 * fract(dot(gl_FragCoord.xy, vec2(0.0671, 0.0058)))) * 6.2831;
    float sum = 0.0;
    for (int i = 0; i < u_shadow_taps; i++) {
        float r = sqrt((float(i) + 0.5) / float(u_shadow_taps)) * 7.0;
        float a = float(i) * 2.39996 + spin;
        sum += texture(u_shadow, s + vec3(cos(a) * r, sin(a) * r, 0.0) / 4096.0);
    }
    return sum / float(u_shadow_taps);
}

const vec3 SUN = vec3(1.00, 0.73, 0.43) * 2.40;

vec3 light(vec3 albedo, vec3 n, vec3 p, float wrap, float ao) {
    vec3 v = normalize(u_eye - p);
    float sh = shadow_at(p, n);
    float ndl = clamp((dot(n, u_sun_dir) + wrap) / (1.0 + wrap), 0.0, 1.0);
    vec3 sky = mix(vec3(0.34, 0.27, 0.17), vec3(0.50, 0.60, 0.78), n.z * 0.5 + 0.5);
    float fill = clamp(dot(n, normalize(vec3(v.xy, 0.45))), 0.0, 1.0);
    vec3 c = albedo * (SUN * ndl * sh + sky * 0.82 * ao + vec3(1.0, 0.82, 0.62) * fill * 0.24 * ao);
    float rim = pow(max(1.0 - clamp(dot(n, v), 0.0, 1.0), 0.0), 3.0);
    c += albedo * SUN * rim * 0.12 * (0.35 + 0.65 * sh);
    return c;
}

vec3 haze(vec3 c, vec3 p) {
    vec3 d = p - u_eye;
    float far = 1.0 - exp(-max(length(d) - u_haze_start, 0.0) * 0.050);
    float toward = pow(clamp(dot(normalize(d.xy), normalize(u_sun_dir.xy)), 0.0, 1.0), 3.0);
    return mix(c, mix(vec3(0.85, 0.58, 0.30), vec3(1.60, 0.86, 0.36), toward), far * 0.90);
}
"""

# What the game paints on the board: tile highlights, team markers, the tank's arrow and blast rings. It is part of the
# ground (and of the grass on it), so units and trees stand on top of it. With u_board 0 nothing changes.
BOARD = """
uniform int u_board;
uniform vec4 u_tile[64];     // rgb colour, a = style: 0 none, 1 move, 2 attack, 3 burrow, 4 strike, 5 blast area
uniform vec4 u_mark[10];     // x, y, team (0 you, 1 AI), 1 selected / 2 in danger
uniform vec2 u_face[10];     // the way a tank points (0, 0 for the others)
uniform int u_marks;
uniform vec4 u_hover;        // x, y of the cell centre, 1 when there is one
uniform vec4 u_sel;          // the same for the selected unit's cell
uniform vec4 u_ring[6];      // x, y, radius, strength (shock waves and hit squares)

float box_sd(vec2 p, float half_side, float round_r) {
    vec2 q = abs(p) - (half_side - round_r);
    return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - round_r;
}
float band(float d, float width, float soft) { return 1.0 - smoothstep(width, width + soft, abs(d)); }
void paint(inout vec3 c, vec3 col, float a) { c = mix(c, col, clamp(a, 0.0, 1.0)); }

vec3 board_fx(vec3 c, vec2 p, float strength) {
    if (u_board == 0) return c;
    float aa = max(fwidth(p.x) + fwidth(p.y), 0.008);
    float t = u_time;
    float pulse = 0.5 + 0.5 * sin(t * 4.5);
    vec2 g = floor(p + 4.0);
    if (g.x >= 0.0 && g.x < 8.0 && g.y >= 0.0 && g.y < 8.0) {
        vec2 q = p - (g - 3.5);
        vec4 tile = u_tile[int(g.y) * 8 + int(g.x)];
        int style = int(tile.a + 0.5);
        if (style > 0) {
            vec3 col = lin(tile.rgb);
            float d = box_sd(q, 0.445, 0.13);
            float inside = 1.0 - smoothstep(-aa, aa, d);
            float edge = band(d + 0.022, 0.014, aa);
            float glow = exp(-max(-d, 0.0) * 11.0) * inside;                 // brighter towards the rim
            if (style == 1) {                                                // move: a soft pad and a dot
                paint(c, col * 1.05, inside * (0.26 + 0.34 * glow) * strength);
                paint(c, col * (1.7 + 0.7 * pulse), edge * 0.85 * strength);
                float dot_d = length(q) - 0.075 - 0.012 * pulse;
                paint(c, col * 2.0, (1.0 - smoothstep(-aa, aa, dot_d)) * 0.85 * strength);
            } else if (style == 2) {                                         // attack: red pad, corner brackets closing in
                paint(c, col * 0.95, inside * (0.34 + 0.36 * glow) * strength);
                float k = 0.455 - 0.035 * pulse;
                float bd = box_sd(q, k, 0.05);
                float corner = step(0.20, abs(q.x)) * step(0.20, abs(q.y));
                paint(c, col * 2.6, band(bd + 0.028, 0.028, aa) * corner * strength);
                paint(c, col * 1.8, edge * 0.45 * strength);
            } else if (style == 3) {                                         // burrow: a dashed ring turning
                paint(c, col * 1.0, inside * (0.22 + 0.26 * glow) * strength);
                float r = length(q), a = atan(q.y, q.x) + t * 1.4;
                paint(c, col * 2.3, band(r - 0.29, 0.028, aa) * step(0.0, sin(a * 6.0)) * strength);
                paint(c, col * 1.6, edge * 0.6 * strength);
            } else if (style == 4) {                                         // where an airstrike can be aimed
                paint(c, col * 1.0, inside * (0.20 + 0.28 * glow) * strength);
                paint(c, col * (1.6 + 0.6 * pulse), edge * 0.75 * strength);
            } else {                                                         // the 3x3 it may hit: hatched
                float hatch = step(0.5, fract((q.x + q.y) * 4.5 - t * 0.8));
                paint(c, col * 1.1, inside * (0.36 + 0.24 * hatch) * strength);
                paint(c, col * 2.4, edge * strength);
            }
        }
    }
    if (u_sel.z > 0.5) {
        float d = box_sd(p - u_sel.xy, 0.47, 0.15);
        vec3 gold = lin(vec3(1.0, 0.84, 0.33));
        paint(c, gold * 2.6, band(d + 0.022, 0.022, aa) * strength);
        paint(c, gold * 1.3, exp(-abs(d) * 14.0) * (0.30 + 0.20 * pulse) * strength);
    }
    if (u_hover.z > 0.5) {
        float d = box_sd(p - u_hover.xy, 0.485, 0.11);
        paint(c, vec3(1.8), band(d + 0.012, 0.012, aa) * 0.9 * strength);
        paint(c, vec3(1.0), (1.0 - smoothstep(-aa, aa, d)) * 0.10 * strength);
    }
    for (int i = 0; i < u_marks; i++) {                                      // under each unit: shade, then its team mark
        vec2 q = p - u_mark[i].xy;
        if (dot(q, q) > 1.0) continue;
        c *= 1.0 - 0.52 * exp(-dot(q, q) / 0.055);
        bool ai = u_mark[i].z > 0.5;
        int flags = int(u_mark[i].w + 0.5);
        vec3 team = lin(ai ? vec3(0.95, 0.28, 0.22) : vec3(0.24, 0.55, 1.0));
        vec3 line = (flags & 2) != 0 ? lin(vec3(1.0, 0.18, 0.12)) * (1.4 + 1.6 * pulse) : team * 1.9;
        float d = length(q) - 0.385;                                         // a ring for both: blue yours, red the AI's
        paint(c, team * 0.9, (1.0 - smoothstep(-aa, aa, d)) * 0.20 * strength);
        paint(c, team * 0.12, band(d, 0.040, aa) * 0.75 * strength);         // a dark lip, so it reads on any grass
        paint(c, line, band(d, 0.020, aa) * strength);
        if ((flags & 1) != 0) paint(c, vec3(1.7), band(d - 0.055, 0.008, aa) * strength);
        vec2 f = u_face[i];
        if (dot(f, f) > 0.5) {                                               // the arrow ahead of a tank
            float a = dot(q, f), b = abs(dot(q, vec2(-f.y, f.x)));
            float head = max(max(0.55 - a, a - 0.80), b - (0.80 - a) * 0.68);
            paint(c, team * 0.10, (1.0 - smoothstep(0.022, 0.022 + aa, head)) * 0.85 * strength);
            paint(c, mix(vec3(1.5), team * 1.6, 0.25), (1.0 - smoothstep(-aa, aa, head)) * strength);
        }
    }
    for (int i = 0; i < 6; i++) {
        if (u_ring[i].w <= 0.0) continue;
        float d = length(p - u_ring[i].xy) - u_ring[i].z;
        paint(c, lin(vec3(1.0, 0.78, 0.45)) * 2.6, band(d, 0.05, 0.14) * u_ring[i].w * strength);
    }
    return c;
}
"""

SWAY = """
uniform float u_time;
vec3 place(vec3 pos, float sway, vec3 ipos, float scale, float yaw, out mat3 R) {
    float c = cos(yaw), s = sin(yaw);
    R = mat3(c, s, 0, -s, c, 0, 0, 0, 1);
    vec3 p = R * (pos * scale) + ipos;
    if (sway > 0.0) {
        float w = sin(u_time * 1.7 + ipos.x * 1.3 + ipos.y * 0.9) + 0.5 * sin(u_time * 3.1 + ipos.x * 3.7);
        p.xy += vec2(0.8, 0.45) * w * sway * scale * (scale < 0.2 ? 1.6 : 1.0);
    } else if (sway < 0.0) {
        float u = -sway;
        p += R * vec3(0, sin(u * 7.0 - u_time * 6.0) * 0.065 * u, sin(u * 5.0 - u_time * 4.3) * 0.022 * u);
    }
    return p;
}
"""

# the units' small movements, worked out per point on the graphics card (in the model's own space, x = the way it faces)
UNITS = """
uniform int u_anim;      // 0 not a unit, 1 tank, 2 miner, 3 scout, 4 sniper, 5 bomber
uniform float u_idle;    // 1 idle motion on, 0 off
uniform float u_shot;    // seconds since this unit fired (below 0: it has not)

float kick(float t) {    // a sharp jolt that settles
    if (t < 0.0 || t > 1.5) return 0.0;
    return t < 0.05 ? t / 0.05 : exp(-(t - 0.05) * 8.0);
}

void move_unit(inout vec3 p, inout vec3 n, inout vec3 col, float phase) {
    float t = u_time;
    if (u_anim == 1) {                                                       // tank
        float hull = smoothstep(0.15, 0.20, p.z);
        float aerial = (p.x < -0.22 && p.y < -0.14) ? clamp((p.z - 0.85) / 0.33, 0.0, 1.2) : 0.0;
        float k = kick(u_shot);
        if (p.x > 0.40 && abs(p.y) < 0.078 && abs(p.z - 0.578) < 0.078) p.x -= 0.085 * k;       // the barrel slides back
        p.z += u_idle * 0.0032 * hull * sin(t * 34.0 + phase);                                  // engine running
        p.y += u_idle * 0.024 * aerial * aerial * sin(t * 2.6 + phase);
        p.x += u_idle * 0.010 * aerial * aerial * sin(t * 3.7 + phase);
        p.z += 0.055 * k * p.x * hull;                                                          // nose lifts
        p.x -= 0.030 * k * hull;
    } else {
        float up = smoothstep(0.16, 0.42, p.z);
        if (u_anim == 2 && u_shot >= 0.0 && u_shot < 1.2) {                                     // miner: the drill spins up
            float a = 26.0 * (u_shot - u_shot * u_shot / 2.4);
            vec2 q = p.yz - vec2(-0.010, 0.350);
            if (p.x > 0.372 && length(q) < 0.095) {
                mat2 turn = mat2(cos(a), sin(a), -sin(a), cos(a));
                p.yz = vec2(-0.010, 0.350) + turn * q;
                n.yz = turn * n.yz;
            }
            p.x += 0.007 * up * sin(u_shot * 90.0) * (1.0 - u_shot / 1.2);                      // and shakes him
        }
        float breath = u_anim == 4 ? 0.006 : 0.013;                                             // the sniper holds stiller
        p.z += u_idle * breath * up * sin(t * 2.1 + phase);
        p.x += u_idle * breath * 0.5 * up * sin(t * 1.05 + phase);
        if (u_anim == 2) {
            if (max(col.r, col.g) > 1.05) col *= 1.0 - u_idle * 0.30 * max(0.0, sin(t * 11.0 + phase) * sin(t * 4.3));   // lamp
        } else {
            if (u_anim == 3 && p.x < -0.12 && p.z > 0.56) {                                     // the scout's aerial
                float w = (p.z - 0.56) / 0.39;
                p.y += u_idle * 0.022 * w * w * sin(t * 3.3 + phase);
            }
            float k = u_anim == 3 ? 0.6 * (kick(u_shot) + kick(u_shot - 0.11) + kick(u_shot - 0.22)) : kick(u_shot);   // a burst
            float push = u_anim == 5 ? 0.085 : u_anim == 4 ? 0.045 : 0.040;
            p.x -= push * k * smoothstep(0.06, 0.50, p.z);
        }
    }
}
"""

MESH_VS = """
#version 330
""" + SWAY + UNITS + """
in vec3 in_pos; in vec3 in_nrm; in vec3 in_col; in float in_sway;
in vec3 i_pos; in float i_scale; in float i_yaw; in vec3 i_tint;
uniform mat4 u_view_proj;
uniform int u_fade;          // 1: this model hides units (trees, a cabin), so it is thinned where one stands
uniform vec2 u_see[10];
uniform int u_nsee;
out vec3 v_pos; out vec3 v_nrm; out vec3 v_col; out float v_height; out vec3 v_obj;
flat out int v_see;
void main() {
    v_see = 0;
    if (u_fade == 1) for (int i = 0; i < u_nsee; i++) if (distance(i_pos.xy, u_see[i]) < 0.62) v_see = 1;
    mat3 R;
    vec3 q = in_pos, m = in_nrm, col = in_col;
    if (u_anim > 0) move_unit(q, m, col, i_pos.x * 3.1 + i_pos.y * 1.7);
    vec3 p = place(q, in_sway, i_pos, i_scale, i_yaw, R);
    v_pos = p; v_nrm = R * m; v_col = col * i_tint; v_height = in_pos.z; v_obj = in_pos;
    gl_Position = u_view_proj * vec4(p, 1.0);
}
"""

MESH_FS = """
#version 330
""" + COMMON + BOARD + """
in vec3 v_pos; in vec3 v_nrm; in vec3 v_col; in float v_height; in vec3 v_obj;
flat in int v_see;          // scenery standing where a unit is: drawn see-through
uniform float u_wrap;       // how far light wraps round (soft for leaves)
uniform float u_grain;      // strength of the fine surface texture
uniform int u_kind;         // 0 solid, 1 grass and leaves, 2 wood and rock, 3 painted metal
out vec4 f_color;
void main() {
    if (v_see == 1 && v_pos.z > 0.10 && (int(gl_FragCoord.x) + int(gl_FragCoord.y)) % 2 == 0) discard;
    vec3 n = normalize(v_nrm + vec3(0.0, 0.0, 1e-5));
    vec3 v = normalize(u_eye - v_pos);
    if (dot(n, v) < -0.25) n = -n;
    vec3 col = v_col;
    if (u_kind == 2) {
        vec2 q = vec2(v_pos.x + v_pos.y * 0.6, v_pos.z * 1.4 - v_pos.y * 0.5);
        float g = noise(q * 17.0) * 0.6 + noise(q * 47.0) * 0.4;
        col *= 1.0 + (g - 0.5) * u_grain;
    }
    float scuff = 0.0;
    if (u_kind == 3) {      // worn paint: soft blotches, fine speckle and a film of dust low down (fixed to the model)
        vec2 q = vec2(v_obj.x + v_obj.y * 0.7, v_obj.z + v_obj.y * 0.4);
        float blotch = noise(q * 11.0) * 0.65 + noise(q * 29.0) * 0.35;
        col *= 1.0 + (blotch - 0.5) * 0.26 + (noise(q * 90.0) - 0.5) * 0.10;
        float dust = smoothstep(0.24, 0.02, v_obj.z) * (0.35 + 0.65 * noise(q * 23.0));
        col = mix(col, vec3(0.46, 0.38, 0.27), dust * 0.45);
        scuff = blotch;
    }
    float ao = u_kind == 1 ? 1.0 : mix(0.60, 1.0, clamp(v_pos.z * 3.0 + 0.1, 0.0, 1.0));
    if (v_pos.z < -0.05) ao = 1.0;
    vec3 c = light(lin(col), n, v_pos, u_wrap, ao);
    if (u_kind == 3) {      // a soft shine from the sun and a little sky in the paint at grazing angles
        vec3 r = reflect(-v, n);
        float spec = pow(max(dot(r, u_sun_dir), 0.0), 14.0) * (0.5 + scuff);
        c += SUN * spec * 0.085 * shadow_at(v_pos, n);
        float graze = pow(1.0 - clamp(dot(n, v), 0.0, 1.0), 4.0);
        c += mix(vec3(0.20, 0.15, 0.08), vec3(0.55, 0.62, 0.75), clamp(r.z * 0.8 + 0.4, 0.0, 1.0)) * graze * 0.22;
    }
    if (u_kind == 1) {
        float back = pow(clamp(dot(-v, u_sun_dir), 0.0, 1.0), 3.0);
        c += lin(col) * SUN * back * 0.45 * shadow_at(v_pos, n);
        if (v_pos.z < 0.16) c = board_fx(c, v_pos.xy, 0.75);            // the grass takes the highlight too
    }
    f_color = vec4(haze(c, v_pos), 1.0);
}
"""

TERRAIN_VS = """
#version 330
in vec3 in_pos; in vec3 in_nrm;
uniform mat4 u_view_proj;
out vec3 v_pos; out vec3 v_nrm;
void main() { v_pos = in_pos; v_nrm = in_nrm; gl_Position = u_view_proj * vec4(in_pos, 1.0); }
"""

TERRAIN_FS = """
#version 330
""" + COMMON + BOARD + """
in vec3 v_pos; in vec3 v_nrm;
uniform sampler2D u_ao;
out vec4 f_color;
void main() {
    vec2 p = v_pos.xy;
    vec2 cell = floor(p + 4.0);
    float checker = mod(cell.x + cell.y, 2.0);
    vec3 lawn = mix(vec3(84, 103, 40), vec3(122, 134, 56), checker) / 255.0;
    vec3 meadow = vec3(94, 110, 36) / 255.0;
    float edge = smoothstep(3.95, 4.07, max(abs(p.x), abs(p.y)) + (noise(p * 9.0) - 0.5) * 0.07);
    vec3 col = mix(lawn, meadow, edge);
    col *= 1.0 + (noise(p * 1.7) - 0.5) * 0.09 + (noise(p * 9.0) - 0.5) * 0.05 + (noise(p * 30.0) - 0.5) * 0.06;
    col = mix(col, col * vec3(1.14, 1.05, 0.80), smoothstep(0.52, 0.80, noise(p * 0.8 + 7.0)) * edge);
    float ao = texture(u_ao, p / 18.0 + 0.5).r;
    vec3 c = light(lin(col), normalize(v_nrm), v_pos, 0.0, ao) * mix(0.72, 1.0, ao);
    c = board_fx(c, p, 1.0);
    f_color = vec4(haze(c, v_pos), 1.0);
}
"""

SHADOW_VS = """
#version 330
""" + SWAY + """
in vec3 in_pos; in float in_sway;
in vec3 i_pos; in float i_scale; in float i_yaw;
uniform mat4 u_light;
void main() {
    mat3 R;
    gl_Position = u_light * vec4(place(in_pos, in_sway, i_pos, i_scale, i_yaw, R), 1.0);
}
"""

SHADOW_FS = """
#version 330
void main() {}
"""

QUAD_VS = """
#version 330
out vec2 v_uv;
void main() {
    vec2 p = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
    v_uv = p * 0.5 + 0.5;
    gl_Position = vec4(p, 0.0, 1.0);
}
"""

SKY_FS = """
#version 330
in vec2 v_uv;
uniform mat4 u_inv;
uniform vec3 u_eye; uniform vec3 u_sun_dir; uniform float u_time; uniform float u_meadow;
out vec4 f_color;
float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
}
float fbm(vec2 p) { float a = 0.5, s = 0.0; for (int i = 0; i < 5; i++) { s += a * noise(p); p *= 2.03; a *= 0.5; } return s; }
void main() {
    vec4 far = u_inv * vec4(v_uv * 2.0 - 1.0, 1.0, 1.0);
    vec3 d = normalize(far.xyz / far.w - u_eye);
    float toward = pow(clamp(dot(normalize(d.xy), normalize(u_sun_dir.xy)), 0.0, 1.0), 3.0);
    vec3 horizon = mix(vec3(0.90, 0.60, 0.34), vec3(1.20, 0.85, 0.40), toward);
    vec3 c = mix(horizon, vec3(0.52, 0.37, 0.34), smoothstep(0.0, 0.40, d.z));
    c = mix(c, vec3(0.52, 0.30, 0.20), smoothstep(-0.10, -0.75, d.z));
    float band = smoothstep(0.02, -0.10, d.z);                                  // the sea of clouds below
    vec2 q = (u_eye.xy + d.xy * (u_eye.z + 14.0) / max(-d.z, 0.06)) * 0.075;
    float cl = smoothstep(0.46, 0.80, fbm(q + u_time * 0.006));
    c = mix(c, mix(vec3(1.05, 0.74, 0.47), vec3(1.35, 1.02, 0.58), toward), cl * band * 0.85);
    vec2 w = d.xy / (abs(d.z) + 0.22);
    float high = smoothstep(0.50, 0.85, fbm(w * vec2(1.3, 2.4) + 3.0)) * smoothstep(-0.02, 0.12, d.z);
    c = mix(c, vec3(1.25, 0.86, 0.55), high * 0.6);
    float s = clamp(dot(d, normalize(vec3(u_sun_dir.xy, 0.05))), 0.0, 1.0);
    c += vec3(1.0, 0.66, 0.30) * (pow(s, 40.0) * 0.55 + pow(s, 6.0) * 0.14);
    if (u_meadow > 0.5) {
        float e = asin(clamp(d.z, -1.0, 1.0));              // angle above (+) or below (-) eye level
        float az = atan(d.y, d.x);
        float sunny = pow(clamp(dot(normalize(d.xy), normalize(u_sun_dir.xy)), 0.0, 1.0), 3.0);
        vec3 glow = mix(vec3(1.35, 0.78, 0.33), vec3(2.10, 1.15, 0.48), sunny);
        vec3 up = mix(vec3(0.78, 0.55, 0.34), vec3(0.45, 0.42, 0.45), smoothstep(-0.15, 0.40, e));
        c = mix(glow, up, smoothstep(-0.27, -0.17, e));
        float cl = smoothstep(0.42, 0.80, fbm(vec2(az * 5.0, e * 34.0) + u_time * 0.004));
        c = mix(c, mix(vec3(0.62, 0.38, 0.27), vec3(1.7, 1.05, 0.55), smoothstep(-0.22, -0.26, e) * 0.6 + sunny * 0.4),
                cl * smoothstep(-0.275, -0.235, e) * 0.75);
        c += vec3(1.0, 0.70, 0.34) * pow(s, 30.0) * 0.45;
        for (int k = 0; k < 3; k++) {                       // three ranges, nearer ones lower and greener
            float f = float(k);
            float ridge = -0.262 - 0.013 * f + (0.060 - 0.010 * f) * (fbm(vec2(az * (7.0 + 2.0 * f) + 11.0 * f, f)) - 0.5);
            vec3 hill = mix(vec3(0.60, 0.36, 0.26), vec3(0.36, 0.30, 0.07), f / 2.0);
            hill = mix(hill, glow * 0.75, 0.48 - 0.18 * f);
            c = mix(c, hill, smoothstep(ridge + 0.002, ridge - 0.002, e));
        }
    }
    f_color = vec4(c, 1.0);
}
"""

BRIGHT_FS = """
#version 330
in vec2 v_uv; uniform sampler2D u_tex; uniform vec2 u_texel; out vec4 f_color;
void main() {
    vec3 c = vec3(0);
    for (int x = -1; x <= 1; x += 2) for (int y = -1; y <= 1; y += 2) c += texture(u_tex, v_uv + vec2(x, y) * u_texel).rgb;
    c *= 0.25;
    float l = max(c.r, max(c.g, c.b));
    f_color = vec4(c * smoothstep(1.00, 1.80, l), 1.0);
}
"""

BLUR_FS = """
#version 330
in vec2 v_uv; uniform sampler2D u_tex; uniform vec2 u_step; out vec4 f_color;
void main() {
    float w[5] = float[](0.227, 0.195, 0.122, 0.054, 0.016);
    vec3 c = texture(u_tex, v_uv).rgb * w[0];
    for (int i = 1; i < 5; i++) c += (texture(u_tex, v_uv + u_step * float(i)).rgb + texture(u_tex, v_uv - u_step * float(i)).rgb) * w[i];
    f_color = vec4(c, 1.0);
}
"""

FINAL_FS = """
#version 330
in vec2 v_uv; uniform sampler2D u_tex; uniform sampler2D u_bloom; uniform sampler2D u_soft; out vec4 f_color;
uniform float u_tilt;
float roll(float x) { return x < 0.72 ? x : 0.72 + 0.28 * (1.0 - exp(-(x - 0.72) / 0.45)); }
void main() {
    float blur = smoothstep(0.34, 0.52, abs(v_uv.y - 0.47));
    vec3 c = mix(texture(u_tex, v_uv).rgb, texture(u_soft, v_uv).rgb, blur * u_tilt) + texture(u_bloom, v_uv).rgb * 0.22;
    c = vec3(roll(c.r), roll(c.g), roll(c.b));
    c = pow(c, vec3(1.0 / 2.2));
    float l = dot(c, vec3(0.299, 0.587, 0.114));
    c = mix(vec3(l), c, 0.95);
    c = mix(c, c * c * (3.0 - 2.0 * c), 0.20) * 0.985 + 0.008;
    c *= mix(vec3(0.97, 0.99, 1.03), vec3(1.04, 1.005, 0.95), smoothstep(0.15, 0.85, l));
    vec2 d = v_uv - 0.5;
    c *= 1.0 - 0.24 * pow(dot(d, d) * 2.0, 1.6);
    c += (fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) - 0.5) / 255.0;
    f_color = vec4(c, 1.0);
}
"""

TEXT_VS = """
#version 330
uniform vec4 u_rect;
out vec2 v_uv;
void main() {
    vec2 q = vec2(gl_VertexID & 1, gl_VertexID >> 1);
    v_uv = vec2(q.x, 1.0 - q.y);
    gl_Position = vec4(u_rect.xy + q * u_rect.zw, 0.0, 1.0);
}
"""

TEXT_FS = """
#version 330
in vec2 v_uv; uniform sampler2D u_tex; out vec4 f_color;
void main() { f_color = texture(u_tex, v_uv); }
"""

# the game's own extras: the HUD laid over the picture, and the sparks, smoke and tracers
HUD_FS = """
#version 330
in vec2 v_uv; uniform sampler2D u_tex; uniform float u_scale; out vec4 f_color;
void main() {
    vec2 size = vec2(textureSize(u_tex, 0));                 // sharp pixels at any window size: blend only across edges
    vec2 px = v_uv * size;
    vec2 near = floor(px + 0.5);
    px = near + clamp((px - near) * max(u_scale, 1.0), -0.5, 0.5);
    f_color = texture(u_tex, px / size);
}
"""

FX_VS = """
#version 330
in vec3 i_a; in vec3 i_b; in float i_size; in float i_kind; in vec4 i_col;
uniform mat4 u_view_proj;
uniform vec3 u_eye;
out vec2 v_q; out vec4 v_col; out float v_kind; out float v_half;
void main() {
    vec2 q = vec2((gl_VertexID & 1) * 2 - 1, (gl_VertexID >> 1) * 2 - 1);
    vec3 mid = (i_a + i_b) * 0.5, along = i_b - i_a;
    vec3 look = normalize(u_eye - mid);
    float len = length(along);
    vec3 x = len > 1e-4 ? along / len : normalize(cross(vec3(0, 0, 1), look));
    vec3 y = normalize(cross(look, x));
    float half_len = len * 0.5 + i_size;
    vec3 p = mid + x * q.x * half_len + y * q.y * i_size;
    v_q = vec2(q.x * half_len / i_size, q.y); v_half = len * 0.5 / i_size;
    v_col = i_col; v_kind = i_kind;
    gl_Position = u_view_proj * vec4(p, 1.0);
}
"""

FX_FS = """
#version 330
in vec2 v_q; in vec4 v_col; in float v_kind; in float v_half;
out vec4 f_color;
void main() {
    float d = length(vec2(max(abs(v_q.x) - v_half, 0.0), v_q.y));
    float soft = clamp(1.0 - d, 0.0, 1.0);
    if (v_kind < 0.5) {                       // glow: added to what is there
        float a = soft * soft;
        f_color = vec4(v_col.rgb * a * v_col.a + vec3(1.0) * pow(soft, 6.0) * v_col.a, 0.0);
    } else {                                  // smoke and dust: laid over it
        float a = smoothstep(0.0, 0.75, soft) * v_col.a;
        f_color = vec4(v_col.rgb * a, a);
    }
}
"""
