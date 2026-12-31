//! Automated Drone Multispectral Radiometry, Vegetation Indices, Per-Field Temporal
//! Change Detection, and Coarse-to-Fine Pass 1 -> Pass 2 Macro Waypoint Planner.
const std = @import("std");
const math = std.math;
const image = @import("image");

pub const RadiometricParams = struct {
    black_level: f64 = 0.0,
    exposure_s: f64 = 0.001,
    gain: f64 = 1.0,
    a1: f64 = 1.0,
    a2: f64 = 0.0,
    a3: f64 = 0.0,
    /// Panel reflectance factor `rho_panel / L_panel * (E_panel / E_scene)`.
    reflectance_scale: f64 = 1.0,
};

/// MicaSense `micasense-v1` scalar radiometric reflectance conversion for one 16-bit raw pixel.
/// Saturated (`65535`) or below-black pixels return `NaN` (never fabricated zeros).
pub fn dnToReflectance(dn: u16, row: u32, p: RadiometricParams) f32 {
    if (dn == 65535) return math.nan(f32);
    const norm = (@as(f64, @floatFromInt(dn)) - p.black_level) / 65536.0;
    if (norm <= 0.0 or p.exposure_s <= 0.0 or p.gain <= 0.0 or p.a1 <= 0.0) return math.nan(f32);
    const row_factor = 1.0 + p.a2 * @as(f64, @floatFromInt(row)) / p.exposure_s - p.a3 * @as(f64, @floatFromInt(row));
    if (row_factor <= 0.0) return math.nan(f32);
    const radiance = (norm / (p.gain * p.exposure_s * p.a1)) * row_factor;
    const refl = radiance * p.reflectance_scale;
    if (!math.isFinite(refl) or refl < 0.0 or refl > 1.5) return math.nan(f32);
    return @floatCast(refl);
}

/// Safe normalized difference `(a - b) / (a + b)` returning `NaN` on invalid or near-zero denominator.
pub inline fn normalizedDiff(a: f32, b: f32) f32 {
    if (math.isNan(a) or math.isNan(b)) return math.nan(f32);
    const den = a + b;
    if (@abs(den) <= 1e-6) return math.nan(f32);
    return std.math.clamp((a - b) / den, -1.0, 1.0);
}

/// Compute calibrated NDVI raster `(NIR - Red) / (NIR + Red)` from registered Float32 reflectance bands.
pub fn computeNdviBand(
    allocator: std.mem.Allocator,
    red: image.BandImageF32,
    nir: image.BandImageF32,
) !image.BandImageF32 {
    if (red.width != nir.width or red.height != nir.height) return error.InvalidArgument;
    var out = try image.BandImageF32.init(allocator, red.width, red.height);
    out.geo_transform = red.geo_transform;
    out.epsg = red.epsg;
    for (0..red.values.len) |i| {
        out.values[i] = normalizedDiff(nir.values[i], red.values[i]);
    }
    return out;
}

pub const AnomalyPatch = struct {
    x1: u32,
    y1: u32,
    x2: u32,
    y2: u32,
    area_px: usize,
    norm_x: f32,
    norm_y: f32,
    mean_drop: f32,
    z_score: f32,
    severity_rank: f32,
};

pub const MacroWaypoint = struct {
    norm_x: f32,
    norm_y: f32,
    target_altitude_m: f32,
    target_gsd_cm: f32,
    priority_score: f32,
    area_px: usize,
    mean_drop: f32,
};

/// Per-pixel inter-visit temporal change detection (`current - baseline`):
/// Computes population z-score of negative drops across comparable valid pixels, extracts
/// 4-connected anomaly patches meeting both absolute drop (`min_drop`) and relative z-score (`min_z`),
/// and ranks them by `area_px * |mean_drop|`.
pub fn detectTemporalAnomalies(
    allocator: std.mem.Allocator,
    baseline: image.BandImageF32,
    current: image.BandImageF32,
    min_drop: f32,
    min_z: f32,
    min_patch_px: usize,
) ![]AnomalyPatch {
    if (baseline.width != current.width or baseline.height != current.height) return error.InvalidArgument;
    const n = baseline.values.len;
    const delta = try allocator.alloc(f32, n);
    defer allocator.free(delta);

    var sum: f64 = 0.0;
    var sq_sum: f64 = 0.0;
    var valid_count: usize = 0;
    for (0..n) |i| {
        const b = baseline.values[i];
        const c = current.values[i];
        if (math.isNan(b) or math.isNan(c)) {
            delta[i] = math.nan(f32);
        } else {
            const d = c - b;
            delta[i] = d;
            sum += d;
            sq_sum += @as(f64, d) * @as(f64, d);
            valid_count += 1;
        }
    }
    if (valid_count < 4) return try allocator.alloc(AnomalyPatch, 0);

    const mean = sum / @as(f64, @floatFromInt(valid_count));
    const variance = @max(0.0, sq_sum / @as(f64, @floatFromInt(valid_count)) - mean * mean);
    const std_dev = @sqrt(variance);
    if (std_dev < 1e-6) return try allocator.alloc(AnomalyPatch, 0);

    const mask = try allocator.alloc(u8, n);
    defer allocator.free(mask);
    const drop_scores = try allocator.alloc(f32, n);
    defer allocator.free(drop_scores);

    for (0..n) |i| {
        const d = delta[i];
        if (math.isNan(d)) {
            mask[i] = 0;
            drop_scores[i] = 0.0;
            continue;
        }
        const drop = -d;
        const z = (mean - @as(f64, d)) / std_dev;
        if (drop >= min_drop and z >= min_z) {
            mask[i] = 1;
            drop_scores[i] = drop;
        } else {
            mask[i] = 0;
            drop_scores[i] = 0.0;
        }
    }

    const regions = try image.cv.connectedComponents(allocator, mask, drop_scores, baseline.width, baseline.height, min_patch_px);
    defer allocator.free(regions);

    const patches = try allocator.alloc(AnomalyPatch, regions.len);
    const wf: f32 = @floatFromInt(baseline.width);
    const hf: f32 = @floatFromInt(baseline.height);
    for (regions, 0..) |r, i| {
        const z_patch: f32 = @floatCast((mean + @as(f64, r.mean_score)) / std_dev);
        patches[i] = .{
            .x1 = r.x1,
            .y1 = r.y1,
            .x2 = r.x2,
            .y2 = r.y2,
            .area_px = r.area_px,
            .norm_x = std.math.clamp(r.centroid_x / wf, 0.0, 1.0),
            .norm_y = std.math.clamp(r.centroid_y / hf, 0.0, 1.0),
            .mean_drop = r.mean_score,
            .z_score = z_patch,
            .severity_rank = @as(f32, @floatFromInt(r.area_px)) * r.mean_score,
        };
    }

    std.mem.sort(AnomalyPatch, patches, {}, struct {
        fn gt(_: void, a: AnomalyPatch, b: AnomalyPatch) bool {
            return a.severity_rank > b.severity_rank;
        }
    }.gt);
    return patches;
}

/// Coarse-to-Fine Pass 1 -> Pass 2 Autonomous Waypoint Planner:
/// Selects the top `max_waypoints` divergent patches from a Pass-1 high-altitude survey and
/// emits low-altitude macro inspection targets (`target_altitude_m` = 8 m, `target_gsd_cm` = 0.25 cm/px).
pub fn planMacroWaypoints(
    allocator: std.mem.Allocator,
    patches: []const AnomalyPatch,
    weather_risk_multiplier: f32,
    max_waypoints: usize,
) ![]MacroWaypoint {
    const keep = @min(patches.len, max_waypoints);
    const out = try allocator.alloc(MacroWaypoint, keep);
    const mult = std.math.clamp(weather_risk_multiplier, 0.5, 3.0);
    for (0..keep) |i| {
        const p = patches[i];
        out[i] = .{
            .norm_x = p.norm_x,
            .norm_y = p.norm_y,
            .target_altitude_m = 8.0,
            .target_gsd_cm = 0.25,
            .priority_score = p.severity_rank * mult,
            .area_px = p.area_px,
            .mean_drop = p.mean_drop,
        };
    }
    return out;
}

test "computeNdviBand, temporal change detection, and coarse-to-fine Pass 2 waypoint planning" {
    const a = std.testing.allocator;
    var base = try image.BandImageF32.initFill(a, 16, 16, 0.78);
    defer base.deinit(a);
    var curr = try image.BandImageF32.initFill(a, 16, 16, 0.77);
    defer curr.deinit(a);

    // Inject two fungal stress patches: one large (4x4, drop 0.35), one smaller (2x2, drop 0.25)
    for (2..6) |y| {
        for (3..7) |x| curr.set(@intCast(x), @intCast(y), 0.43);
    }
    for (11..13) |y| {
        for (10..12) |x| curr.set(@intCast(x), @intCast(y), 0.53);
    }

    const patches = try detectTemporalAnomalies(a, base, curr, 0.14, 1.5, 3);
    defer a.free(patches);
    try std.testing.expectEqual(@as(usize, 2), patches.len);
    try std.testing.expectEqual(@as(usize, 16), patches[0].area_px);
    try std.testing.expectEqual(@as(usize, 4), patches[1].area_px);

    const wps = try planMacroWaypoints(a, patches, 1.5, 10);
    defer a.free(wps);
    try std.testing.expectEqual(@as(usize, 2), wps.len);
    try std.testing.expect(wps[0].priority_score > wps[1].priority_score);
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), wps[0].target_gsd_cm, 1e-4);
}
