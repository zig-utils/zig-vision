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

/// Compute NDRE `(NIR - RedEdge) / (NIR + RedEdge)` — detects early chlorophyll loss & fungal
/// infection in dense canopies (BBCH 37-69) 3-7 days before visible yellowing or NDVI saturation.
pub fn computeNdreBand(
    allocator: std.mem.Allocator,
    red_edge: image.BandImageF32,
    nir: image.BandImageF32,
) !image.BandImageF32 {
    if (red_edge.width != nir.width or red_edge.height != nir.height) return error.InvalidArgument;
    var out = try image.BandImageF32.init(allocator, red_edge.width, red_edge.height);
    out.geo_transform = red_edge.geo_transform;
    out.epsg = red_edge.epsg;
    for (0..red_edge.values.len) |i| {
        out.values[i] = normalizedDiff(nir.values[i], red_edge.values[i]);
    }
    return out;
}

/// Compute OSAVI `1.16 * (NIR - Red) / (NIR + Red + 0.16)` — eliminates bare-soil reflectance
/// bias in sparse early-season canopies (BBCH 10-25).
pub fn computeOsaviBand(
    allocator: std.mem.Allocator,
    red: image.BandImageF32,
    nir: image.BandImageF32,
) !image.BandImageF32 {
    if (red.width != nir.width or red.height != nir.height) return error.InvalidArgument;
    var out = try image.BandImageF32.init(allocator, red.width, red.height);
    out.geo_transform = red.geo_transform;
    out.epsg = red.epsg;
    for (0..red.values.len) |i| {
        const r = red.values[i];
        const n = nir.values[i];
        if (math.isNan(r) or math.isNan(n)) {
            out.values[i] = math.nan(f32);
        } else {
            const den = n + r + 0.16;
            out.values[i] = if (@abs(den) <= 1e-6) math.nan(f32) else std.math.clamp(1.16 * (n - r) / den, -1.0, 1.0);
        }
    }
    return out;
}

/// Compute GNDVI `(NIR - Green) / (NIR + Green)` for mid-canopy nitrogen & chlorophyll status.
pub fn computeGndviBand(
    allocator: std.mem.Allocator,
    green: image.BandImageF32,
    nir: image.BandImageF32,
) !image.BandImageF32 {
    if (green.width != nir.width or green.height != nir.height) return error.InvalidArgument;
    var out = try image.BandImageF32.init(allocator, green.width, green.height);
    out.geo_transform = green.geo_transform;
    out.epsg = green.epsg;
    for (0..green.values.len) |i| {
        out.values[i] = normalizedDiff(nir.values[i], green.values[i]);
    }
    return out;
}

/// Compute normalized Thermal CWSI canopy heat-stress anomaly in `[0..1]` using 10th/90th percentile
/// cool/warm canopy reference temperatures (`(T - T_p10) / max(T_p90 - T_p10, 2.0 C)`).
pub fn computeThermalCwsiAnomalyBand(
    allocator: std.mem.Allocator,
    thermal_c: image.BandImageF32,
) !image.BandImageF32 {
    var out = try image.BandImageF32.init(allocator, thermal_c.width, thermal_c.height);
    out.geo_transform = thermal_c.geo_transform;
    out.epsg = thermal_c.epsg;

    const valid = try allocator.alloc(f32, thermal_c.values.len);
    defer allocator.free(valid);
    var vn: usize = 0;
    for (thermal_c.values) |v| {
        if (math.isFinite(v)) {
            valid[vn] = v;
            vn += 1;
        }
    }
    if (vn < 4) {
        @memset(out.values, 0.0);
        return out;
    }
    std.mem.sort(f32, valid[0..vn], {}, std.sort.asc(f32));
    const t_cool = valid[(vn * 10) / 100];
    const t_warm = valid[(vn * 90) / 100];
    const span = @max(t_warm - t_cool, 2.0);
    for (0..thermal_c.values.len) |i| {
        const v = thermal_c.values[i];
        out.values[i] = if (math.isFinite(v)) std.math.clamp((v - t_cool) / span, 0.0, 1.0) else math.nan(f32);
    }
    return out;
}

/// Fuse 5-band multispectral + optional thermal reflectance into a single composite canopy vigor index
/// (`0.45 * NDRE + 0.35 * OSAVI + 0.20 * GNDVI - 0.25 * CWSI_anomaly`).
/// Captures dense-canopy pre-visual fungal stress (NDRE), early-season sparse canopy stress (OSAVI),
/// nitrogen deficiency (GNDVI), and stomatal closure / root-rot heating (Thermal CWSI) in one raster.
pub fn computeFused5BandHealthIndex(
    allocator: std.mem.Allocator,
    green: image.BandImageF32,
    red: image.BandImageF32,
    red_edge: image.BandImageF32,
    nir: image.BandImageF32,
    thermal_c: ?image.BandImageF32,
) !image.BandImageF32 {
    var ndre = try computeNdreBand(allocator, red_edge, nir);
    defer ndre.deinit(allocator);
    var osavi = try computeOsaviBand(allocator, red, nir);
    defer osavi.deinit(allocator);
    var gndvi = try computeGndviBand(allocator, green, nir);
    defer gndvi.deinit(allocator);
    var cwsi_opt: ?image.BandImageF32 = if (thermal_c) |tc| try computeThermalCwsiAnomalyBand(allocator, tc) else null;
    defer if (cwsi_opt) |*c| c.deinit(allocator);

    var out = try image.BandImageF32.init(allocator, nir.width, nir.height);
    out.geo_transform = nir.geo_transform;
    out.epsg = nir.epsg;
    for (0..nir.values.len) |i| {
        const a = ndre.values[i];
        const b = osavi.values[i];
        const c = gndvi.values[i];
        if (math.isNan(a) or math.isNan(b) or math.isNan(c)) {
            out.values[i] = math.nan(f32);
            continue;
        }
        var score = 0.45 * a + 0.35 * b + 0.20 * c;
        if (cwsi_opt) |cwsi| {
            const tv = cwsi.values[i];
            if (math.isFinite(tv)) score -= 0.25 * tv;
        }
        out.values[i] = std.math.clamp(score, -1.0, 1.0);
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

    // 5-band NDRE + OSAVI + GNDVI + Thermal CWSI fused anomaly test
    var b_g = try image.BandImageF32.initFill(a, 16, 16, 0.10);
    defer b_g.deinit(a);
    var b_r = try image.BandImageF32.initFill(a, 16, 16, 0.06);
    defer b_r.deinit(a);
    var b_re = try image.BandImageF32.initFill(a, 16, 16, 0.22);
    defer b_re.deinit(a);
    var b_nir = try image.BandImageF32.initFill(a, 16, 16, 0.72);
    defer b_nir.deinit(a);
    var c_re = try image.BandImageF32.initFill(a, 16, 16, 0.22);
    defer c_re.deinit(a);
    var c_th = try image.BandImageF32.initFill(a, 16, 16, 22.0);
    defer c_th.deinit(a);
    // Inject pre-visual fungal stress (RedEdge rises + canopy heats by +4 C while Red barely changes)
    for (4..8) |y| {
        for (5..9) |x| {
            c_re.set(@intCast(x), @intCast(y), 0.48);
            c_th.set(@intCast(x), @intCast(y), 26.5);
        }
    }
    var idx_base = try computeFused5BandHealthIndex(a, b_g, b_r, b_re, b_nir, null);
    defer idx_base.deinit(a);
    var idx_curr = try computeFused5BandHealthIndex(a, b_g, b_r, c_re, b_nir, c_th);
    defer idx_curr.deinit(a);
    const p5 = try detectTemporalAnomalies(a, idx_base, idx_curr, 0.12, 1.5, 4);
    defer a.free(p5);
    try std.testing.expectEqual(@as(usize, 1), p5.len);
    try std.testing.expectEqual(@as(usize, 16), p5[0].area_px);
}
