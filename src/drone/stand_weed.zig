//! Pure-Zig Automated Drone Crop Stand-Count, Row Alignment & Inter-Row Weed Spot-Spray Analyzer.
//!
//! Uses Excess Green vegetation segmentation + perpendicular projection periodicity search to:
//! 1. Estimate dominant crop row orientation (`0..165` deg) and row spacing in cm from `gsd_cm`.
//! 2. Separate in-row crop seedlings (counting `plants_per_m2`, `emergence_uniformity_pct`, `row_gap_pct`)
//!    from inter-row weeds (`inter_row_weed_cover_pct`, `weed_patch_count`).
//! 3. Emit an `8x8` normalized inter-row weed density grid (`spot_spray_grid_8x8`) ready for
//!    ISOXML / precision spot-spray prescription generation.
const std = @import("std");
const math = std.math;
const image = @import("image");

pub const StandAndWeedAnalysis = struct {
    row_angle_deg: f32,
    estimated_row_spacing_cm: f32,
    row_count: u32,
    plants_detected: u32,
    plants_per_m2: f32,
    emergence_uniformity_pct: f32,
    row_gap_pct: f32,
    crop_cover_pct: f32,
    inter_row_weed_cover_pct: f32,
    weed_patch_count: u32,
    spot_spray_grid_8x8: [64]f32,
};

pub fn analyzeCropStandAndRowWeeds(
    allocator: std.mem.Allocator,
    img: image.RgbImage,
    gsd_cm: f32,
) !StandAndWeedAnalysis {
    const work_w: u32 = @min(img.width, 256);
    const work_h: u32 = @min(img.height, 256);
    var work = if (img.width > 256 or img.height > 256)
        try image.transform.resizeBilinearRgb(allocator, img, work_w, work_h)
    else
        try img.clone(allocator);
    defer work.deinit(allocator);

    const eff_gsd_cm: f32 = if (gsd_cm > 0.0)
        gsd_cm * (@as(f32, @floatFromInt(img.width)) / @as(f32, @floatFromInt(@max(work.width, 1))))
    else
        1.0;

    const w: usize = work.width;
    const h: usize = work.height;
    const n = w * h;

    const dew = try allocator.alloc(u8, n);
    defer allocator.free(dew);
    _ = image.color.detectSpecularDewMask(work.pixels, dew, 92.0, 7.5);

    const veg = try allocator.alloc(u8, n);
    defer allocator.free(veg);
    const veg_score = try allocator.alloc(f32, n);
    defer allocator.free(veg_score);

    var veg_count: usize = 0;
    for (0..n) |i| {
        if (dew[i] != 0) {
            veg[i] = 0;
            veg_score[i] = 0.0;
            continue;
        }
        const r: i32 = work.pixels[i * 3 + 0];
        const g: i32 = work.pixels[i * 3 + 1];
        const b: i32 = work.pixels[i * 3 + 2];
        const exg: i32 = 2 * g - r - b;
        if (exg >= 22 and g > r and g > b) {
            veg[i] = 1;
            veg_score[i] = std.math.clamp(@as(f32, @floatFromInt(exg)) / 120.0, 0.0, 1.0);
            veg_count += 1;
        } else {
            veg[i] = 0;
            veg_score[i] = 0.0;
        }
    }

    if (veg_count < 8) {
        return .{
            .row_angle_deg = 0,
            .estimated_row_spacing_cm = 0,
            .row_count = 0,
            .plants_detected = 0,
            .plants_per_m2 = 0,
            .emergence_uniformity_pct = 0,
            .row_gap_pct = 100,
            .crop_cover_pct = 0,
            .inter_row_weed_cover_pct = 0,
            .weed_patch_count = 0,
            .spot_spray_grid_8x8 = @splat(0.0),
        };
    }

    // 1. Find dominant crop-row angle by maximizing variance of vegetation projection perpendicular to row
    const diag: usize = @intFromFloat(@ceil(@sqrt(@as(f64, @floatFromInt(w * w + h * h)))));
    const bins = try allocator.alloc(f32, diag + 2);
    defer allocator.free(bins);
    const bin_counts = try allocator.alloc(f32, diag + 2);
    defer allocator.free(bin_counts);

    var best_angle_deg: f32 = 0.0;
    var best_var: f64 = -1.0;
    const cx: f32 = @as(f32, @floatFromInt(w)) * 0.5;
    const cy: f32 = @as(f32, @floatFromInt(h)) * 0.5;
    const half_diag: f32 = @as(f32, @floatFromInt(diag)) * 0.5;

    var deg_i: usize = 0;
    while (deg_i < 180) : (deg_i += 15) {
        const rad = @as(f32, @floatFromInt(deg_i)) * (math.pi / 180.0);
        // Perpendicular axis to row direction `deg_i`: (-sin, cos)
        const nx = -@sin(rad);
        const ny = @cos(rad);
        @memset(bins, 0.0);
        @memset(bin_counts, 0.0);
        for (0..h) |y| {
            const dy = @as(f32, @floatFromInt(y)) - cy;
            for (0..w) |x| {
                const dx = @as(f32, @floatFromInt(x)) - cx;
                const proj = dx * nx + dy * ny + half_diag;
                const bi: usize = @min(diag, @as(usize, @intFromFloat(@max(0.0, proj))));
                bin_counts[bi] += 1.0;
                if (veg[y * w + x] != 0) bins[bi] += 1.0;
            }
        }
        var sum: f64 = 0.0;
        var sq: f64 = 0.0;
        var active: usize = 0;
        for (0..diag) |bi| {
            if (bin_counts[bi] < 8.0) continue;
            const frac = @as(f64, bins[bi] / bin_counts[bi]);
            sum += frac;
            sq += frac * frac;
            active += 1;
        }
        if (active >= 4) {
            const mean = sum / @as(f64, @floatFromInt(active));
            const variance = sq / @as(f64, @floatFromInt(active)) - mean * mean;
            if (variance > best_var) {
                best_var = variance;
                best_angle_deg = @floatFromInt(deg_i);
            }
        }
    }

    // 2. Recompute 1D perpendicular profile at `best_angle_deg` and locate row peaks
    const best_rad = best_angle_deg * (math.pi / 180.0);
    const nx = -@sin(best_rad);
    const ny = @cos(best_rad);
    @memset(bins, 0.0);
    @memset(bin_counts, 0.0);
    for (0..h) |y| {
        const dy = @as(f32, @floatFromInt(y)) - cy;
        for (0..w) |x| {
            const dx = @as(f32, @floatFromInt(x)) - cx;
            const proj = dx * nx + dy * ny + half_diag;
            const bi: usize = @min(diag, @as(usize, @intFromFloat(@max(0.0, proj))));
            bin_counts[bi] += 1.0;
            if (veg[y * w + x] != 0) bins[bi] += 1.0;
        }
    }
    const profile = try allocator.alloc(f32, diag);
    defer allocator.free(profile);
    var prof_max: f32 = 0.0;
    var prof_sum: f64 = 0.0;
    var prof_n: usize = 0;
    for (0..diag) |bi| {
        profile[bi] = if (bin_counts[bi] >= 8.0) bins[bi] / bin_counts[bi] else 0.0;
        if (profile[bi] > prof_max) prof_max = profile[bi];
        if (bin_counts[bi] >= 8.0) {
            prof_sum += profile[bi];
            prof_n += 1;
        }
    }
    const prof_mean: f32 = if (prof_n > 0) @floatCast(prof_sum / @as(f64, @floatFromInt(prof_n))) else 0.0;
    const peak_thresh = @max(prof_mean * 1.25, prof_max * 0.45);

    // Smooth profile with 3-tap box filter and collect local peaks separated by >= 5 px
    const smooth = try allocator.alloc(f32, diag);
    defer allocator.free(smooth);
    for (0..diag) |bi| {
        const l = if (bi > 0) profile[bi - 1] else profile[bi];
        const r = if (bi + 1 < diag) profile[bi + 1] else profile[bi];
        smooth[bi] = (l + profile[bi] + r) / 3.0;
    }

    var row_centers: std.ArrayList(f32) = .empty;
    defer row_centers.deinit(allocator);
    var bi: usize = 2;
    while (bi + 2 < diag) : (bi += 1) {
        if (smooth[bi] >= peak_thresh and smooth[bi] >= smooth[bi - 1] and smooth[bi] >= smooth[bi + 1]) {
            const c_pos: f32 = @floatFromInt(bi);
            if (row_centers.items.len == 0 or c_pos - row_centers.items[row_centers.items.len - 1] >= 6.0) {
                try row_centers.append(allocator, c_pos);
            }
        }
    }

    var spacing_px: f32 = 16.0;
    if (row_centers.items.len >= 2) {
        var gap_sum: f32 = 0.0;
        for (1..row_centers.items.len) |ri| gap_sum += row_centers.items[ri] - row_centers.items[ri - 1];
        spacing_px = gap_sum / @as(f32, @floatFromInt(row_centers.items.len - 1));
    }
    const row_half_band = @max(2.5, spacing_px * 0.28);

    // 3. Separate in-row crop seedlings from inter-row weeds + populate 8x8 spot-spray grid
    const crop_mask = try allocator.alloc(u8, n);
    defer allocator.free(crop_mask);
    const weed_mask = try allocator.alloc(u8, n);
    defer allocator.free(weed_mask);
    @memset(crop_mask, 0);
    @memset(weed_mask, 0);

    var crop_px: usize = 0;
    var weed_px: usize = 0;
    var row_band_total_px: usize = 0;
    var grid_weed: [64]f32 = @splat(0.0);
    var grid_total: [64]f32 = @splat(0.0);

    for (0..h) |y| {
        const dy = @as(f32, @floatFromInt(y)) - cy;
        const gy: usize = @min(7, (y * 8) / @max(h, 1));
        for (0..w) |x| {
            const dx = @as(f32, @floatFromInt(x)) - cx;
            const gx: usize = @min(7, (x * 8) / @max(w, 1));
            const gi = gy * 8 + gx;
            grid_total[gi] += 1.0;

            const proj = dx * nx + dy * ny + half_diag;
            var near_row = false;
            for (row_centers.items) |rc| {
                if (@abs(proj - rc) <= row_half_band) {
                    near_row = true;
                    break;
                }
            }
            if (near_row) row_band_total_px += 1;

            const idx = y * w + x;
            if (veg[idx] == 0) continue;
            if (near_row or row_centers.items.len == 0) {
                crop_mask[idx] = 1;
                crop_px += 1;
            } else {
                weed_mask[idx] = 1;
                weed_px += 1;
                grid_weed[gi] += 1.0;
            }
        }
    }

    const plant_regions = try image.cv.connectedComponents(allocator, crop_mask, veg_score, work.width, work.height, 2);
    defer allocator.free(plant_regions);
    const weed_regions = try image.cv.connectedComponents(allocator, weed_mask, veg_score, work.width, work.height, 2);
    defer allocator.free(weed_regions);

    // Compute physical area covered by frame in m^2
    const area_m2 = (@as(f32, @floatFromInt(w)) * eff_gsd_cm / 100.0) * (@as(f32, @floatFromInt(h)) * eff_gsd_cm / 100.0);
    const plants_per_m2: f32 = if (area_m2 > 1e-4) @as(f32, @floatFromInt(plant_regions.len)) / area_m2 else 0.0;

    // Row occupancy -> emergence uniformity & gap percentage
    const row_fill_frac: f32 = if (row_band_total_px > 0)
        std.math.clamp(@as(f32, @floatFromInt(crop_px)) / @as(f32, @floatFromInt(row_band_total_px)), 0.0, 1.0)
    else
        0.0;
    const row_gap_pct = (1.0 - row_fill_frac) * 100.0;
    const uniformity_pct = std.math.clamp(row_fill_frac * 100.0, 0.0, 100.0);

    var spot_grid: [64]f32 = @splat(0.0);
    for (0..64) |gi| {
        spot_grid[gi] = if (grid_total[gi] > 0.0) std.math.clamp(grid_weed[gi] / grid_total[gi], 0.0, 1.0) else 0.0;
    }

    const nf: f32 = @floatFromInt(@max(n, 1));
    return .{
        .row_angle_deg = best_angle_deg,
        .estimated_row_spacing_cm = if (row_centers.items.len >= 2) spacing_px * eff_gsd_cm else 0.0,
        .row_count = @intCast(row_centers.items.len),
        .plants_detected = @intCast(plant_regions.len),
        .plants_per_m2 = plants_per_m2,
        .emergence_uniformity_pct = uniformity_pct,
        .row_gap_pct = row_gap_pct,
        .crop_cover_pct = (@as(f32, @floatFromInt(crop_px)) / nf) * 100.0,
        .inter_row_weed_cover_pct = (@as(f32, @floatFromInt(weed_px)) / nf) * 100.0,
        .weed_patch_count = @intCast(weed_regions.len),
        .spot_spray_grid_8x8 = spot_grid,
    };
}

test "analyzeCropStandAndRowWeeds detects horizontal crop rows, counts seedlings, and isolates inter-row weeds" {
    const a = std.testing.allocator;
    // Bare brown soil background with 3 horizontal crop rows at y = 16, 40, 64 (spacing = 24 px)
    var img = try image.RgbImage.initFill(a, 96, 80, .{ 105, 78, 56 });
    defer img.deinit(a);

    const row_ys = [_]u32{ 16, 40, 64 };
    for (row_ys) |ry| {
        var sx: u32 = 8;
        while (sx < 88) : (sx += 16) {
            for (ry - 2..ry + 3) |y| {
                for (sx..sx + 5) |x| img.set(@intCast(x), @intCast(y), .{ 36, 152, 42 });
            }
        }
    }
    // Inject 2 inter-row weed patches right in the middle of the alleys (y = 28 and y = 52)
    for (26..31) |y| {
        for (30..38) |x| img.set(@intCast(x), @intCast(y), .{ 44, 165, 38 });
    }
    for (50..55) |y| {
        for (58..66) |x| img.set(@intCast(x), @intCast(y), .{ 44, 165, 38 });
    }

    const res = try analyzeCropStandAndRowWeeds(a, img, 1.0);
    try std.testing.expectEqual(@as(u32, 3), res.row_count);
    try std.testing.expect(res.estimated_row_spacing_cm >= 20.0 and res.estimated_row_spacing_cm <= 28.0);
    try std.testing.expect(res.plants_detected >= 12);
    try std.testing.expect(res.plants_per_m2 > 10.0);
    try std.testing.expectEqual(@as(u32, 2), res.weed_patch_count);
    try std.testing.expect(res.inter_row_weed_cover_pct > 0.5);
}
