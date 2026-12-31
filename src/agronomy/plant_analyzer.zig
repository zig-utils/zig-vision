//! Layer 1 + Feature Extraction Plant Sickness Analyzer:
//! - Image quality gate (blur, exposure, glare)
//! - Optional 50 mm color+scale card calibration
//! - Specular dew-drop masking (prevents morning dew from triggering false powdery mildew)
//! - Foreground plant/leaf isolation (removes background soil/sky/boots bias)
//! - Deterministic chlorosis, necrosis, powdery mildew (dew-excluded), rust pustule %,
//!   lesion count, mean lesion diameter (mm when scale card detected), and EPPO severity %.
const std = @import("std");
const math = std.math;
const image = @import("image");

pub const PlantAnalysis = struct {
    quality: image.cv.QualityReport,
    card_detected: bool,
    px_per_mm: f32,
    dew_masked_pct: f32,
    leaf_cover_pct: f32,
    healthy_leaf_pct: f32,
    chlorosis_pct: f32,
    necrosis_pct: f32,
    powdery_mildew_pct: f32,
    rust_pustule_pct: f32,
    eppo_severity_pct: f32,
    lesion_count: u32,
    mean_lesion_mm: f32,
    /// Compact 8-dim deterministic visual feature vector for `zig-ml` prototype / fusion heads.
    feature_vec: [8]f32,
};

pub fn analyzePlantRgb(
    allocator: std.mem.Allocator,
    src_img: image.RgbImage,
    min_blur_var: f32,
    known_px_per_mm: f32,
) !PlantAnalysis {
    const quality = try image.cv.assessImageQuality(allocator, src_img, min_blur_var);

    // Optional field card white balance + mm scale calibration
    const card = image.color_card.detectFieldCard(src_img);
    var work = try src_img.clone(allocator);
    defer work.deinit(allocator);
    if (card.detected) {
        image.color_card.applyColorCorrectionInplace(&work, card);
    }
    const px_per_mm = if (card.detected and card.px_per_mm > 0.0) card.px_per_mm else known_px_per_mm;

    const n = work.pixelCount();
    const dew_mask = try allocator.alloc(u8, n);
    defer allocator.free(dew_mask);
    const dew_frac = image.color.detectSpecularDewMask(work.pixels, dew_mask, 90.0, 7.5);

    const lesion_mask = try allocator.alloc(u8, n);
    defer allocator.free(lesion_mask);
    @memset(lesion_mask, 0);

    var leaf_px: usize = 0;
    var healthy_px: usize = 0;
    var chlorosis_px: usize = 0;
    var necrosis_px: usize = 0;
    var mildew_px: usize = 0;
    var rust_px: usize = 0;

    for (0..n) |i| {
        if (dew_mask[i] != 0) continue; // exclude specular dew / glare

        const r = work.pixels[i * 3 + 0];
        const g = work.pixels[i * 3 + 1];
        const b = work.pixels[i * 3 + 2];
        const exg: i32 = 2 * @as(i32, g) - @as(i32, r) - @as(i32, b);
        const lab = image.color.rgbU8ToLab(r, g, b);
        const chroma = @sqrt(lab.a * lab.a + lab.b * lab.b);

        // Foreground plant/leaf pixels: either green canopy, chlorotic yellow, rust orange-brown,
        // necrotic dark-brown leaf spot, or matte powdery-mildew (bright but lower L* than specular glare and slightly warm/greenish).
        const is_healthy = (exg >= 24 and lab.a < -8.0 and lab.l >= 18.0 and lab.l <= 82.0);
        const is_chlorosis = (!is_healthy and lab.l >= 42.0 and lab.l <= 88.0 and lab.b >= 24.0 and lab.a >= -14.0 and lab.a <= 14.0 and g >= b + 20);
        const is_rust = (!is_healthy and lab.l >= 24.0 and lab.l <= 66.0 and lab.a >= 14.0 and lab.b >= 20.0);
        const is_necrosis = (!is_healthy and !is_rust and lab.l >= 10.0 and lab.l <= 42.0 and lab.a >= 3.0 and lab.a <= 22.0 and lab.b >= 8.0 and lab.b <= 28.0);
        const is_mildew = (!is_healthy and lab.l >= 72.0 and lab.l < 90.0 and chroma <= 11.0 and g >= b);

        if (is_healthy or is_chlorosis or is_rust or is_necrosis or is_mildew) {
            leaf_px += 1;
            if (is_healthy) {
                healthy_px += 1;
            } else {
                lesion_mask[i] = 1;
                if (is_rust) {
                    rust_px += 1;
                } else if (is_necrosis) {
                    necrosis_px += 1;
                } else if (is_chlorosis) {
                    chlorosis_px += 1;
                } else if (is_mildew) {
                    mildew_px += 1;
                }
            }
        }
    }

    const regions = try image.cv.connectedComponents(allocator, lesion_mask, null, work.width, work.height, 4);
    defer allocator.free(regions);

    var mean_lesion_mm: f32 = 0.0;
    if (regions.len > 0 and px_per_mm > 0.0) {
        var sum_mm: f64 = 0.0;
        for (regions) |reg| {
            const diam_px = @sqrt((4.0 * @as(f64, @floatFromInt(reg.area_px))) / math.pi);
            sum_mm += diam_px / px_per_mm;
        }
        mean_lesion_mm = @floatCast(sum_mm / @as(f64, @floatFromInt(regions.len)));
    }

    const n_f: f32 = @floatFromInt(@max(n, 1));
    const leaf_f: f32 = @floatFromInt(@max(leaf_px, 1));
    const has_leaf = leaf_px > 0;
    const healthy_pct: f32 = if (has_leaf) @as(f32, @floatFromInt(healthy_px)) * 100.0 / leaf_f else 0.0;
    const chloro_pct: f32 = if (has_leaf) @as(f32, @floatFromInt(chlorosis_px)) * 100.0 / leaf_f else 0.0;
    const necro_pct: f32 = if (has_leaf) @as(f32, @floatFromInt(necrosis_px)) * 100.0 / leaf_f else 0.0;
    const mildew_pct: f32 = if (has_leaf) @as(f32, @floatFromInt(mildew_px)) * 100.0 / leaf_f else 0.0;
    const rust_pct: f32 = if (has_leaf) @as(f32, @floatFromInt(rust_px)) * 100.0 / leaf_f else 0.0;
    const eppo_sev = std.math.clamp(chloro_pct + necro_pct + mildew_pct + rust_pct, 0.0, 100.0);

    return .{
        .quality = quality,
        .card_detected = card.detected,
        .px_per_mm = px_per_mm,
        .dew_masked_pct = dew_frac * 100.0,
        .leaf_cover_pct = @as(f32, @floatFromInt(leaf_px)) * 100.0 / n_f,
        .healthy_leaf_pct = healthy_pct,
        .chlorosis_pct = chloro_pct,
        .necrosis_pct = necro_pct,
        .powdery_mildew_pct = mildew_pct,
        .rust_pustule_pct = rust_pct,
        .eppo_severity_pct = eppo_sev,
        .lesion_count = @intCast(regions.len),
        .mean_lesion_mm = mean_lesion_mm,
        .feature_vec = .{
            healthy_pct / 100.0,
            chloro_pct / 100.0,
            necro_pct / 100.0,
            mildew_pct / 100.0,
            rust_pct / 100.0,
            eppo_sev / 100.0,
            @min(1.0, @as(f32, @floatFromInt(regions.len)) / 50.0),
            dew_frac,
        },
    };
}

test "plant analyzer separates rust/chlorosis lesions and ignores specular dew drops" {
    const a = std.testing.allocator;
    // Healthy green leaf with two rust pustule spots + specular white dew drops
    var leaf = try image.RgbImage.initFill(a, 64, 64, .{ 38, 152, 46 });
    defer leaf.deinit(a);
    // Add slight natural leaf texture so blur gate passes
    for (0..64) |y| {
        for (0..64) |x| {
            if ((x + y) % 2 == 0) leaf.set(@intCast(x), @intCast(y), .{ 32, 140, 40 });
        }
    }
    // Two rust pustules (orange-brown)
    for (10..18) |y| {
        for (10..18) |x| leaf.set(@intCast(x), @intCast(y), .{ 195, 95, 30 });
    }
    for (30..36) |y| {
        for (30..36) |x| leaf.set(@intCast(x), @intCast(y), .{ 195, 95, 30 });
    }
    // Bright specular dew drops (must be masked out, not counted as powdery mildew)
    for (50..54) |y| {
        for (50..54) |x| leaf.set(@intCast(x), @intCast(y), .{ 254, 254, 254 });
    }

    const res = try analyzePlantRgb(a, leaf, 10.0, 2.0);
    try std.testing.expect(res.rust_pustule_pct > 1.5);
    try std.testing.expectEqual(@as(u32, 2), res.lesion_count);
    try std.testing.expect(res.powdery_mildew_pct < 0.5);
    try std.testing.expect(res.dew_masked_pct > 0.2);
    try std.testing.expect(res.mean_lesion_mm > 2.0);
}
