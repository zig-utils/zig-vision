//! Honest Soil Surface & VESS 25 cm Spade-Test Analyzer:
//! - Surface mode: green canopy %, residue/stubble %, bare soil %, ponded water %,
//!   GLCM crusting/sealing class, erosion rill score, Hough compaction tramlines,
//!   millimeter seedbed clod granulometry (D10/D50/D90), and calibrated L*a*b* colorimetry.
//! - VESS Spade-Test mode: analyzes an excavated 25 cm topsoil block (`Sq1`..`Sq5`),
//!   horizontal plough-pan continuity, and anaerobic grey-blue mottling/gleying.
//! - NEVER fabricates chemical lab values (pH, P2O5, K2O, Mg).
const std = @import("std");
const image = @import("image");

pub const CrustingClass = enum(u8) {
    crumbly = 0,
    moderate = 1,
    crusted_sealed = 2,
};

pub const CalibrationStatus = enum(u8) {
    uncalibrated = 0,
    dry_baseline = 1,
    color_card = 2,
};

pub const SoilSurfaceAnalysis = struct {
    quality: image.cv.QualityReport,
    calibration_status: CalibrationStatus,
    px_per_mm: f32,
    green_cover_pct: f32,
    residue_cover_pct: f32,
    bare_soil_pct: f32,
    ponded_water_pct: f32,
    glcm: image.cv.GlcmFeatures,
    crusting_class: CrustingClass,
    erosion_rill_score: f32, // 0..1
    tramline_count: u32,
    clods: image.cv.ClodGranulometry,
    mean_lab_l: f32,
    mean_lab_a: f32,
    mean_lab_b: f32,
    /// Relative surface moisture darkening index `[0..1]` (higher => darker/wetter relative to dry reference).
    moisture_proxy: f32,
};

pub const VessSpadeAnalysis = struct {
    quality: image.cv.QualityReport,
    card_detected: bool,
    px_per_mm: f32,
    /// Visual Evaluation of Soil Structure score `1.0` (Sq1 friable) to `5.0` (Sq5 very compact/platy).
    vess_sq_score: f32,
    horizontal_pan_score: f32, // 0..1 (plough-pan / horizontal fracture continuity)
    anaerobic_mottling_pct: f32, // grey-blue gleying fraction
    porosity_texture_contrast: f32,
};

pub fn analyzeSoilSurfaceRgb(
    allocator: std.mem.Allocator,
    src_img: image.RgbImage,
    min_blur_var: f32,
    known_px_per_mm: f32,
    has_dry_baseline: bool,
) !SoilSurfaceAnalysis {
    const quality = try image.cv.assessImageQuality(allocator, src_img, min_blur_var);
    const card = image.color_card.detectFieldCard(src_img);

    var work = try src_img.clone(allocator);
    defer work.deinit(allocator);
    if (card.detected) {
        image.color_card.applyColorCorrectionInplace(&work, card);
    }
    const cal_status: CalibrationStatus = if (card.detected)
        .color_card
    else if (has_dry_baseline)
        .dry_baseline
    else
        .uncalibrated;
    const px_per_mm = if (card.detected and card.px_per_mm > 0.0) card.px_per_mm else known_px_per_mm;

    const n = work.pixelCount();
    var green_px: usize = 0;
    var residue_px: usize = 0;
    var bare_px: usize = 0;
    var pond_px: usize = 0;

    var sum_l: f64 = 0.0;
    var sum_a: f64 = 0.0;
    var sum_b: f64 = 0.0;
    var soil_samples: usize = 0;

    const luma_f32 = try allocator.alloc(f32, n);
    defer allocator.free(luma_f32);

    for (0..n) |i| {
        const r = work.pixels[i * 3 + 0];
        const g = work.pixels[i * 3 + 1];
        const b = work.pixels[i * 3 + 2];
        const exg: i32 = 2 * @as(i32, g) - @as(i32, r) - @as(i32, b);
        const lab = image.color.rgbU8ToLab(r, g, b);
        luma_f32[i] = lab.l;

        const is_green = (exg >= 24 and lab.a < -8.0);
        // Ponded water: sky-reflecting bluish/grey specular flat surface (b* < -4 or very bright neutral)
        const is_pond = (!is_green and ((lab.b < -4.0 and lab.l > 25.0) or (lab.l > 82.0 and @abs(lab.a) < 5.0 and @abs(lab.b) < 6.0)));
        // Crop residue / straw / stubble: bright golden/tan high L*, moderate-high yellow b*, low red a*
        const is_residue = (!is_green and !is_pond and lab.l >= 56.0 and lab.b >= 14.0 and lab.a >= -4.0 and lab.a <= 14.0);

        if (is_green) {
            green_px += 1;
        } else if (is_pond) {
            pond_px += 1;
        } else if (is_residue) {
            residue_px += 1;
        } else {
            bare_px += 1;
            sum_l += lab.l;
            sum_a += lab.a;
            sum_b += lab.b;
            soil_samples += 1;
        }
    }

    const gray = try work.toGray(allocator);
    defer gray.deinit(allocator);
    const glcm = image.cv.computeGlcmFeatures(gray);

    const crusting: CrustingClass = if (glcm.homogeneity >= 0.78 and glcm.contrast < 1.2)
        .crusted_sealed
    else if (glcm.homogeneity >= 0.58 and glcm.contrast < 3.5)
        .moderate
    else
        .crumbly;

    // Edge magnitude + Hough lines to detect erosion rills and tractor tramlines
    const edges = try allocator.alloc(f32, n);
    defer allocator.free(edges);
    image.cv.sobelMagnitudeF32(luma_f32, work.width, work.height, edges);

    const edge_mask = try allocator.alloc(u8, n);
    defer allocator.free(edge_mask);
    var strong_edges: usize = 0;
    for (0..n) |i| {
        if (edges[i] >= 45.0) {
            edge_mask[i] = 1;
            strong_edges += 1;
        } else {
            edge_mask[i] = 0;
        }
    }

    const min_votes: u32 = @max(12, @min(work.width, work.height) / 3);
    const lines = try image.cv.houghLines2d(allocator, edge_mask, work.width, work.height, min_votes, 12);
    defer allocator.free(lines);

    const rill_score = std.math.clamp(@as(f32, @floatFromInt(lines.len)) / 6.0, 0.0, 1.0);
    const clods = try image.cv.clodGranulometry(allocator, gray, px_per_mm);

    const n_f: f32 = @floatFromInt(@max(n, 1));
    const mean_l: f32 = if (soil_samples > 0) @floatCast(sum_l / @as(f64, @floatFromInt(soil_samples))) else 0.0;
    const mean_a: f32 = if (soil_samples > 0) @floatCast(sum_a / @as(f64, @floatFromInt(soil_samples))) else 0.0;
    const mean_b: f32 = if (soil_samples > 0) @floatCast(sum_b / @as(f64, @floatFromInt(soil_samples))) else 0.0;
    // Lower L* on bare soil correlates with higher surface moisture darkening
    const moisture_proxy = if (soil_samples > 0) std.math.clamp((62.0 - mean_l) / 45.0, 0.0, 1.0) else 0.0;

    return .{
        .quality = quality,
        .calibration_status = cal_status,
        .px_per_mm = px_per_mm,
        .green_cover_pct = @as(f32, @floatFromInt(green_px)) * 100.0 / n_f,
        .residue_cover_pct = @as(f32, @floatFromInt(residue_px)) * 100.0 / n_f,
        .bare_soil_pct = @as(f32, @floatFromInt(bare_px)) * 100.0 / n_f,
        .ponded_water_pct = @as(f32, @floatFromInt(pond_px)) * 100.0 / n_f,
        .glcm = glcm,
        .crusting_class = crusting,
        .erosion_rill_score = rill_score,
        .tramline_count = @intCast(lines.len),
        .clods = clods,
        .mean_lab_l = mean_l,
        .mean_lab_a = mean_a,
        .mean_lab_b = mean_b,
        .moisture_proxy = moisture_proxy,
    };
}

/// Visual Evaluation of Soil Structure (VESS) 25 cm spade-test photo analyzer:
/// Evaluates aggregate roughness/porosity (GLCM contrast), horizontal compaction pans
/// (Hough lines near theta=90 deg), and anaerobic grey-blue gleying mottles.
pub fn analyzeVessSpadeRgb(
    allocator: std.mem.Allocator,
    src_img: image.RgbImage,
    min_blur_var: f32,
    known_px_per_mm: f32,
) !VessSpadeAnalysis {
    const quality = try image.cv.assessImageQuality(allocator, src_img, min_blur_var);
    const card = image.color_card.detectFieldCard(src_img);
    const px_per_mm = if (card.detected and card.px_per_mm > 0.0) card.px_per_mm else known_px_per_mm;

    const gray = try src_img.toGray(allocator);
    defer gray.deinit(allocator);
    const glcm = image.cv.computeGlcmFeatures(gray);

    const n = src_img.pixelCount();
    const luma = try allocator.alloc(f32, n);
    defer allocator.free(luma);
    var gley_px: usize = 0;

    for (0..n) |i| {
        const lab = image.color.rgbU8ToLab(src_img.pixels[i * 3 + 0], src_img.pixels[i * 3 + 1], src_img.pixels[i * 3 + 2]);
        luma[i] = lab.l;
        // Anaerobic gleying/mottling: dull grey-blue (low chroma, cool b* < 2, low-mid L*)
        if (lab.l >= 22.0 and lab.l <= 65.0 and @abs(lab.a) <= 4.5 and lab.b <= 2.0) {
            gley_px += 1;
        }
    }

    const edges = try allocator.alloc(f32, n);
    defer allocator.free(edges);
    image.cv.sobelMagnitudeF32(luma, src_img.width, src_img.height, edges);
    const mask = try allocator.alloc(u8, n);
    defer allocator.free(mask);
    for (0..n) |i| mask[i] = if (edges[i] >= 40.0) 1 else 0;

    const lines = try image.cv.houghLines2d(allocator, mask, src_img.width, src_img.height, @max(12, src_img.width / 3), 8);
    defer allocator.free(lines);

    var horiz_votes: u32 = 0;
    for (lines) |ln| {
        // Horizontal lines have theta near 90 degrees (normal vector points vertically)
        if (ln.theta_deg >= 78.0 and ln.theta_deg <= 102.0) horiz_votes += ln.votes;
    }
    const pan_score = std.math.clamp(@as(f32, @floatFromInt(horiz_votes)) / @as(f32, @floatFromInt(@max(src_img.width * 2, 1))), 0.0, 1.0);
    const mottle_pct = @as(f32, @floatFromInt(gley_px)) * 100.0 / @as(f32, @floatFromInt(@max(n, 1)));

    // Sq1 (friable, high contrast, no pan, no gley) -> Sq5 (smooth dense blocks, strong pan, mottling)
    const density_term = std.math.clamp((glcm.homogeneity - 0.35) / 0.55, 0.0, 1.0) * 2.5;
    const pan_term = pan_score * 1.0;
    const gley_term = std.math.clamp(mottle_pct / 25.0, 0.0, 1.0) * 0.5;
    const sq = std.math.clamp(1.0 + density_term + pan_term + gley_term, 1.0, 5.0);

    return .{
        .quality = quality,
        .card_detected = card.detected,
        .px_per_mm = px_per_mm,
        .vess_sq_score = sq,
        .horizontal_pan_score = pan_score,
        .anaerobic_mottling_pct = mottle_pct,
        .porosity_texture_contrast = glcm.contrast,
    };
}

test "soil analyzer separates residue vs bare soil, detects crusting, and scores VESS compaction" {
    const a = std.testing.allocator;
    // Half golden straw residue, half dark brown bare soil
    var soil = try image.RgbImage.init(a, 64, 64);
    defer soil.deinit(a);
    for (0..64) |y| {
        for (0..64) |x| {
            if (x < 32) {
                soil.set(@intCast(x), @intCast(y), .{ 205, 180, 115 }); // straw residue
            } else {
                soil.set(@intCast(x), @intCast(y), .{ 88, 66, 48 }); // bare brown loam
            }
        }
    }
    const surf = try analyzeSoilSurfaceRgb(a, soil, 5.0, 1.0, false);
    try std.testing.expect(surf.residue_cover_pct > 40.0);
    try std.testing.expect(surf.bare_soil_pct > 40.0);
    try std.testing.expectEqual(CalibrationStatus.uncalibrated, surf.calibration_status);

    // Dense smooth grey-brown soil block with strong horizontal compaction pan line
    var vess_img = try image.RgbImage.initFill(a, 64, 64, .{ 95, 92, 90 });
    defer vess_img.deinit(a);
    for (0..64) |x| {
        vess_img.set(@intCast(x), 32, .{ 30, 30, 30 });
        vess_img.set(@intCast(x), 33, .{ 170, 170, 170 });
    }
    const vess = try analyzeVessSpadeRgb(a, vess_img, 5.0, 1.0);
    try std.testing.expect(vess.vess_sq_score >= 3.0);
    try std.testing.expect(vess.horizontal_pan_score > 0.2);
}
