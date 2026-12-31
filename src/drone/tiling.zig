//! GSD-Aware Tiled Inference & Cross-Frame Ground Deduplication (pure-Zig SAHI replacement).
const std = @import("std");
const tensor = @import("tensor");
const image = @import("image");
const ml = @import("ml");
const VisionBackbone = @import("../models/VisionBackbone.zig");

pub const GroundFinding = struct {
    kind_id: u32, // 0=weed, 1=disease, 2=pest, 3=nutrient, 4=moisture, 5=compaction, 6=gap
    norm_x: f32,
    norm_y: f32,
    radius_norm: f32,
    confidence: f32,
    area_m2: f32,
};

/// Deduplicate detections across overlapping drone frames in normalized field space `[0..1]^2`.
/// Merges detections of the same `kind_id` whose centers fall within `merge_radius_norm`, keeping
/// the highest-confidence observation and preventing double counting of area or stand counts.
pub fn deduplicateGroundFindings(
    allocator: std.mem.Allocator,
    findings: []const GroundFinding,
    merge_radius_norm: f32,
) ![]GroundFinding {
    if (findings.len == 0) return try allocator.alloc(GroundFinding, 0);
    const sorted = try allocator.dupe(GroundFinding, findings);
    defer allocator.free(sorted);
    std.mem.sort(GroundFinding, sorted, {}, struct {
        fn gt(_: void, a: GroundFinding, b: GroundFinding) bool {
            return a.confidence > b.confidence;
        }
    }.gt);

    var kept: std.ArrayList(GroundFinding) = .empty;
    errdefer kept.deinit(allocator);
    const r2 = merge_radius_norm * merge_radius_norm;

    for (sorted) |cand| {
        var dup = false;
        for (kept.items) |k| {
            if (k.kind_id != cand.kind_id) continue;
            const dx = k.norm_x - cand.norm_x;
            const dy = k.norm_y - cand.norm_y;
            if (dx * dx + dy * dy <= r2) {
                dup = true;
                break;
            }
        }
        if (!dup) try kept.append(allocator, cand);
    }
    return kept.toOwnedSlice(allocator);
}

/// GSD-aware tiled RGB canopy anomaly scanner over a drone frame:
/// Slices into overlapping tiles, computes ExG green-cover drop & yellow/brown stress patches per tile,
/// optionally fuses neural `AgriculturalHeadBundle` biotic/abiotic stress probability per tile,
/// merges overlapping detections via `zig-tensor.vision.nmsBoxes` + `IoMin >= 0.65`, and maps to `[0..1]`.
pub fn scanDroneFrameTiles(
    allocator: std.mem.Allocator,
    img: image.RgbImage,
    tile_size: u32,
    overlap: f32,
    gsd_cm: f32,
) ![]tensor.vision.Box {
    return scanDroneFrameTilesWithBundle(allocator, img, tile_size, overlap, gsd_cm, null, null);
}

pub fn scanDroneFrameTilesWithBundle(
    allocator: std.mem.Allocator,
    img: image.RgbImage,
    tile_size: u32,
    overlap: f32,
    gsd_cm: f32,
    encoder: ?*const VisionBackbone.DinoV2Encoder,
    bundle: ?*const ml.nn.Heads.AgriculturalHeadBundle,
) ![]tensor.vision.Box {
    if (gsd_cm <= 0.0) return error.InvalidArgument;
    const tiles = try image.transform.planTiles(allocator, img.width, img.height, tile_size, overlap);
    defer allocator.free(tiles);

    var raw_boxes: std.ArrayList(tensor.vision.Box) = .empty;
    defer raw_boxes.deinit(allocator);

    const wf: f32 = @floatFromInt(img.width);
    const hf: f32 = @floatFromInt(img.height);

    for (tiles) |t| {
        var crop = try image.transform.cropRgb(allocator, img, t);
        defer crop.deinit(allocator);

        // Optional neural tile scoring (fuses biotic/abiotic probability when a trained bundle is loaded)
        var neural_stress_prob: f32 = -1.0;
        var neural_class_id: u32 = 1;
        if (bundle) |b| {
            const emb_dim = if (encoder) |enc| enc.outputDim() else VisionBackbone.AGRONOMIC_FEATURE_DIM;
            if (b.head.in_dim == emb_dim) {
                const emb = try allocator.alloc(f32, emb_dim);
                defer allocator.free(emb);
                if (encoder) |enc| {
                    try enc.extractEmbedding(allocator, crop, false, emb);
                } else {
                    try VisionBackbone.extractAgronomicFeatureEmbedding(allocator, crop, emb);
                }
                const l2p = try allocator.alloc(f32, b.head.num_classes);
                defer allocator.free(l2p);
                const pred = try b.scoreMultiView(allocator, emb, 1, l2p);
                neural_stress_prob = 1.0 - pred.l1_probs[0];
                neural_class_id = if (pred.l1_probs[2] > pred.l1_probs[1]) 3 else 1;
            }
        }

        const n = crop.pixelCount();
        const stress_mask = try allocator.alloc(u8, n);
        defer allocator.free(stress_mask);
        const scores = try allocator.alloc(f32, n);
        defer allocator.free(scores);

        for (0..n) |i| {
            const r = crop.pixels[i * 3 + 0];
            const g = crop.pixels[i * 3 + 1];
            const b = crop.pixels[i * 3 + 2];
            const lab = image.color.rgbU8ToLab(r, g, b);
            const stressed = (lab.l > 18.0 and lab.l < 84.0 and lab.a > -4.0 and lab.b > 18.0);
            stress_mask[i] = if (stressed) 1 else 0;
            scores[i] = if (stressed) std.math.clamp((lab.b - 15.0) / 50.0, 0.3, 0.99) else 0.0;
        }

        const regions = try image.cv.connectedComponents(allocator, stress_mask, scores, crop.width, crop.height, 16);
        defer allocator.free(regions);
        for (regions) |reg| {
            const fused_score = if (neural_stress_prob >= 0.0)
                std.math.clamp(reg.mean_score * 0.5 + neural_stress_prob * 0.5, 0.05, 0.99)
            else
                reg.mean_score;
            try raw_boxes.append(allocator, .{
                .x1 = @as(f32, @floatFromInt(t.x + reg.x1)) / wf,
                .y1 = @as(f32, @floatFromInt(t.y + reg.y1)) / hf,
                .x2 = @as(f32, @floatFromInt(t.x + reg.x2)) / wf,
                .y2 = @as(f32, @floatFromInt(t.y + reg.y2)) / hf,
                .score = fused_score,
                .class_id = neural_class_id,
            });
        }
        // If classical mask missed a subtle stress pattern that neural tile classifier strongly flagged
        if (regions.len == 0 and neural_stress_prob >= 0.72) {
            try raw_boxes.append(allocator, .{
                .x1 = @as(f32, @floatFromInt(t.x)) / wf,
                .y1 = @as(f32, @floatFromInt(t.y)) / hf,
                .x2 = @as(f32, @floatFromInt(t.x + t.width)) / wf,
                .y2 = @as(f32, @floatFromInt(t.y + t.height)) / hf,
                .score = neural_stress_prob,
                .class_id = neural_class_id,
            });
        }
    }

    const kept_idx = try tensor.vision.nmsBoxes(allocator, raw_boxes.items, 0.35, 0.35, false, 64);
    defer allocator.free(kept_idx);

    // Suppress clipped tile-border fragments whose area is mostly contained inside a larger box
    // (standard IoU misses tile-edge fragments with ~0.33 IoU even when 100% contained!).
    var merged: std.ArrayList(tensor.vision.Box) = .empty;
    errdefer merged.deinit(allocator);
    for (kept_idx) |idx| {
        const b = raw_boxes.items[idx];
        const b_area = tensor.vision.boxArea(b);
        var contained = false;
        for (merged.items) |*m| {
            if (m.class_id != b.class_id) continue;
            const ix1 = @max(m.x1, b.x1);
            const iy1 = @max(m.y1, b.y1);
            const ix2 = @min(m.x2, b.x2);
            const iy2 = @min(m.y2, b.y2);
            const inter = @max(0.0, ix2 - ix1) * @max(0.0, iy2 - iy1);
            const min_area = @min(tensor.vision.boxArea(m.*), b_area);
            if (min_area > 0.0 and (inter / min_area) >= 0.65) {
                // Expand kept box to union and keep highest score
                m.x1 = @min(m.x1, b.x1);
                m.y1 = @min(m.y1, b.y1);
                m.x2 = @max(m.x2, b.x2);
                m.y2 = @max(m.y2, b.y2);
                m.score = @max(m.score, b.score);
                contained = true;
                break;
            }
        }
        if (!contained) try merged.append(allocator, b);
    }
    return merged.toOwnedSlice(allocator);
}

test "scanDroneFrameTiles merges cross-tile seam boxes and deduplicateGroundFindings removes overlaps" {
    const a = std.testing.allocator;
    // Healthy green canopy with one yellow-brown stress patch right across the x=64 tile boundary
    var frame = try image.RgbImage.initFill(a, 128, 128, .{ 35, 145, 45 });
    defer frame.deinit(a);
    for (48..72) |y| {
        for (54..74) |x| frame.set(@intCast(x), @intCast(y), .{ 195, 165, 50 });
    }
    const boxes = try scanDroneFrameTiles(a, frame, 80, 0.35, 1.5);
    defer a.free(boxes);
    try std.testing.expectEqual(@as(usize, 1), boxes.len);

    // Cross-frame deduplication collapses overlapping observations of the same patch
    const dups = [_]GroundFinding{
        .{ .kind_id = 1, .norm_x = 0.50, .norm_y = 0.50, .radius_norm = 0.02, .confidence = 0.88, .area_m2 = 12.0 },
        .{ .kind_id = 1, .norm_x = 0.505, .norm_y = 0.498, .radius_norm = 0.02, .confidence = 0.74, .area_m2 = 11.0 },
        .{ .kind_id = 0, .norm_x = 0.505, .norm_y = 0.498, .radius_norm = 0.02, .confidence = 0.81, .area_m2 = 4.0 },
    };
    const dedup = try deduplicateGroundFindings(a, &dups, 0.02);
    defer a.free(dedup);
    try std.testing.expectEqual(@as(usize, 2), dedup.len);
    try std.testing.expectApproxEqAbs(@as(f32, 0.88), dedup[0].confidence, 1e-5);
}
