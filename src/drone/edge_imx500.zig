//! Shared Raspberry Pi 5 + Sony IMX500 AI Camera postprocessing bridge (`zig-camera` alignment).
//! Converts raw normalized IMX500 CNN detection tensors `[y1, x1, y2, x2, score, class_id]`
//! through `zig-tensor.vision.nmsBoxes` into canonical `GroundFinding` detections.
const std = @import("std");
const tensor = @import("tensor");
const tiling = @import("tiling.zig");

pub const Imx500RawDetection = struct {
    y1: f32,
    x1: f32,
    y2: f32,
    x2: f32,
    score: f32,
    class_id: u32,
};

pub fn postprocessImx500Detections(
    allocator: std.mem.Allocator,
    raw: []const Imx500RawDetection,
    score_threshold: f32,
    iou_threshold: f32,
    frame_area_m2: f32,
) ![]tiling.GroundFinding {
    if (raw.len == 0) return try allocator.alloc(tiling.GroundFinding, 0);
    const boxes = try allocator.alloc(tensor.vision.Box, raw.len);
    defer allocator.free(boxes);
    for (raw, 0..) |d, i| {
        boxes[i] = .{
            .x1 = std.math.clamp(d.x1, 0.0, 1.0),
            .y1 = std.math.clamp(d.y1, 0.0, 1.0),
            .x2 = std.math.clamp(d.x2, 0.0, 1.0),
            .y2 = std.math.clamp(d.y2, 0.0, 1.0),
            .score = d.score,
            .class_id = d.class_id,
        };
    }

    const kept = try tensor.vision.nmsBoxes(allocator, boxes, iou_threshold, score_threshold, false, 64);
    defer allocator.free(kept);

    const out = try allocator.alloc(tiling.GroundFinding, kept.len);
    for (kept, 0..) |idx, i| {
        const b = boxes[idx];
        const area_frac = tensor.vision.boxArea(b);
        out[i] = .{
            .kind_id = b.class_id,
            .norm_x = (b.x1 + b.x2) * 0.5,
            .norm_y = (b.y1 + b.y2) * 0.5,
            .radius_norm = @max(b.x2 - b.x1, b.y2 - b.y1) * 0.5,
            .confidence = b.score,
            .area_m2 = @max(0.1, area_frac * frame_area_m2),
        };
    }
    return out;
}

test "postprocessImx500Detections filters low-score boxes and applies class-aware NMS" {
    const a = std.testing.allocator;
    const raw = [_]Imx500RawDetection{
        .{ .y1 = 0.2, .x1 = 0.2, .y2 = 0.4, .x2 = 0.4, .score = 0.91, .class_id = 0 },
        .{ .y1 = 0.21, .x1 = 0.21, .y2 = 0.41, .x2 = 0.41, .score = 0.72, .class_id = 0 }, // suppressed
        .{ .y1 = 0.6, .x1 = 0.6, .y2 = 0.7, .x2 = 0.7, .score = 0.25, .class_id = 1 }, // below threshold
    };
    const out = try postprocessImx500Detections(a, &raw, 0.5, 0.45, 100.0);
    defer a.free(out);
    try std.testing.expectEqual(@as(usize, 1), out.len);
    try std.testing.expectApproxEqAbs(@as(f32, 0.91), out[0].confidence, 1e-5);
}
