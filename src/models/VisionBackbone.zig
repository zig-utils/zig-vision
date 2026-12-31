//! Layer 2 Pure-Zig Neural Vision Runners built exclusively on `zig-tensor`, `zig-image`, and `zig-ml`:
//! - `DinoV2Encoder`: ViT patch embed -> CLS + optional register tokens + 2D bicubic pos_embed
//!   interpolation -> N VitBlocks (with LayerScale) -> LayerNorm -> L2-norm CLS, with full
//!   `.safetensors` weight loading & saving.
//! - `ConvNeXtEncoder`: 4x4 stem -> multi-stage ConvNeXt pyramid (with `ConvNeXtDownsample`
//!   transitions) -> GlobalAvgPool2d -> L2-norm embedding, with `.safetensors` loading & saving.
//! - `extractAgronomicFeatureEmbedding`: deterministic 32-dim L2-normalized visual descriptor
//!   combining colorimetry, dew-filtered plant pathology ratios, GLCM texture, edges, and HSV/Lab
//!   moments so training, OOD prototypes, and caching work immediately even without a large backbone.
const std = @import("std");
const tensor = @import("tensor");
const image = @import("image");
const ml = @import("ml");

const IMAGENET_MEAN = [3]f32{ 0.485, 0.456, 0.406 };
const IMAGENET_STD = [3]f32{ 0.229, 0.224, 0.225 };

pub const AGRONOMIC_FEATURE_DIM: usize = 32;

/// Deterministic 32-dim L2-normalized visual embedding derived directly from image pixels
/// (CIELAB moments, ExG vegetation distribution, dew-masked pathology ratios, GLCM texture,
/// Sobel edge density, and spatial quadrant asymmetry).
pub fn extractAgronomicFeatureEmbedding(
    allocator: std.mem.Allocator,
    img: image.RgbImage,
    out_emb: []f32,
) !void {
    if (out_emb.len < AGRONOMIC_FEATURE_DIM) return error.InvalidArgument;
    @memset(out_emb[0..AGRONOMIC_FEATURE_DIM], 0.0);

    var work = if (img.width > 256 or img.height > 256)
        try image.transform.resizeBilinearRgb(allocator, img, @min(img.width, 256), @min(img.height, 256))
    else
        try img.clone(allocator);
    defer work.deinit(allocator);

    const n = work.pixelCount();
    const nf: f64 = @floatFromInt(@max(n, 1));
    const dew = try allocator.alloc(u8, n);
    defer allocator.free(dew);
    const dew_frac = image.color.detectSpecularDewMask(work.pixels, dew, 90.0, 7.5);

    var sum_l: f64 = 0;
    var sum_a: f64 = 0;
    var sum_b: f64 = 0;
    var sum_l2: f64 = 0;
    var sum_a2: f64 = 0;
    var sum_b2: f64 = 0;
    var green_cnt: f64 = 0;
    var chloro_cnt: f64 = 0;
    var rust_cnt: f64 = 0;
    var necro_cnt: f64 = 0;
    var mildew_cnt: f64 = 0;
    var residue_cnt: f64 = 0;
    var pond_cnt: f64 = 0;
    var bare_cnt: f64 = 0;
    var q_green = [4]f64{ 0, 0, 0, 0 };
    var q_stress = [4]f64{ 0, 0, 0, 0 };
    var hue_bins = [6]f64{ 0, 0, 0, 0, 0, 0 };

    const half_w = work.width / 2;
    const half_h = work.height / 2;
    const luma = try allocator.alloc(f32, n);
    defer allocator.free(luma);

    for (0..work.height) |y_u| {
        const y: u32 = @intCast(y_u);
        for (0..work.width) |x_u| {
            const x: u32 = @intCast(x_u);
            const i = y_u * @as(usize, work.width) + x_u;
            const r = work.pixels[i * 3 + 0];
            const g = work.pixels[i * 3 + 1];
            const b = work.pixels[i * 3 + 2];
            const lab = image.color.rgbU8ToLab(r, g, b);
            const hsv = image.color.rgbU8ToHsv(r, g, b);
            luma[i] = lab.l;

            sum_l += lab.l;
            sum_a += lab.a;
            sum_b += lab.b;
            sum_l2 += lab.l * lab.l;
            sum_a2 += lab.a * lab.a;
            sum_b2 += lab.b * lab.b;

            const h_bin = @min(@as(usize, 5), @as(usize, @intFromFloat(@floor(hsv.h / 60.0))));
            hue_bins[h_bin] += 1.0;

            if (dew[i] != 0) continue;
            const exg: i32 = 2 * @as(i32, g) - @as(i32, r) - @as(i32, b);
            const chroma = @sqrt(lab.a * lab.a + lab.b * lab.b);
            const q: usize = (if (y >= half_h) @as(usize, 2) else 0) + (if (x >= half_w) @as(usize, 1) else 0);

            if (exg >= 24 and lab.a < -8.0 and lab.l >= 18.0 and lab.l <= 82.0) {
                green_cnt += 1.0;
                q_green[q] += 1.0;
            } else if (lab.l >= 24.0 and lab.l <= 66.0 and lab.a >= 14.0 and lab.b >= 20.0) {
                rust_cnt += 1.0;
                q_stress[q] += 1.0;
            } else if (lab.l >= 10.0 and lab.l <= 42.0 and lab.a >= 3.0 and lab.a <= 22.0 and lab.b >= 8.0 and lab.b <= 28.0) {
                necro_cnt += 1.0;
                q_stress[q] += 1.0;
            } else if (lab.l >= 42.0 and lab.l <= 88.0 and lab.b >= 24.0 and lab.a >= -14.0 and lab.a <= 14.0 and g >= b + 20) {
                chloro_cnt += 1.0;
                q_stress[q] += 1.0;
            } else if (lab.l >= 72.0 and lab.l < 90.0 and chroma <= 11.0 and g >= b) {
                mildew_cnt += 1.0;
                q_stress[q] += 1.0;
            } else if ((lab.b < -4.0 and lab.l > 25.0) or (lab.l > 82.0 and @abs(lab.a) < 5.0 and @abs(lab.b) < 6.0)) {
                pond_cnt += 1.0;
            } else if (lab.l >= 56.0 and lab.b >= 14.0 and lab.a >= -4.0 and lab.a <= 14.0) {
                residue_cnt += 1.0;
            } else {
                bare_cnt += 1.0;
            }
        }
    }

    const gray = try work.toGray(allocator);
    defer gray.deinit(allocator);
    const glcm = image.cv.computeGlcmFeatures(gray);

    const edges = try allocator.alloc(f32, n);
    defer allocator.free(edges);
    image.cv.sobelMagnitudeF32(luma, work.width, work.height, edges);
    var edge_sum: f64 = 0;
    var strong_edges: f64 = 0;
    for (edges) |e| {
        edge_sum += e;
        if (e >= 40.0) strong_edges += 1.0;
    }

    const mean_l = sum_l / nf;
    const mean_a = sum_a / nf;
    const mean_b = sum_b / nf;
    const std_l = @sqrt(@max(0.0, sum_l2 / nf - mean_l * mean_l));
    const std_a = @sqrt(@max(0.0, sum_a2 / nf - mean_a * mean_a));
    const std_b = @sqrt(@max(0.0, sum_b2 / nf - mean_b * mean_b));
    const q_norm = nf / 4.0;

    out_emb[0] = @floatCast(mean_l / 100.0);
    out_emb[1] = @floatCast(mean_a / 60.0);
    out_emb[2] = @floatCast(mean_b / 60.0);
    out_emb[3] = @floatCast(std_l / 50.0);
    out_emb[4] = @floatCast(std_a / 40.0);
    out_emb[5] = @floatCast(std_b / 40.0);
    out_emb[6] = @floatCast(green_cnt / nf);
    out_emb[7] = @floatCast(chloro_cnt / nf);
    out_emb[8] = @floatCast(rust_cnt / nf);
    out_emb[9] = @floatCast(necro_cnt / nf);
    out_emb[10] = @floatCast(mildew_cnt / nf);
    out_emb[11] = @floatCast(residue_cnt / nf);
    out_emb[12] = @floatCast(pond_cnt / nf);
    out_emb[13] = @floatCast(bare_cnt / nf);
    out_emb[14] = dew_frac;
    out_emb[15] = @min(1.0, glcm.contrast / 20.0);
    out_emb[16] = glcm.homogeneity;
    out_emb[17] = glcm.energy;
    out_emb[18] = @floatCast(@min(1.0, (edge_sum / nf) / 80.0));
    out_emb[19] = @floatCast(strong_edges / nf);
    for (0..4) |q| {
        out_emb[20 + q] = @floatCast(q_green[q] / @max(q_norm, 1.0));
        out_emb[24 + q] = @floatCast(q_stress[q] / @max(q_norm, 1.0));
    }
    for (0..4) |h| {
        out_emb[28 + h] = @floatCast(hue_bins[h] / nf);
    }

    tensor.ops.l2NormalizeRowsInplace(out_emb[0..AGRONOMIC_FEATURE_DIM], 1, AGRONOMIC_FEATURE_DIM, 1e-12);
}

/// Generate one of the 4 dihedral flip/rotate views (`0=orig, 1=mirror_h, 2=mirror_v, 3=rot180`).
pub fn makeD4Variant(allocator: std.mem.Allocator, img: image.RgbImage, variant: u8) !image.RgbImage {
    return switch (variant % 4) {
        0 => img.clone(allocator),
        1 => image.transform.applyOrientationRgb(allocator, img, .mirror_h),
        2 => image.transform.applyOrientationRgb(allocator, img, .mirror_v),
        else => image.transform.applyOrientationRgb(allocator, img, .rotate_180),
    };
}

/// Extract deterministic 32-dim embedding averaged over `tta_views` (`1` or `4` D4 views) + L2-normalized.
pub fn extractAgronomicFeatureEmbeddingTta(
    allocator: std.mem.Allocator,
    img: image.RgbImage,
    tta_views: u8,
    out_emb: []f32,
) !void {
    if (out_emb.len < AGRONOMIC_FEATURE_DIM) return error.InvalidArgument;
    const n_views: u8 = if (tta_views <= 1) 1 else 4;
    if (n_views == 1) {
        return extractAgronomicFeatureEmbedding(allocator, img, out_emb);
    }
    var acc: [AGRONOMIC_FEATURE_DIM]f32 = @splat(0.0);
    var tmp: [AGRONOMIC_FEATURE_DIM]f32 = undefined;
    for (0..n_views) |v| {
        var var_img = try makeD4Variant(allocator, img, @intCast(v));
        defer var_img.deinit(allocator);
        try extractAgronomicFeatureEmbedding(allocator, var_img, &tmp);
        for (0..AGRONOMIC_FEATURE_DIM) |i| acc[i] += tmp[i];
    }
    const inv: f32 = 1.0 / @as(f32, @floatFromInt(n_views));
    for (0..AGRONOMIC_FEATURE_DIM) |i| out_emb[i] = acc[i] * inv;
    tensor.ops.l2NormalizeRowsInplace(out_emb[0..AGRONOMIC_FEATURE_DIM], 1, AGRONOMIC_FEATURE_DIM, 1e-12);
}

/// Compute an `8x8` deterministic spatial stress saliency heatmap (`[0..1]` per cell) and
/// the tight normalized hotspot bounding box `[x1, y1, x2, y2]` directly from image pixels.
pub fn extractAgronomicSaliencyGrid(
    allocator: std.mem.Allocator,
    img: image.RgbImage,
    out_cells: *[64]f32,
    out_hotspot_box: *[4]f32,
) !void {
    const grid: usize = 8;
    var work = if (img.width > 256 or img.height > 256)
        try image.transform.resizeBilinearRgb(allocator, img, @min(img.width, 256), @min(img.height, 256))
    else
        try img.clone(allocator);
    defer work.deinit(allocator);

    const n = work.pixelCount();
    const dew = try allocator.alloc(u8, n);
    defer allocator.free(dew);
    _ = image.color.detectSpecularDewMask(work.pixels, dew, 90.0, 7.5);

    var cell_stress: [64]f64 = @splat(0.0);
    var cell_total: [64]f64 = @splat(0.0);
    for (0..work.height) |y_u| {
        const gy = @min(grid - 1, (y_u * grid) / @max(@as(usize, work.height), 1));
        for (0..work.width) |x_u| {
            const gx = @min(grid - 1, (x_u * grid) / @max(@as(usize, work.width), 1));
            const i = y_u * @as(usize, work.width) + x_u;
            const ci = gy * grid + gx;
            cell_total[ci] += 1.0;
            if (dew[i] != 0) continue;
            const r = work.pixels[i * 3 + 0];
            const g = work.pixels[i * 3 + 1];
            const b = work.pixels[i * 3 + 2];
            const exg: i32 = 2 * @as(i32, g) - @as(i32, r) - @as(i32, b);
            const lab = image.color.rgbU8ToLab(r, g, b);
            const is_healthy = (exg >= 24 and lab.a < -8.0 and lab.l >= 18.0 and lab.l <= 82.0);
            if (!is_healthy) {
                const is_rust = (lab.l >= 24.0 and lab.l <= 66.0 and lab.a >= 14.0 and lab.b >= 20.0);
                const is_necro = (lab.l >= 10.0 and lab.l <= 42.0 and lab.a >= 3.0 and lab.a <= 22.0 and lab.b >= 8.0 and lab.b <= 28.0);
                const is_chloro = (lab.l >= 42.0 and lab.l <= 88.0 and lab.b >= 24.0 and lab.a >= -14.0 and lab.a <= 14.0 and g >= b + 20);
                if (is_rust or is_necro or is_chloro) cell_stress[ci] += 1.0;
            }
        }
    }

    var max_v: f32 = 0.0;
    for (0..64) |ci| {
        const frac: f32 = if (cell_total[ci] > 0.0) @floatCast(cell_stress[ci] / cell_total[ci]) else 0.0;
        out_cells[ci] = frac;
        if (frac > max_v) max_v = frac;
    }
    var x1: f32 = 1.0;
    var y1: f32 = 1.0;
    var x2: f32 = 0.0;
    var y2: f32 = 0.0;
    if (max_v > 0.02) {
        for (0..64) |ci| {
            out_cells[ci] /= max_v;
            if (out_cells[ci] >= 0.45) {
                const gx: f32 = @floatFromInt(ci % grid);
                const gy: f32 = @floatFromInt(ci / grid);
                x1 = @min(x1, gx / 8.0);
                y1 = @min(y1, gy / 8.0);
                x2 = @max(x2, (gx + 1.0) / 8.0);
                y2 = @max(y2, (gy + 1.0) / 8.0);
            }
        }
    }
    if (x2 > x1 and y2 > y1) {
        out_hotspot_box.* = .{ x1, y1, x2, y2 };
    } else {
        out_hotspot_box.* = .{ 0, 0, 0, 0 };
    }
}

/// Crop a native-pixel sub-image around a normalized bounding box `[x1, y1, x2, y2]` expanded by
/// `pad_frac` (e.g. `0.15`), preserving 0.2 mm fungal pycnidia and rust pustules at native resolution.
pub fn cropNormalizedBoxRgb(
    allocator: std.mem.Allocator,
    img: image.RgbImage,
    box: [4]f32,
    pad_frac: f32,
) !image.RgbImage {
    const bw = @max(0.05, box[2] - box[0]);
    const bh = @max(0.05, box[3] - box[1]);
    const pad_x = bw * pad_frac;
    const pad_y = bh * pad_frac;
    const nx1 = std.math.clamp(box[0] - pad_x, 0.0, 0.95);
    const ny1 = std.math.clamp(box[1] - pad_y, 0.0, 0.95);
    const nx2 = std.math.clamp(box[2] + pad_x, nx1 + 0.05, 1.0);
    const ny2 = std.math.clamp(box[3] + pad_y, ny1 + 0.05, 1.0);

    const wf: f32 = @floatFromInt(img.width);
    const hf: f32 = @floatFromInt(img.height);
    const px1: u32 = @min(img.width - 1, @as(u32, @intFromFloat(@floor(nx1 * wf))));
    const py1: u32 = @min(img.height - 1, @as(u32, @intFromFloat(@floor(ny1 * hf))));
    const px2: u32 = @min(img.width, @max(px1 + 1, @as(u32, @intFromFloat(@ceil(nx2 * wf)))));
    const py2: u32 = @min(img.height, @max(py1 + 1, @as(u32, @intFromFloat(@ceil(ny2 * hf)))));
    const cw = px2 - px1;
    const ch = py2 - py1;

    var out = try image.RgbImage.init(allocator, cw, ch);
    for (0..ch) |y| {
        const src_row = (@as(usize, py1) + y) * @as(usize, img.width) + @as(usize, px1);
        const dst_row = y * @as(usize, cw);
        @memcpy(out.pixels[dst_row * 3 .. (dst_row + cw) * 3], img.pixels[src_row * 3 .. (src_row + cw) * 3]);
    }
    return out;
}
fn findTensorName(parsed: *const tensor.formats.safetensors.ParsedSafetensors, candidates: []const []const u8) ?[]const u8 {
    for (candidates) |name| {
        if (parsed.hasTensor(name)) return name;
    }
    return null;
}

pub const DinoV2Encoder = struct {
    input_size: u32,
    patch_size: usize,
    embed_dim: usize,
    num_heads: usize,
    num_registers: usize,
    pos_grid_size: usize, // spatial grid size of stored `pos_embed` (interpolated via bicubic if different)
    patch_weight: tensor.WeightMatrix, // [D, 3 * P * P]
    patch_bias: []f32, // [D]
    cls_token: []f32, // [D]
    register_tokens: ?[]f32, // [num_registers * D]
    pos_embed: []f32, // [(1 + pos_grid_size^2) * D]
    blocks: []ml.nn.Blocks.VitBlock,
    norm_gamma: []f32,
    norm_beta: []f32,

    pub fn initRandom(
        allocator: std.mem.Allocator,
        input_size: u32,
        patch_size: usize,
        embed_dim: usize,
        num_heads: usize,
        depth: usize,
        seed: u64,
    ) !DinoV2Encoder {
        return initRandomWithRegisters(allocator, input_size, patch_size, embed_dim, num_heads, depth, 0, seed);
    }

    pub fn initRandomWithRegisters(
        allocator: std.mem.Allocator,
        input_size: u32,
        patch_size: usize,
        embed_dim: usize,
        num_heads: usize,
        depth: usize,
        num_registers: usize,
        seed: u64,
    ) !DinoV2Encoder {
        if (input_size % patch_size != 0) return error.InvalidArgument;
        const grid = @as(usize, input_size) / patch_size;
        const n_pos = 1 + grid * grid;
        var rng = std.Random.DefaultPrng.init(seed);
        const r = rng.random();

        const fan_in = 3 * patch_size * patch_size;
        const pw_raw = try allocator.alloc(f32, embed_dim * fan_in);
        defer allocator.free(pw_raw);
        for (pw_raw) |*v| v.* = (r.float(f32) - 0.5) * 0.04;
        var pw = try tensor.WeightMatrix.fromF32(allocator, embed_dim, fan_in, pw_raw);
        errdefer pw.deinit(allocator);

        const pb = try allocator.alloc(f32, embed_dim);
        @memset(pb, 0.0);
        const cls = try allocator.alloc(f32, embed_dim);
        for (cls) |*v| v.* = (r.float(f32) - 0.5) * 0.02;
        const regs: ?[]f32 = if (num_registers > 0) blk: {
            const buf = try allocator.alloc(f32, num_registers * embed_dim);
            for (buf) |*v| v.* = (r.float(f32) - 0.5) * 0.02;
            break :blk buf;
        } else null;
        const pos = try allocator.alloc(f32, n_pos * embed_dim);
        for (pos) |*v| v.* = (r.float(f32) - 0.5) * 0.02;

        const blocks = try allocator.alloc(ml.nn.Blocks.VitBlock, depth);
        for (0..depth) |i| {
            blocks[i] = try ml.nn.Blocks.VitBlock.initRandom(allocator, embed_dim, num_heads, 2, seed + i + 1);
        }
        const ng = try allocator.alloc(f32, embed_dim);
        @memset(ng, 1.0);
        const nb = try allocator.alloc(f32, embed_dim);
        @memset(nb, 0.0);

        return .{
            .input_size = input_size,
            .patch_size = patch_size,
            .embed_dim = embed_dim,
            .num_heads = num_heads,
            .num_registers = num_registers,
            .pos_grid_size = grid,
            .patch_weight = pw,
            .patch_bias = pb,
            .cls_token = cls,
            .register_tokens = regs,
            .pos_embed = pos,
            .blocks = blocks,
            .norm_gamma = ng,
            .norm_beta = nb,
        };
    }

    pub fn deinit(self: *DinoV2Encoder, allocator: std.mem.Allocator) void {
        self.patch_weight.deinit(allocator);
        allocator.free(self.patch_bias);
        allocator.free(self.cls_token);
        if (self.register_tokens) |regs| allocator.free(regs);
        allocator.free(self.pos_embed);
        for (self.blocks) |*b| b.deinit(allocator);
        allocator.free(self.blocks);
        allocator.free(self.norm_gamma);
        allocator.free(self.norm_beta);
    }

    /// Serialize DINOv2 encoder weights into standard `.safetensors` bytes (timm/DINOv2 naming).
    pub fn saveSafetensorsBytes(self: *const DinoV2Encoder, allocator: std.mem.Allocator) ![]u8 {
        const st = tensor.formats.safetensors;
        var list: std.ArrayList(st.WriteTensor) = .empty;
        defer list.deinit(allocator);
        var owned_names: std.ArrayList([]u8) = .empty;
        defer {
            for (owned_names.items) |nm| allocator.free(nm);
            owned_names.deinit(allocator);
        }
        var owned_shapes: std.ArrayList([]usize) = .empty;
        defer {
            for (owned_shapes.items) |sh| allocator.free(sh);
            owned_shapes.deinit(allocator);
        }
        var owned_f32: std.ArrayList([]f32) = .empty;
        defer {
            for (owned_f32.items) |buf| allocator.free(buf);
            owned_f32.deinit(allocator);
        }

        const pushF32 = struct {
            fn call(
                a: std.mem.Allocator,
                l: *std.ArrayList(st.WriteTensor),
                shs: *std.ArrayList([]usize),
                name: []const u8,
                shape: []const usize,
                data: []const f32,
            ) !void {
                const s = try a.dupe(usize, shape);
                try shs.append(a, s);
                try l.append(a, .{ .name = name, .dtype = .f32, .shape = s, .data = std.mem.sliceAsBytes(data) });
            }
        }.call;

        const dumpWm = struct {
            fn call(a: std.mem.Allocator, bufs: *std.ArrayList([]f32), wm: *const tensor.WeightMatrix) ![]f32 {
                const buf = try a.alloc(f32, wm.rows * wm.cols);
                for (0..wm.rows) |r| tensor.quant.dequantizeRow(wm.qtype, wm.rowSlice(r), buf[r * wm.cols .. (r + 1) * wm.cols]);
                try bufs.append(a, buf);
                return buf;
            }
        }.call;

        const pw_f32 = try dumpWm(allocator, &owned_f32, &self.patch_weight);
        try pushF32(allocator, &list, &owned_shapes, "patch_embed.proj.weight", &.{ self.embed_dim, 3, self.patch_size, self.patch_size }, pw_f32);
        try pushF32(allocator, &list, &owned_shapes, "patch_embed.proj.bias", &.{self.embed_dim}, self.patch_bias);
        try pushF32(allocator, &list, &owned_shapes, "cls_token", &.{ 1, 1, self.embed_dim }, self.cls_token);
        if (self.register_tokens) |regs| {
            try pushF32(allocator, &list, &owned_shapes, "register_tokens", &.{ 1, self.num_registers, self.embed_dim }, regs);
        }
        try pushF32(allocator, &list, &owned_shapes, "pos_embed", &.{ 1, 1 + self.pos_grid_size * self.pos_grid_size, self.embed_dim }, self.pos_embed);
        try pushF32(allocator, &list, &owned_shapes, "norm.weight", &.{self.embed_dim}, self.norm_gamma);
        try pushF32(allocator, &list, &owned_shapes, "norm.bias", &.{self.embed_dim}, self.norm_beta);

        for (self.blocks, 0..) |*blk, i| {
            const pfx = try std.fmt.allocPrint(allocator, "blocks.{d}", .{i});
            try owned_names.append(allocator, pfx);
            const names = [_][]const u8{
                "norm1.weight",     "norm1.bias",     "attn.qkv.weight", "attn.qkv.bias",
                "attn.proj.weight", "attn.proj.bias", "ls1.gamma",       "norm2.weight",
                "norm2.bias",       "mlp.fc1.weight", "mlp.fc1.bias",    "mlp.fc2.weight",
                "mlp.fc2.bias",     "ls2.gamma",
            };
            var full: [14][]u8 = undefined;
            for (names, 0..) |nm, k| {
                full[k] = try std.fmt.allocPrint(allocator, "{s}.{s}", .{ pfx, nm });
                try owned_names.append(allocator, full[k]);
            }
            const qkv_f32 = try dumpWm(allocator, &owned_f32, &blk.qkv_weight);
            const proj_f32 = try dumpWm(allocator, &owned_f32, &blk.proj_weight);
            const fc1_f32 = try dumpWm(allocator, &owned_f32, &blk.fc1_weight);
            const fc2_f32 = try dumpWm(allocator, &owned_f32, &blk.fc2_weight);

            try pushF32(allocator, &list, &owned_shapes, full[0], &.{blk.dim}, blk.norm1_gamma);
            try pushF32(allocator, &list, &owned_shapes, full[1], &.{blk.dim}, blk.norm1_beta);
            try pushF32(allocator, &list, &owned_shapes, full[2], &.{ 3 * blk.dim, blk.dim }, qkv_f32);
            try pushF32(allocator, &list, &owned_shapes, full[3], &.{3 * blk.dim}, blk.qkv_bias);
            try pushF32(allocator, &list, &owned_shapes, full[4], &.{ blk.dim, blk.dim }, proj_f32);
            try pushF32(allocator, &list, &owned_shapes, full[5], &.{blk.dim}, blk.proj_bias);
            try pushF32(allocator, &list, &owned_shapes, full[6], &.{blk.dim}, blk.ls1_gamma);
            try pushF32(allocator, &list, &owned_shapes, full[7], &.{blk.dim}, blk.norm2_gamma);
            try pushF32(allocator, &list, &owned_shapes, full[8], &.{blk.dim}, blk.norm2_beta);
            try pushF32(allocator, &list, &owned_shapes, full[9], &.{ blk.mlp_dim, blk.dim }, fc1_f32);
            try pushF32(allocator, &list, &owned_shapes, full[10], &.{blk.mlp_dim}, blk.fc1_bias);
            try pushF32(allocator, &list, &owned_shapes, full[11], &.{ blk.dim, blk.mlp_dim }, fc2_f32);
            try pushF32(allocator, &list, &owned_shapes, full[12], &.{blk.dim}, blk.fc2_bias);
            try pushF32(allocator, &list, &owned_shapes, full[13], &.{blk.dim}, blk.ls2_gamma);
        }

        const meta = [_]st.MetaKV{
            .{ .key = "arch", .value = "dinov2" },
        };
        return st.writeToBytes(allocator, list.items, &meta);
    }

    /// Load a pretrained DINOv2 / ViT `.safetensors` checkpoint (timm or HuggingFace naming).
    /// Automatically detects `embed_dim`, `patch_size`, `depth`, `register_tokens`, LayerScale `ls1`/`ls2`,
    /// and supports any runtime `input_size` (using 2D bicubic `pos_embed` interpolation when grids differ!).
    pub fn loadSafetensorsBytes(
        allocator: std.mem.Allocator,
        bytes: []const u8,
        input_size_override: u32,
        num_heads: usize,
    ) !DinoV2Encoder {
        const st = tensor.formats.safetensors;
        var parsed = try st.parseHeader(allocator, bytes);
        defer parsed.deinit(allocator);

        const pw_name = findTensorName(&parsed, &.{
            "patch_embed.proj.weight",
            "embeddings.patch_embeddings.projection.weight",
        }) orelse return error.TensorNotFound;
        const pw_entry = parsed.get(pw_name).?;
        if (pw_entry.shape.len < 4) return error.InvalidModel;
        const embed_dim = pw_entry.shape[0];
        const patch_size = pw_entry.shape[2];
        const fan_in = 3 * patch_size * patch_size;
        if (embed_dim == 0 or patch_size == 0 or num_heads == 0 or embed_dim % num_heads != 0) return error.InvalidModel;

        const pos_name = findTensorName(&parsed, &.{ "pos_embed", "embeddings.position_embeddings" }) orelse return error.TensorNotFound;
        const pos_entry = parsed.get(pos_name).?;
        const n_pos_tokens = pos_entry.numel() / embed_dim;
        if (n_pos_tokens < 2) return error.InvalidModel;
        const pos_grid_size: usize = @intFromFloat(@round(@sqrt(@as(f64, @floatFromInt(n_pos_tokens - 1)))));
        if (1 + pos_grid_size * pos_grid_size != n_pos_tokens) return error.InvalidModel;

        const input_size: u32 = if (input_size_override > 0)
            input_size_override
        else
            @intCast(pos_grid_size * patch_size);
        if (input_size % patch_size != 0) return error.InvalidArgument;

        // Detect transformer depth by probing blocks.0, blocks.1, ... (or encoder.layer.0, ...)
        var depth: usize = 0;
        var use_hf_names = false;
        while (true) : (depth += 1) {
            var buf1: [64]u8 = undefined;
            const k1 = std.fmt.bufPrint(&buf1, "blocks.{d}.norm1.weight", .{depth}) catch break;
            if (parsed.hasTensor(k1)) continue;
            var buf2: [80]u8 = undefined;
            const k2 = std.fmt.bufPrint(&buf2, "encoder.layer.{d}.norm1.weight", .{depth}) catch break;
            if (parsed.hasTensor(k2)) {
                use_hf_names = true;
                continue;
            }
            break;
        }
        if (depth == 0) return error.InvalidModel;

        const pw_raw = try allocator.alloc(f32, embed_dim * fan_in);
        defer allocator.free(pw_raw);
        _ = try parsed.readIntoF32(pw_name, pw_raw);
        var patch_weight = try tensor.WeightMatrix.fromF32(allocator, embed_dim, fan_in, pw_raw);
        errdefer patch_weight.deinit(allocator);

        const patch_bias = try allocator.alloc(f32, embed_dim);
        errdefer allocator.free(patch_bias);
        if (findTensorName(&parsed, &.{ "patch_embed.proj.bias", "embeddings.patch_embeddings.projection.bias" })) |pb_n| {
            _ = try parsed.readIntoF32(pb_n, patch_bias);
        } else @memset(patch_bias, 0.0);

        const cls_token = try allocator.alloc(f32, embed_dim);
        errdefer allocator.free(cls_token);
        const cls_name = findTensorName(&parsed, &.{ "cls_token", "embeddings.cls_token" }) orelse return error.TensorNotFound;
        _ = try parsed.readIntoF32(cls_name, cls_token);

        var num_registers: usize = 0;
        var register_tokens: ?[]f32 = null;
        if (findTensorName(&parsed, &.{ "register_tokens", "embeddings.register_tokens" })) |reg_n| {
            const re = parsed.get(reg_n).?;
            num_registers = re.numel() / embed_dim;
            if (num_registers > 0) {
                const regs = try allocator.alloc(f32, num_registers * embed_dim);
                _ = try parsed.readIntoF32(reg_n, regs);
                register_tokens = regs;
            }
        }
        errdefer if (register_tokens) |r| allocator.free(r);

        const pos_embed = try allocator.alloc(f32, n_pos_tokens * embed_dim);
        errdefer allocator.free(pos_embed);
        _ = try parsed.readIntoF32(pos_name, pos_embed);

        const norm_gamma = try allocator.alloc(f32, embed_dim);
        errdefer allocator.free(norm_gamma);
        if (findTensorName(&parsed, &.{ "norm.weight", "layernorm.weight" })) |ng_n| {
            _ = try parsed.readIntoF32(ng_n, norm_gamma);
        } else @memset(norm_gamma, 1.0);

        const norm_beta = try allocator.alloc(f32, embed_dim);
        errdefer allocator.free(norm_beta);
        if (findTensorName(&parsed, &.{ "norm.bias", "layernorm.bias" })) |nb_n| {
            _ = try parsed.readIntoF32(nb_n, norm_beta);
        } else @memset(norm_beta, 0.0);

        const blocks = try allocator.alloc(ml.nn.Blocks.VitBlock, depth);
        var loaded_blocks: usize = 0;
        errdefer {
            for (0..loaded_blocks) |i| blocks[i].deinit(allocator);
            allocator.free(blocks);
        }

        for (0..depth) |i| {
            var pfx_buf: [48]u8 = undefined;
            const pfx = if (use_hf_names)
                try std.fmt.bufPrint(&pfx_buf, "encoder.layer.{d}", .{i})
            else
                try std.fmt.bufPrint(&pfx_buf, "blocks.{d}", .{i});

            var key_buf: [96]u8 = undefined;
            const fc1_key = try std.fmt.bufPrint(&key_buf, "{s}.mlp.fc1.weight", .{pfx});
            const fc1_entry = parsed.get(fc1_key) orelse return error.TensorNotFound;
            const mlp_dim = fc1_entry.shape[0];

            var blk = try ml.nn.Blocks.VitBlock.initRandom(allocator, embed_dim, num_heads, mlp_dim / embed_dim, 0);
            errdefer blk.deinit(allocator);

            _ = try parsed.readIntoF32(try std.fmt.bufPrint(&key_buf, "{s}.norm1.weight", .{pfx}), blk.norm1_gamma);
            _ = try parsed.readIntoF32(try std.fmt.bufPrint(&key_buf, "{s}.norm1.bias", .{pfx}), blk.norm1_beta);

            // Support fused `attn.qkv.weight` OR split HF `attention.attention.{query,key,value}.weight`
            const qkv_buf = try allocator.alloc(f32, 3 * embed_dim * embed_dim);
            defer allocator.free(qkv_buf);
            const qkv_key = try std.fmt.bufPrint(&key_buf, "{s}.attn.qkv.weight", .{pfx});
            if (parsed.hasTensor(qkv_key)) {
                _ = try parsed.readIntoF32(qkv_key, qkv_buf);
                _ = try parsed.readIntoF32(try std.fmt.bufPrint(&key_buf, "{s}.attn.qkv.bias", .{pfx}), blk.qkv_bias);
            } else {
                const dd = embed_dim * embed_dim;
                _ = try parsed.readIntoF32(try std.fmt.bufPrint(&key_buf, "{s}.attention.attention.query.weight", .{pfx}), qkv_buf[0..dd]);
                _ = try parsed.readIntoF32(try std.fmt.bufPrint(&key_buf, "{s}.attention.attention.key.weight", .{pfx}), qkv_buf[dd .. 2 * dd]);
                _ = try parsed.readIntoF32(try std.fmt.bufPrint(&key_buf, "{s}.attention.attention.value.weight", .{pfx}), qkv_buf[2 * dd .. 3 * dd]);
                _ = try parsed.readIntoF32(try std.fmt.bufPrint(&key_buf, "{s}.attention.attention.query.bias", .{pfx}), blk.qkv_bias[0..embed_dim]);
                _ = try parsed.readIntoF32(try std.fmt.bufPrint(&key_buf, "{s}.attention.attention.key.bias", .{pfx}), blk.qkv_bias[embed_dim .. 2 * embed_dim]);
                _ = try parsed.readIntoF32(try std.fmt.bufPrint(&key_buf, "{s}.attention.attention.value.bias", .{pfx}), blk.qkv_bias[2 * embed_dim .. 3 * embed_dim]);
            }
            blk.qkv_weight.deinit(allocator);
            blk.qkv_weight = try tensor.WeightMatrix.fromF32(allocator, 3 * embed_dim, embed_dim, qkv_buf);

            const proj_buf = try allocator.alloc(f32, embed_dim * embed_dim);
            defer allocator.free(proj_buf);
            const proj_key = try std.fmt.bufPrint(&key_buf, "{s}.attn.proj.weight", .{pfx});
            if (parsed.hasTensor(proj_key)) {
                _ = try parsed.readIntoF32(proj_key, proj_buf);
                _ = try parsed.readIntoF32(try std.fmt.bufPrint(&key_buf, "{s}.attn.proj.bias", .{pfx}), blk.proj_bias);
            } else {
                _ = try parsed.readIntoF32(try std.fmt.bufPrint(&key_buf, "{s}.attention.output.dense.weight", .{pfx}), proj_buf);
                _ = try parsed.readIntoF32(try std.fmt.bufPrint(&key_buf, "{s}.attention.output.dense.bias", .{pfx}), blk.proj_bias);
            }
            blk.proj_weight.deinit(allocator);
            blk.proj_weight = try tensor.WeightMatrix.fromF32(allocator, embed_dim, embed_dim, proj_buf);

            // Optional LayerScale 1 & 2 (`ls1.gamma` / `layer_scale1.lambda1`)
            if (parsed.hasTensor(try std.fmt.bufPrint(&key_buf, "{s}.ls1.gamma", .{pfx}))) {
                _ = try parsed.readIntoF32(try std.fmt.bufPrint(&key_buf, "{s}.ls1.gamma", .{pfx}), blk.ls1_gamma);
            } else if (parsed.hasTensor(try std.fmt.bufPrint(&key_buf, "{s}.layer_scale1.lambda1", .{pfx}))) {
                _ = try parsed.readIntoF32(try std.fmt.bufPrint(&key_buf, "{s}.layer_scale1.lambda1", .{pfx}), blk.ls1_gamma);
            }

            _ = try parsed.readIntoF32(try std.fmt.bufPrint(&key_buf, "{s}.norm2.weight", .{pfx}), blk.norm2_gamma);
            _ = try parsed.readIntoF32(try std.fmt.bufPrint(&key_buf, "{s}.norm2.bias", .{pfx}), blk.norm2_beta);

            const fc1_buf = try allocator.alloc(f32, mlp_dim * embed_dim);
            defer allocator.free(fc1_buf);
            _ = try parsed.readIntoF32(try std.fmt.bufPrint(&key_buf, "{s}.mlp.fc1.weight", .{pfx}), fc1_buf);
            _ = try parsed.readIntoF32(try std.fmt.bufPrint(&key_buf, "{s}.mlp.fc1.bias", .{pfx}), blk.fc1_bias);
            blk.fc1_weight.deinit(allocator);
            blk.fc1_weight = try tensor.WeightMatrix.fromF32(allocator, mlp_dim, embed_dim, fc1_buf);

            const fc2_buf = try allocator.alloc(f32, embed_dim * mlp_dim);
            defer allocator.free(fc2_buf);
            _ = try parsed.readIntoF32(try std.fmt.bufPrint(&key_buf, "{s}.mlp.fc2.weight", .{pfx}), fc2_buf);
            _ = try parsed.readIntoF32(try std.fmt.bufPrint(&key_buf, "{s}.mlp.fc2.bias", .{pfx}), blk.fc2_bias);
            blk.fc2_weight.deinit(allocator);
            blk.fc2_weight = try tensor.WeightMatrix.fromF32(allocator, embed_dim, mlp_dim, fc2_buf);

            if (parsed.hasTensor(try std.fmt.bufPrint(&key_buf, "{s}.ls2.gamma", .{pfx}))) {
                _ = try parsed.readIntoF32(try std.fmt.bufPrint(&key_buf, "{s}.ls2.gamma", .{pfx}), blk.ls2_gamma);
            } else if (parsed.hasTensor(try std.fmt.bufPrint(&key_buf, "{s}.layer_scale2.lambda1", .{pfx}))) {
                _ = try parsed.readIntoF32(try std.fmt.bufPrint(&key_buf, "{s}.layer_scale2.lambda1", .{pfx}), blk.ls2_gamma);
            }

            blocks[i] = blk;
            loaded_blocks += 1;
        }

        return .{
            .input_size = input_size,
            .patch_size = patch_size,
            .embed_dim = embed_dim,
            .num_heads = num_heads,
            .num_registers = num_registers,
            .pos_grid_size = pos_grid_size,
            .patch_weight = patch_weight,
            .patch_bias = patch_bias,
            .cls_token = cls_token,
            .register_tokens = register_tokens,
            .pos_embed = pos_embed,
            .blocks = blocks,
            .norm_gamma = norm_gamma,
            .norm_beta = norm_beta,
        };
    }

    /// Extract an L2-normalized `[embed_dim]` visual embedding from an `RgbImage`.
    /// Automatically interpolates 2D `pos_embed` via bicubic resampling when `input_size` differs
    /// from the pretrained grid, and appends optional register tokens.
    /// Official DINOv2 linear/pathology embedding dimension (`[CLS || mean_patch_tokens]` = `2 * embed_dim`).
    pub fn outputDim(self: *const DinoV2Encoder) usize {
        return self.embed_dim * 2;
    }

    /// Extract official DINOv2 `[CLS || mean_patch_tokens]` L2-normalized embedding (`2 * embed_dim`)
    /// and optionally write a `[grid x grid]` spatial saliency heatmap + top hotspot bounding box `[x1, y1, x2, y2]`.
    pub fn extractEmbeddingAndHeatmap(
        self: *const DinoV2Encoder,
        allocator: std.mem.Allocator,
        img: image.RgbImage,
        mask_foreground: bool,
        out_emb: []f32,
        out_heatmap: ?[]f32,
        out_grid_size: ?*usize,
        out_hotspot_box: ?*[4]f32,
    ) !void {
        return self.extractCamHeatmap(allocator, img, mask_foreground, null, out_emb, out_heatmap, out_grid_size, out_hotspot_box);
    }

    /// Extract official DINOv2 `[CLS || mean_patch_tokens]` L2-normalized embedding (`2 * embed_dim`)
    /// and optionally compute a `[grid x grid]` Class Activation Map (Patch-CAM) using a trained
    /// `AgriculturalHeadBundle` (when provided & matching `outputDim()`), fused with CLS-patch affinity
    /// and CIELAB agronomic stress density for razor-tight lesion localization.
    pub fn extractCamHeatmap(
        self: *const DinoV2Encoder,
        allocator: std.mem.Allocator,
        img: image.RgbImage,
        mask_foreground: bool,
        bundle_opt: ?*const ml.nn.Heads.AgriculturalHeadBundle,
        out_emb: []f32,
        out_heatmap: ?[]f32,
        out_grid_size: ?*usize,
        out_hotspot_box: ?*[4]f32,
    ) !void {
        const out_d = self.outputDim();
        if (out_emb.len < out_d) return error.InvalidArgument;
        var resized = try image.transform.resizeBilinearRgb(allocator, img, self.input_size, self.input_size);
        defer resized.deinit(allocator);

        const sz: usize = self.input_size;
        const grid = sz / self.patch_size;
        const n_patches = grid * grid;
        const patch_fg = try allocator.alloc(f32, n_patches);
        defer allocator.free(patch_fg);
        @memset(patch_fg, 1.0);

        if (mask_foreground) {
            const fg = try image.cv.segmentForegroundPlantMask(allocator, resized, 16);
            defer allocator.free(fg);
            // Preserve necrotic/chlorotic/rust lesions located INSIDE the leaf silhouette:
            // any pixel bounded on left+right AND top+bottom by green foliage belongs to the leaf!
            const row_min = try allocator.alloc(usize, sz);
            defer allocator.free(row_min);
            const row_max = try allocator.alloc(usize, sz);
            defer allocator.free(row_max);
            const col_min = try allocator.alloc(usize, sz);
            defer allocator.free(col_min);
            const col_max = try allocator.alloc(usize, sz);
            defer allocator.free(col_max);
            @memset(row_min, sz);
            @memset(row_max, 0);
            @memset(col_min, sz);
            @memset(col_max, 0);
            for (0..sz) |y| {
                for (0..sz) |x| {
                    if (fg[y * sz + x] != 0) {
                        if (x < row_min[y]) row_min[y] = x;
                        if (x > row_max[y]) row_max[y] = x;
                        if (y < col_min[x]) col_min[x] = y;
                        if (y > col_max[x]) col_max[x] = y;
                    }
                }
            }
            for (0..sz) |y| {
                if (row_min[y] >= row_max[y]) continue;
                for (row_min[y]..row_max[y] + 1) |x| {
                    if (y >= col_min[x] and y <= col_max[x]) {
                        fg[y * sz + x] = 1;
                    }
                }
            }

            var fg_px: usize = 0;
            for (fg) |m| if (m != 0) {
                fg_px += 1;
            };
            if (fg_px * 20 >= fg.len) {
                const ps = self.patch_size;
                const inv_patch_area: f32 = 1.0 / @as(f32, @floatFromInt(ps * ps));
                for (0..grid) |py| {
                    for (0..grid) |px| {
                        var cnt: usize = 0;
                        for (0..ps) |dy| {
                            const row_off = (py * ps + dy) * sz + px * ps;
                            for (0..ps) |dx| {
                                if (fg[row_off + dx] != 0) cnt += 1;
                            }
                        }
                        patch_fg[py * grid + px] = @as(f32, @floatFromInt(cnt)) * inv_patch_area;
                    }
                }
                for (fg, 0..) |m, i| {
                    if (m == 0) {
                        resized.pixels[i * 3 + 0] = 124;
                        resized.pixels[i * 3 + 1] = 116;
                        resized.pixels[i * 3 + 2] = 104;
                    }
                }
            }
        }

        const chw = try allocator.alloc(f32, 3 * sz * sz);
        defer allocator.free(chw);
        tensor.vision.rgbU8ToChwF32(resized.pixels, sz, sz, IMAGENET_MEAN, IMAGENET_STD, chw);

        const patch_out = try allocator.alloc(f32, self.embed_dim * n_patches);
        defer allocator.free(patch_out);
        try tensor.conv2d.conv2d(
            allocator,
            chw,
            3,
            sz,
            sz,
            &self.patch_weight,
            self.patch_bias,
            self.patch_size,
            self.patch_size,
            .{ .stride_h = self.patch_size, .stride_w = self.patch_size },
            patch_out,
            2,
        );

        // Assemble [1 + num_registers + n_patches, D] tokens
        const n_tokens = 1 + self.num_registers + n_patches;
        const tokens = try allocator.alloc(f32, n_tokens * self.embed_dim);
        defer allocator.free(tokens);

        for (0..self.embed_dim) |d| tokens[d] = self.cls_token[d] + self.pos_embed[d];
        if (self.register_tokens) |regs| {
            @memcpy(tokens[self.embed_dim .. (1 + self.num_registers) * self.embed_dim], regs);
        }

        const patch_tok_off = 1 + self.num_registers;
        if (grid == self.pos_grid_size) {
            for (0..n_patches) |p| {
                for (0..self.embed_dim) |d| {
                    tokens[(patch_tok_off + p) * self.embed_dim + d] =
                        patch_out[d * n_patches + p] + self.pos_embed[(1 + p) * self.embed_dim + d];
                }
            }
        } else {
            const src_n = self.pos_grid_size * self.pos_grid_size;
            const src_chw = try allocator.alloc(f32, self.embed_dim * src_n);
            defer allocator.free(src_chw);
            for (0..src_n) |p| {
                for (0..self.embed_dim) |d| {
                    src_chw[d * src_n + p] = self.pos_embed[(1 + p) * self.embed_dim + d];
                }
            }
            const dst_chw = try allocator.alloc(f32, self.embed_dim * n_patches);
            defer allocator.free(dst_chw);
            try tensor.conv2d.resizeBicubic2d(src_chw, self.embed_dim, self.pos_grid_size, self.pos_grid_size, grid, grid, false, dst_chw);
            for (0..n_patches) |p| {
                for (0..self.embed_dim) |d| {
                    tokens[(patch_tok_off + p) * self.embed_dim + d] =
                        patch_out[d * n_patches + p] + dst_chw[d * n_patches + p];
                }
            }
        }

        for (self.blocks) |*blk| {
            try blk.forwardInplace(allocator, tokens, n_tokens);
        }

        // Apply final LayerNorm across ALL tokens (`CLS` + spatial patches)
        const normed = try allocator.alloc(f32, n_tokens * self.embed_dim);
        defer allocator.free(normed);
        tensor.ops.layerNorm(tokens, self.norm_gamma, self.norm_beta, normed, n_tokens, self.embed_dim, 1e-6);

        // First half: normalized CLS token
        const d = self.embed_dim;
        @memcpy(out_emb[0..d], normed[0..d]);
        tensor.ops.l2NormalizeRowsInplace(out_emb[0..d], 1, d, 1e-12);

        // Second half: foreground-weighted mean of spatial patch tokens (official DINOv2 representation)
        const patch_mean = out_emb[d .. 2 * d];
        @memset(patch_mean, 0.0);
        var fg_weight_sum: f32 = 0.0;
        for (0..n_patches) |p| {
            const w_fg: f32 = if (patch_fg[p] >= 0.25) patch_fg[p] else 0.0;
            if (w_fg <= 0.0) continue;
            fg_weight_sum += w_fg;
            const ptok = normed[(patch_tok_off + p) * d ..][0..d];
            for (0..d) |i| patch_mean[i] += ptok[i] * w_fg;
        }
        if (fg_weight_sum > 1e-4) {
            const inv_w = 1.0 / fg_weight_sum;
            for (0..d) |i| patch_mean[i] *= inv_w;
        } else {
            const inv_np: f32 = 1.0 / @as(f32, @floatFromInt(@max(n_patches, 1)));
            for (0..n_patches) |p| {
                const ptok = normed[(patch_tok_off + p) * d ..][0..d];
                for (0..d) |i| patch_mean[i] += ptok[i] * inv_np;
            }
        }
        tensor.ops.l2NormalizeRowsInplace(patch_mean, 1, d, 1e-12);

        // Optional hybrid Neural + Agronomic spatial disease saliency heatmap:
        // 1. Compute per-patch DINOv2 CLS-to-patch semantic affinity + divergence from foreground consensus.
        // 2. Compute per-patch agronomic pathology stress density (chlorosis / necrosis / rust / mildew in CIELAB)
        //    so ViT frame corners can never hijack the hotspot away from an actual leaf lesion.
        // 3. Fuse neural + agronomic saliency, suppress background & 1-patch rim, and BFS flood-fill peak box.
        if (out_heatmap) |hm| {
            if (hm.len >= n_patches) {
                const ps = self.patch_size;
                const inv_pa: f32 = 1.0 / @as(f32, @floatFromInt(ps * ps));
                const cls_norm = out_emb[0..d];

                var raw_neural = try allocator.alloc(f32, n_patches);
                defer allocator.free(raw_neural);
                var raw_agro = try allocator.alloc(f32, n_patches);
                defer allocator.free(raw_agro);

                var max_neural: f32 = 1e-5;
                var max_agro: f32 = 0.0;
                for (0..grid) |py| {
                    for (0..grid) |px| {
                        const p = py * grid + px;
                        if (patch_fg[p] < 0.25) {
                            raw_neural[p] = 0.0;
                            raw_agro[p] = 0.0;
                            continue;
                        }
                        const is_rim = (px == 0 or px + 1 == grid or py == 0 or py + 1 == grid);
                        const ptok = normed[(patch_tok_off + p) * d ..][0..d];
                        const cls_aff = @max(0.0, tensor.autograd.cosineSimilarity(ptok, cls_norm));
                        const div = @max(0.0, 1.0 - tensor.autograd.cosineSimilarity(ptok, patch_mean));
                        const n_val = (0.5 * cls_aff + 0.5 * div) * (if (is_rim) @as(f32, 0.25) else 1.0);
                        raw_neural[p] = n_val;
                        if (n_val > max_neural) max_neural = n_val;

                        var stress_cnt: usize = 0;
                        for (0..ps) |dy| {
                            const row_off = (py * ps + dy) * sz + px * ps;
                            for (0..ps) |dx| {
                                const pi = row_off + dx;
                                const r = resized.pixels[pi * 3 + 0];
                                const g = resized.pixels[pi * 3 + 1];
                                const b = resized.pixels[pi * 3 + 2];
                                const exg: i32 = 2 * @as(i32, g) - @as(i32, r) - @as(i32, b);
                                const lab = image.color.rgbU8ToLab(r, g, b);
                                const is_healthy = (exg >= 24 and lab.a < -8.0 and lab.l >= 18.0 and lab.l <= 82.0);
                                if (!is_healthy) {
                                    const is_rust = (lab.l >= 24.0 and lab.l <= 66.0 and lab.a >= 14.0 and lab.b >= 20.0);
                                    const is_necro = (lab.l >= 10.0 and lab.l <= 45.0 and lab.a >= 3.0 and lab.a <= 28.0 and lab.b >= 8.0 and lab.b <= 34.0);
                                    const is_chloro = (lab.l >= 42.0 and lab.l <= 88.0 and lab.b >= 24.0 and lab.a >= -14.0 and lab.a <= 14.0 and g >= b + 20);
                                    if (is_rust or is_necro or is_chloro) stress_cnt += 1;
                                }
                            }
                        }
                        const a_val = @as(f32, @floatFromInt(stress_cnt)) * inv_pa;
                        raw_agro[p] = a_val;
                        if (a_val > max_agro) max_agro = a_val;
                    }
                }

                // Optional trained Patch-CAM activation map: project each spatial patch token through
                // the trained `AgriculturalHeadBundle`'s `ResidualAdapter` and top disease class weights.
                var raw_cam = try allocator.alloc(f32, n_patches);
                defer allocator.free(raw_cam);
                @memset(raw_cam, 0.0);
                var max_cam: f32 = 0.0;
                var has_cam = false;
                if (bundle_opt) |bundle| {
                    if (bundle.head.in_dim == 2 * d and bundle.head.num_classes > 0) {
                        const global_emb = try allocator.alloc(f32, 2 * d);
                        defer allocator.free(global_emb);
                        @memcpy(global_emb, out_emb[0 .. 2 * d]);
                        tensor.ops.l2NormalizeRowsInplace(global_emb, 1, 2 * d, 1e-12);

                        const global_adapted = try allocator.alloc(f32, 2 * d);
                        defer allocator.free(global_adapted);
                        try bundle.adapter.forward(allocator, global_emb, global_adapted);

                        var g_l1: [3]f32 = undefined;
                        const g_l2 = try allocator.alloc(f32, bundle.head.num_classes);
                        defer allocator.free(g_l2);
                        _ = bundle.head.forward(global_adapted, &g_l1, g_l2);

                        var top_cls: usize = 0;
                        for (1..bundle.head.num_classes) |c| {
                            if (g_l2[c] > g_l2[top_cls]) top_cls = c;
                        }
                        const cls_w = bundle.head.l2_w[top_cls * (2 * d) .. (top_cls + 1) * (2 * d)];
                        const patch_emb = try allocator.alloc(f32, 2 * d);
                        defer allocator.free(patch_emb);
                        const patch_adapted = try allocator.alloc(f32, 2 * d);
                        defer allocator.free(patch_adapted);
                        @memcpy(patch_emb[0..d], cls_norm);

                        var min_cam: f32 = std.math.inf(f32);
                        for (0..n_patches) |p| {
                            if (patch_fg[p] < 0.25) continue;
                            const ptok = normed[(patch_tok_off + p) * d ..][0..d];
                            @memcpy(patch_emb[d .. 2 * d], ptok);
                            tensor.ops.l2NormalizeRowsInplace(patch_emb[d .. 2 * d], 1, d, 1e-12);
                            try bundle.adapter.forward(allocator, patch_emb, patch_adapted);
                            var score: f32 = bundle.head.l2_b[top_cls];
                            for (0..2 * d) |i| score += cls_w[i] * patch_adapted[i];
                            raw_cam[p] = score;
                            if (score < min_cam) min_cam = score;
                        }
                        if (std.math.isFinite(min_cam)) {
                            for (0..n_patches) |p| {
                                if (patch_fg[p] < 0.25) continue;
                                const shifted = @max(0.0, raw_cam[p] - min_cam);
                                raw_cam[p] = shifted;
                                if (shifted > max_cam) max_cam = shifted;
                            }
                            has_cam = max_cam > 1e-4;
                        }
                    }
                }

                var peak_idx: usize = 0;
                var peak_val: f32 = 0.0;
                var max_fused: f32 = 0.0;
                for (0..n_patches) |p| {
                    if (patch_fg[p] < 0.25) {
                        hm[p] = 0.0;
                        continue;
                    }
                    const nn = raw_neural[p] / max_neural;
                    const aa = if (max_agro > 0.05) raw_agro[p] / max_agro else 0.0;
                    const fused = if (has_cam)
                        (0.50 * (raw_cam[p] / max_cam) + 0.25 * nn + 0.25 * aa)
                    else if (max_agro > 0.05)
                        (0.35 * nn + 0.65 * aa)
                    else
                        nn;
                    hm[p] = fused;
                    if (fused > max_fused) max_fused = fused;
                }
                for (0..n_patches) |p| {
                    if (max_fused > 1e-4) hm[p] = std.math.clamp(hm[p] / max_fused, 0.0, 1.0) else hm[p] = 0.0;
                    if (hm[p] > peak_val) {
                        peak_val = hm[p];
                        peak_idx = p;
                    }
                }

                // 4-connected BFS around `peak_idx` over patches >= 0.45 for a tight single-lesion hotspot box
                var x1: f32 = 0.0;
                var y1: f32 = 0.0;
                var x2: f32 = 0.0;
                var y2: f32 = 0.0;
                if (peak_val >= 0.45 and max_fused > 0.05) {
                    const visited = try allocator.alloc(u8, n_patches);
                    defer allocator.free(visited);
                    @memset(visited, 0);
                    const queue = try allocator.alloc(usize, n_patches);
                    defer allocator.free(queue);
                    var q_head: usize = 0;
                    var q_tail: usize = 0;
                    visited[peak_idx] = 1;
                    queue[q_tail] = peak_idx;
                    q_tail += 1;

                    var min_gx: usize = peak_idx % grid;
                    var min_gy: usize = peak_idx / grid;
                    var max_gx: usize = min_gx;
                    var max_gy: usize = min_gy;

                    while (q_head < q_tail) {
                        const cur = queue[q_head];
                        q_head += 1;
                        const gx = cur % grid;
                        const gy = cur / grid;
                        if (gx < min_gx) min_gx = gx;
                        if (gy < min_gy) min_gy = gy;
                        if (gx > max_gx) max_gx = gx;
                        if (gy > max_gy) max_gy = gy;

                        const nbrs = [4]?usize{
                            if (gx > 0) cur - 1 else null,
                            if (gx + 1 < grid) cur + 1 else null,
                            if (gy > 0) cur - grid else null,
                            if (gy + 1 < grid) cur + grid else null,
                        };
                        for (nbrs) |nb_opt| {
                            if (nb_opt) |nb| {
                                if (visited[nb] == 0 and hm[nb] >= 0.45) {
                                    visited[nb] = 1;
                                    queue[q_tail] = nb;
                                    q_tail += 1;
                                }
                            }
                        }
                    }
                    const gf: f32 = @floatFromInt(grid);
                    x1 = @as(f32, @floatFromInt(min_gx)) / gf;
                    y1 = @as(f32, @floatFromInt(min_gy)) / gf;
                    x2 = @as(f32, @floatFromInt(max_gx + 1)) / gf;
                    y2 = @as(f32, @floatFromInt(max_gy + 1)) / gf;
                }
                if (out_grid_size) |ogs| ogs.* = grid;
                if (out_hotspot_box) |ohb| ohb.* = .{ x1, y1, x2, y2 };
            }
        }

        // Re-normalize full concatenated `[2 * D]` embedding to unit sphere
        tensor.ops.l2NormalizeRowsInplace(out_emb[0 .. 2 * d], 1, 2 * d, 1e-12);
    }

    pub fn extractEmbedding(
        self: *const DinoV2Encoder,
        allocator: std.mem.Allocator,
        img: image.RgbImage,
        mask_foreground: bool,
        out_emb: []f32,
    ) !void {
        return self.extractEmbeddingAndHeatmap(allocator, img, mask_foreground, out_emb, null, null, null);
    }

    /// 1-way or 4-way D4 Test-Time Augmentation (TTA) embedding extraction (`2 * embed_dim`).
    pub fn extractEmbeddingTta(
        self: *const DinoV2Encoder,
        allocator: std.mem.Allocator,
        img: image.RgbImage,
        mask_foreground: bool,
        tta_views: u8,
        out_emb: []f32,
    ) !void {
        if (tta_views <= 1) return self.extractEmbedding(allocator, img, mask_foreground, out_emb);
        const d = self.outputDim();
        if (out_emb.len < d) return error.InvalidArgument;
        const acc = try allocator.alloc(f32, d);
        defer allocator.free(acc);
        @memset(acc, 0.0);
        const tmp = try allocator.alloc(f32, d);
        defer allocator.free(tmp);
        for (0..4) |v| {
            var var_img = try makeD4Variant(allocator, img, @intCast(v));
            defer var_img.deinit(allocator);
            try self.extractEmbedding(allocator, var_img, mask_foreground, tmp);
            for (0..d) |i| acc[i] += tmp[i];
        }
        for (0..d) |i| out_emb[i] = acc[i] * 0.25;
        tensor.ops.l2NormalizeRowsInplace(out_emb[0..d], 1, d, 1e-12);
    }
};

/// Multi-stage hierarchical ConvNeXt encoder (`stem -> stage 0 -> downsample -> stage 1 -> ... -> GAP`).
pub const ConvNeXtStage = struct {
    channels: usize,
    downsample: ?ml.nn.Blocks.ConvNeXtDownsample,
    blocks: []ml.nn.Blocks.ConvNeXtBlock,
};

pub const ConvNeXtEncoder = struct {
    input_size: u32,
    out_channels: usize,
    stem_weight: tensor.WeightMatrix, // [C0, 3 * 4 * 4]
    stem_bias: []f32,
    stem_ln_g: []f32,
    stem_ln_b: []f32,
    head_norm_g: []f32,
    head_norm_b: []f32,
    stages: []ConvNeXtStage,

    pub fn initRandomPyramid(
        allocator: std.mem.Allocator,
        input_size: u32,
        stage_dims: []const usize,
        stage_depths: []const usize,
        seed: u64,
    ) !ConvNeXtEncoder {
        if (stage_dims.len == 0 or stage_dims.len != stage_depths.len or input_size < 4 or input_size % 4 != 0)
            return error.InvalidArgument;

        const c0 = stage_dims[0];
        var rng = std.Random.DefaultPrng.init(seed);
        const r = rng.random();
        const sw_raw = try allocator.alloc(f32, c0 * 48);
        defer allocator.free(sw_raw);
        for (sw_raw) |*v| v.* = (r.float(f32) - 0.5) * 0.04;
        var sw = try tensor.WeightMatrix.fromF32(allocator, c0, 48, sw_raw);
        errdefer sw.deinit(allocator);
        const sb = try allocator.alloc(f32, c0);
        @memset(sb, 0.0);
        const lg = try allocator.alloc(f32, c0);
        @memset(lg, 1.0);
        const lb = try allocator.alloc(f32, c0);
        @memset(lb, 0.0);

        const stages = try allocator.alloc(ConvNeXtStage, stage_dims.len);
        for (0..stage_dims.len) |s| {
            const ds: ?ml.nn.Blocks.ConvNeXtDownsample = if (s > 0)
                try ml.nn.Blocks.ConvNeXtDownsample.initRandom(allocator, stage_dims[s - 1], stage_dims[s], seed + s * 100)
            else
                null;
            const blks = try allocator.alloc(ml.nn.Blocks.ConvNeXtBlock, stage_depths[s]);
            for (0..stage_depths[s]) |b| {
                blks[b] = try ml.nn.Blocks.ConvNeXtBlock.initRandom(allocator, stage_dims[s], 2, seed + s * 100 + b + 1);
            }
            stages[s] = .{ .channels = stage_dims[s], .downsample = ds, .blocks = blks };
        }
        const out_c = stage_dims[stage_dims.len - 1];
        const hng = try allocator.alloc(f32, out_c);
        @memset(hng, 1.0);
        const hnb = try allocator.alloc(f32, out_c);
        @memset(hnb, 0.0);
        return .{
            .input_size = input_size,
            .out_channels = out_c,
            .stem_weight = sw,
            .stem_bias = sb,
            .stem_ln_g = lg,
            .stem_ln_b = lb,
            .head_norm_g = hng,
            .head_norm_b = hnb,
            .stages = stages,
        };
    }

    pub fn initRandom(allocator: std.mem.Allocator, input_size: u32, channels: usize, depth: usize, seed: u64) !ConvNeXtEncoder {
        return initRandomPyramid(allocator, input_size, &.{channels}, &.{depth}, seed);
    }

    pub fn deinit(self: *ConvNeXtEncoder, allocator: std.mem.Allocator) void {
        self.stem_weight.deinit(allocator);
        allocator.free(self.stem_bias);
        allocator.free(self.stem_ln_g);
        allocator.free(self.stem_ln_b);
        allocator.free(self.head_norm_g);
        allocator.free(self.head_norm_b);
        for (self.stages) |*st| {
            if (st.downsample) |*ds| ds.deinit(allocator);
            for (st.blocks) |*b| b.deinit(allocator);
            allocator.free(st.blocks);
        }
        allocator.free(self.stages);
    }

    pub fn extractEmbedding(self: *const ConvNeXtEncoder, allocator: std.mem.Allocator, img: image.RgbImage, out_emb: []f32) !void {
        if (out_emb.len < self.out_channels) return error.InvalidArgument;
        var resized = try image.transform.resizeBilinearRgb(allocator, img, self.input_size, self.input_size);
        defer resized.deinit(allocator);

        const sz: usize = self.input_size;
        const chw = try allocator.alloc(f32, 3 * sz * sz);
        defer allocator.free(chw);
        tensor.vision.rgbU8ToChwF32(resized.pixels, sz, sz, IMAGENET_MEAN, IMAGENET_STD, chw);

        var gh = sz / 4;
        var gw = sz / 4;
        var cur_c = self.stages[0].channels;
        var cur = try allocator.alloc(f32, cur_c * gh * gw);
        defer allocator.free(cur);

        try tensor.conv2d.conv2d(allocator, chw, 3, sz, sz, &self.stem_weight, self.stem_bias, 4, 4, .{ .stride_h = 4, .stride_w = 4 }, cur, 2);
        tensor.conv2d.layerNorm2dInplace(cur, cur_c, gh * gw, self.stem_ln_g, self.stem_ln_b, 1e-6);

        for (self.stages) |*st| {
            if (st.downsample) |*ds| {
                const next_h = @max(1, gh / 2);
                const next_w = @max(1, gw / 2);
                const next_buf = try allocator.alloc(f32, ds.out_channels * next_h * next_w);
                try ds.forward(allocator, cur, gh, gw, next_buf);
                allocator.free(cur);
                cur = next_buf;
                gh = next_h;
                gw = next_w;
                cur_c = ds.out_channels;
            }
            const scratch = try allocator.alloc(f32, cur_c * gh * gw);
            defer allocator.free(scratch);
            for (st.blocks) |*blk| {
                try blk.forward(allocator, cur, gh, gw, scratch);
                @memcpy(cur, scratch);
            }
        }

        const gap = try allocator.alloc(f32, cur_c);
        defer allocator.free(gap);
        tensor.conv2d.globalAvgPool2d(cur, cur_c, gh, gw, gap);
        tensor.ops.layerNorm(gap, self.head_norm_g, self.head_norm_b, out_emb[0..cur_c], 1, cur_c, 1e-6);
        tensor.ops.l2NormalizeRowsInplace(out_emb[0..cur_c], 1, cur_c, 1e-12);
    }

    pub fn extractEmbeddingTta(self: *const ConvNeXtEncoder, allocator: std.mem.Allocator, img: image.RgbImage, tta_views: u8, out_emb: []f32) !void {
        if (tta_views <= 1) return self.extractEmbedding(allocator, img, out_emb);
        const d = self.out_channels;
        if (out_emb.len < d) return error.InvalidArgument;
        const acc = try allocator.alloc(f32, d);
        defer allocator.free(acc);
        @memset(acc, 0.0);
        const tmp = try allocator.alloc(f32, d);
        defer allocator.free(tmp);
        for (0..4) |v| {
            var var_img = try makeD4Variant(allocator, img, @intCast(v));
            defer var_img.deinit(allocator);
            try self.extractEmbedding(allocator, var_img, tmp);
            for (0..d) |i| acc[i] += tmp[i];
        }
        for (0..d) |i| out_emb[i] = acc[i] * 0.25;
        tensor.ops.l2NormalizeRowsInplace(out_emb[0..d], 1, d, 1e-12);
    }

    /// Serialize multi-stage ConvNeXt pyramid weights into standard timm `.safetensors` bytes.
    pub fn saveSafetensorsBytes(self: *const ConvNeXtEncoder, allocator: std.mem.Allocator) ![]u8 {
        const st = tensor.formats.safetensors;
        var list: std.ArrayList(st.WriteTensor) = .empty;
        defer list.deinit(allocator);
        var owned_names: std.ArrayList([]u8) = .empty;
        defer {
            for (owned_names.items) |nm| allocator.free(nm);
            owned_names.deinit(allocator);
        }
        var owned_shapes: std.ArrayList([]usize) = .empty;
        defer {
            for (owned_shapes.items) |sh| allocator.free(sh);
            owned_shapes.deinit(allocator);
        }
        var owned_f32: std.ArrayList([]f32) = .empty;
        defer {
            for (owned_f32.items) |buf| allocator.free(buf);
            owned_f32.deinit(allocator);
        }

        const pushF32 = struct {
            fn call(a: std.mem.Allocator, l: *std.ArrayList(st.WriteTensor), shs: *std.ArrayList([]usize), name: []const u8, shape: []const usize, data: []const f32) !void {
                const s = try a.dupe(usize, shape);
                try shs.append(a, s);
                try l.append(a, .{ .name = name, .dtype = .f32, .shape = s, .data = std.mem.sliceAsBytes(data) });
            }
        }.call;

        const dumpWm = struct {
            fn call(a: std.mem.Allocator, bufs: *std.ArrayList([]f32), wm: *const tensor.WeightMatrix) ![]f32 {
                const buf = try a.alloc(f32, wm.rows * wm.cols);
                for (0..wm.rows) |r| tensor.quant.dequantizeRow(wm.qtype, wm.rowSlice(r), buf[r * wm.cols .. (r + 1) * wm.cols]);
                try bufs.append(a, buf);
                return buf;
            }
        }.call;

        const c0 = self.stages[0].channels;
        const sw = try dumpWm(allocator, &owned_f32, &self.stem_weight);
        try pushF32(allocator, &list, &owned_shapes, "stem.0.weight", &.{ c0, 3, 4, 4 }, sw);
        try pushF32(allocator, &list, &owned_shapes, "stem.0.bias", &.{c0}, self.stem_bias);
        try pushF32(allocator, &list, &owned_shapes, "stem.1.weight", &.{c0}, self.stem_ln_g);
        try pushF32(allocator, &list, &owned_shapes, "stem.1.bias", &.{c0}, self.stem_ln_b);

        for (self.stages, 0..) |*stage, s| {
            if (stage.downsample) |*ds| {
                const k0w = try std.fmt.allocPrint(allocator, "stages.{d}.downsample.0.weight", .{s});
                const k0b = try std.fmt.allocPrint(allocator, "stages.{d}.downsample.0.bias", .{s});
                const k1w = try std.fmt.allocPrint(allocator, "stages.{d}.downsample.1.weight", .{s});
                const k1b = try std.fmt.allocPrint(allocator, "stages.{d}.downsample.1.bias", .{s});
                try owned_names.appendSlice(allocator, &.{ k0w, k0b, k1w, k1b });
                const dsw = try dumpWm(allocator, &owned_f32, &ds.conv_weight);
                try pushF32(allocator, &list, &owned_shapes, k0w, &.{ds.in_channels}, ds.ln_gamma);
                try pushF32(allocator, &list, &owned_shapes, k0b, &.{ds.in_channels}, ds.ln_beta);
                try pushF32(allocator, &list, &owned_shapes, k1w, &.{ ds.out_channels, ds.in_channels, 2, 2 }, dsw);
                try pushF32(allocator, &list, &owned_shapes, k1b, &.{ds.out_channels}, ds.conv_bias);
            }
            for (stage.blocks, 0..) |*blk, b| {
                const pfx = try std.fmt.allocPrint(allocator, "stages.{d}.blocks.{d}", .{ s, b });
                try owned_names.append(allocator, pfx);
                const suffixes = [_][]const u8{
                    "conv_dw.weight", "conv_dw.bias", "norm.weight",    "norm.bias",
                    "mlp.fc1.weight", "mlp.fc1.bias", "mlp.fc2.weight", "mlp.fc2.bias",
                    "gamma",
                };
                var fk: [9][]u8 = undefined;
                for (suffixes, 0..) |sf, i| {
                    fk[i] = try std.fmt.allocPrint(allocator, "{s}.{s}", .{ pfx, sf });
                    try owned_names.append(allocator, fk[i]);
                }
                const pw1 = try dumpWm(allocator, &owned_f32, &blk.pw1_weight);
                const pw2 = try dumpWm(allocator, &owned_f32, &blk.pw2_weight);
                try pushF32(allocator, &list, &owned_shapes, fk[0], &.{ blk.channels, 1, 7, 7 }, blk.dw_weight);
                try pushF32(allocator, &list, &owned_shapes, fk[1], &.{blk.channels}, blk.dw_bias);
                try pushF32(allocator, &list, &owned_shapes, fk[2], &.{blk.channels}, blk.ln_gamma);
                try pushF32(allocator, &list, &owned_shapes, fk[3], &.{blk.channels}, blk.ln_beta);
                try pushF32(allocator, &list, &owned_shapes, fk[4], &.{ blk.hidden_channels, blk.channels }, pw1);
                try pushF32(allocator, &list, &owned_shapes, fk[5], &.{blk.hidden_channels}, blk.pw1_bias);
                try pushF32(allocator, &list, &owned_shapes, fk[6], &.{ blk.channels, blk.hidden_channels }, pw2);
                try pushF32(allocator, &list, &owned_shapes, fk[7], &.{blk.channels}, blk.pw2_bias);
                try pushF32(allocator, &list, &owned_shapes, fk[8], &.{blk.channels}, blk.layer_scale);
            }
        }
        try pushF32(allocator, &list, &owned_shapes, "head.norm.weight", &.{self.out_channels}, self.head_norm_g);
        try pushF32(allocator, &list, &owned_shapes, "head.norm.bias", &.{self.out_channels}, self.head_norm_b);
        const meta = [_]st.MetaKV{.{ .key = "arch", .value = "convnext" }};
        return st.writeToBytes(allocator, list.items, &meta);
    }

    /// Load a pretrained multi-stage ConvNeXt `.safetensors` checkpoint (timm naming).
    pub fn loadSafetensorsBytes(allocator: std.mem.Allocator, bytes: []const u8, input_size: u32) !ConvNeXtEncoder {
        if (input_size < 4 or input_size % 4 != 0) return error.InvalidArgument;
        const st = tensor.formats.safetensors;
        var parsed = try st.parseHeader(allocator, bytes);
        defer parsed.deinit(allocator);

        const sw_e = parsed.get("stem.0.weight") orelse return error.TensorNotFound;
        if (sw_e.shape.len < 4) return error.InvalidModel;
        const c0 = sw_e.shape[0];
        const sw_raw = try allocator.alloc(f32, c0 * 48);
        defer allocator.free(sw_raw);
        _ = try parsed.readIntoF32("stem.0.weight", sw_raw);
        var stem_weight = try tensor.WeightMatrix.fromF32(allocator, c0, 48, sw_raw);
        errdefer stem_weight.deinit(allocator);

        const stem_bias = try allocator.alloc(f32, c0);
        errdefer allocator.free(stem_bias);
        _ = try parsed.readIntoF32("stem.0.bias", stem_bias);
        const stem_ln_g = try allocator.alloc(f32, c0);
        errdefer allocator.free(stem_ln_g);
        _ = try parsed.readIntoF32("stem.1.weight", stem_ln_g);
        const stem_ln_b = try allocator.alloc(f32, c0);
        errdefer allocator.free(stem_ln_b);
        _ = try parsed.readIntoF32("stem.1.bias", stem_ln_b);

        var stage_list: std.ArrayList(ConvNeXtStage) = .empty;
        errdefer {
            for (stage_list.items) |*stg| {
                if (stg.downsample) |*ds| ds.deinit(allocator);
                for (stg.blocks) |*b| b.deinit(allocator);
                allocator.free(stg.blocks);
            }
            stage_list.deinit(allocator);
        }

        var s: usize = 0;
        var key_buf: [96]u8 = undefined;
        while (true) : (s += 1) {
            const probe = try std.fmt.bufPrint(&key_buf, "stages.{d}.blocks.0.conv_dw.weight", .{s});
            const pe = parsed.get(probe) orelse break;
            const sc = pe.shape[0];

            var ds_opt: ?ml.nn.Blocks.ConvNeXtDownsample = null;
            const ds_probe = try std.fmt.bufPrint(&key_buf, "stages.{d}.downsample.1.weight", .{s});
            if (parsed.get(ds_probe)) |dse| {
                const in_c = dse.shape[1];
                const out_c = dse.shape[0];
                var ds = try ml.nn.Blocks.ConvNeXtDownsample.initRandom(allocator, in_c, out_c, 0);
                errdefer ds.deinit(allocator);
                _ = try parsed.readIntoF32(try std.fmt.bufPrint(&key_buf, "stages.{d}.downsample.0.weight", .{s}), ds.ln_gamma);
                _ = try parsed.readIntoF32(try std.fmt.bufPrint(&key_buf, "stages.{d}.downsample.0.bias", .{s}), ds.ln_beta);
                const dsw_buf = try allocator.alloc(f32, out_c * in_c * 4);
                defer allocator.free(dsw_buf);
                _ = try parsed.readIntoF32(try std.fmt.bufPrint(&key_buf, "stages.{d}.downsample.1.weight", .{s}), dsw_buf);
                _ = try parsed.readIntoF32(try std.fmt.bufPrint(&key_buf, "stages.{d}.downsample.1.bias", .{s}), ds.conv_bias);
                ds.conv_weight.deinit(allocator);
                ds.conv_weight = try tensor.WeightMatrix.fromF32(allocator, out_c, in_c * 4, dsw_buf);
                ds_opt = ds;
            }
            errdefer if (ds_opt) |*d| d.deinit(allocator);

            var blk_list: std.ArrayList(ml.nn.Blocks.ConvNeXtBlock) = .empty;
            errdefer {
                for (blk_list.items) |*b| b.deinit(allocator);
                blk_list.deinit(allocator);
            }
            var b: usize = 0;
            while (true) : (b += 1) {
                const fc1_k = try std.fmt.bufPrint(&key_buf, "stages.{d}.blocks.{d}.mlp.fc1.weight", .{ s, b });
                const fc1_e = parsed.get(fc1_k) orelse break;
                const hid = fc1_e.shape[0];
                var blk = try ml.nn.Blocks.ConvNeXtBlock.initRandom(allocator, sc, hid / sc, 0);
                errdefer blk.deinit(allocator);
                _ = try parsed.readIntoF32(try std.fmt.bufPrint(&key_buf, "stages.{d}.blocks.{d}.conv_dw.weight", .{ s, b }), blk.dw_weight);
                _ = try parsed.readIntoF32(try std.fmt.bufPrint(&key_buf, "stages.{d}.blocks.{d}.conv_dw.bias", .{ s, b }), blk.dw_bias);
                _ = try parsed.readIntoF32(try std.fmt.bufPrint(&key_buf, "stages.{d}.blocks.{d}.norm.weight", .{ s, b }), blk.ln_gamma);
                _ = try parsed.readIntoF32(try std.fmt.bufPrint(&key_buf, "stages.{d}.blocks.{d}.norm.bias", .{ s, b }), blk.ln_beta);

                const pw1_buf = try allocator.alloc(f32, hid * sc);
                defer allocator.free(pw1_buf);
                _ = try parsed.readIntoF32(try std.fmt.bufPrint(&key_buf, "stages.{d}.blocks.{d}.mlp.fc1.weight", .{ s, b }), pw1_buf);
                _ = try parsed.readIntoF32(try std.fmt.bufPrint(&key_buf, "stages.{d}.blocks.{d}.mlp.fc1.bias", .{ s, b }), blk.pw1_bias);
                blk.pw1_weight.deinit(allocator);
                blk.pw1_weight = try tensor.WeightMatrix.fromF32(allocator, hid, sc, pw1_buf);

                const pw2_buf = try allocator.alloc(f32, sc * hid);
                defer allocator.free(pw2_buf);
                _ = try parsed.readIntoF32(try std.fmt.bufPrint(&key_buf, "stages.{d}.blocks.{d}.mlp.fc2.weight", .{ s, b }), pw2_buf);
                _ = try parsed.readIntoF32(try std.fmt.bufPrint(&key_buf, "stages.{d}.blocks.{d}.mlp.fc2.bias", .{ s, b }), blk.pw2_bias);
                blk.pw2_weight.deinit(allocator);
                blk.pw2_weight = try tensor.WeightMatrix.fromF32(allocator, sc, hid, pw2_buf);

                const g_k = try std.fmt.bufPrint(&key_buf, "stages.{d}.blocks.{d}.gamma", .{ s, b });
                if (parsed.hasTensor(g_k)) {
                    _ = try parsed.readIntoF32(g_k, blk.layer_scale);
                }
                try blk_list.append(allocator, blk);
            }
            try stage_list.append(allocator, .{ .channels = sc, .downsample = ds_opt, .blocks = try blk_list.toOwnedSlice(allocator) });
        }
        if (stage_list.items.len == 0) return error.InvalidModel;
        const stages = try stage_list.toOwnedSlice(allocator);
        const out_c = stages[stages.len - 1].channels;
        const head_norm_g = try allocator.alloc(f32, out_c);
        errdefer allocator.free(head_norm_g);
        if (parsed.hasTensor("head.norm.weight")) {
            _ = try parsed.readIntoF32("head.norm.weight", head_norm_g);
        } else @memset(head_norm_g, 1.0);
        const head_norm_b = try allocator.alloc(f32, out_c);
        errdefer allocator.free(head_norm_b);
        if (parsed.hasTensor("head.norm.bias")) {
            _ = try parsed.readIntoF32("head.norm.bias", head_norm_b);
        } else @memset(head_norm_b, 0.0);
        return .{
            .input_size = input_size,
            .out_channels = out_c,
            .stem_weight = stem_weight,
            .stem_bias = stem_bias,
            .stem_ln_g = stem_ln_g,
            .stem_ln_b = stem_ln_b,
            .head_norm_g = head_norm_g,
            .head_norm_b = head_norm_b,
            .stages = stages,
        };
    }
};

test "DinoV2Encoder .safetensors round-trip with registers + bicubic pos_embed + multi-stage ConvNeXt + agronomic embedding" {
    const a = std.testing.allocator;
    var leaf = try image.RgbImage.initFill(a, 32, 32, .{ 40, 150, 45 });
    defer leaf.deinit(a);
    for (8..18) |y| {
        for (8..18) |x| leaf.set(@intCast(x), @intCast(y), .{ 195, 160, 40 });
    }

    // 1. Deterministic 32-dim agronomic embedding
    var agro: [AGRONOMIC_FEATURE_DIM]f32 = undefined;
    try extractAgronomicFeatureEmbedding(a, leaf, &agro);
    var agro_n2: f32 = 0.0;
    for (agro) |v| agro_n2 += v * v;
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), agro_n2, 1e-4);

    // 2. DINOv2 with 2 register tokens -> save .safetensors -> reload at HIGHER input_size (24 vs 16) testing bicubic pos_embed!
    var dino = try DinoV2Encoder.initRandomWithRegisters(a, 16, 8, 16, 4, 1, 2, 7);
    defer dino.deinit(a);
    const st_bytes = try dino.saveSafetensorsBytes(a);
    defer a.free(st_bytes);

    var reloaded = try DinoV2Encoder.loadSafetensorsBytes(a, st_bytes, 24, 4);
    defer reloaded.deinit(a);
    try std.testing.expectEqual(@as(usize, 2), reloaded.num_registers);
    try std.testing.expectEqual(@as(usize, 32), reloaded.outputDim());
    var d_emb: [32]f32 = undefined;
    var hm: [9]f32 = undefined;
    var gs: usize = 0;
    var hb: [4]f32 = undefined;
    try reloaded.extractEmbeddingAndHeatmap(a, leaf, true, &d_emb, &hm, &gs, &hb);
    try std.testing.expectEqual(@as(usize, 3), gs);
    var norm_sq: f32 = 0.0;
    for (d_emb) |v| norm_sq += v * v;
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), norm_sq, 1e-4);

    // 3. Multi-stage 2-stage ConvNeXt pyramid (8 -> 16 channels) + .safetensors round-trip + 4-way TTA!
    var cnx = try ConvNeXtEncoder.initRandomPyramid(a, 32, &.{ 8, 16 }, &.{ 1, 1 }, 11);
    defer cnx.deinit(a);
    const cnx_st = try cnx.saveSafetensorsBytes(a);
    defer a.free(cnx_st);
    var cnx_loaded = try ConvNeXtEncoder.loadSafetensorsBytes(a, cnx_st, 32);
    defer cnx_loaded.deinit(a);
    var c_emb: [16]f32 = undefined;
    try cnx_loaded.extractEmbeddingTta(a, leaf, 4, &c_emb);
    var c_norm_sq: f32 = 0.0;
    for (c_emb) |v| c_norm_sq += v * v;
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), c_norm_sq, 1e-4);
}
