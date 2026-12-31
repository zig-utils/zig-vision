//! Versioned C99 ABI for `zig-vision` (`zv_*_v1`) consumed by `openfarm.ing` and `~/Code/drone` via Bun FFI.
const std = @import("std");
const vision = @import("vision");
const image = @import("image");

pub const Status = enum(c_int) {
    ok = 0,
    invalid_argument = 1,
    invalid_image = 2,
    unsupported_format = 3,
    out_of_memory = 4,
};

pub const PlantAnalysisOut = extern struct {
    size: u32,
    quality_passed: u8,
    is_blurry: u8,
    is_poorly_exposed: u8,
    has_excessive_glare: u8,
    card_detected: u8,
    _pad0: [3]u8,
    blur_laplacian_var: f32,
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
};

pub const SoilSurfaceOut = extern struct {
    size: u32,
    quality_passed: u8,
    calibration_status: u8,
    crusting_class: u8,
    _pad0: u8,
    blur_laplacian_var: f32,
    px_per_mm: f32,
    green_cover_pct: f32,
    residue_cover_pct: f32,
    bare_soil_pct: f32,
    ponded_water_pct: f32,
    glcm_contrast: f32,
    glcm_homogeneity: f32,
    erosion_rill_score: f32,
    tramline_count: u32,
    clod_count: u32,
    clod_d50_mm: f32,
    clod_d90_mm: f32,
    mean_lab_l: f32,
    mean_lab_a: f32,
    mean_lab_b: f32,
    moisture_proxy: f32,
};

pub const VessOut = extern struct {
    size: u32,
    quality_passed: u8,
    card_detected: u8,
    _pad0: [2]u8,
    blur_laplacian_var: f32,
    px_per_mm: f32,
    vess_sq_score: f32,
    horizontal_pan_score: f32,
    anaerobic_mottling_pct: f32,
    porosity_texture_contrast: f32,
};

pub const DroneBoxOut = extern struct {
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    score: f32,
    class_id: u32,
};

pub const MacroWaypointOut = extern struct {
    norm_x: f32,
    norm_y: f32,
    target_altitude_m: f32,
    target_gsd_cm: f32,
    priority_score: f32,
    mean_drop: f32,
    area_px: u32,
};

pub const BundleEvalOut = extern struct {
    size: u32,
    promotion_passed: u8,
    _pad0: [3]u8,
    initial_loss: f32,
    final_loss: f32,
    best_temperature: f32,
    ece_before: f32,
    ece_after: f32,
    holdout_l1_macro_f1: f32,
    holdout_l2_macro_f1: f32,
    holdout_severity_mae: f32,
    holdout_mean_ood: f32,
    pseudo_accepted: u32,
};

export fn zv_version_v1() u32 {
    const v = vision.version;
    return @intCast(v.major * 10_000 + v.minor * 100 + v.patch);
}

/// Active `zig-tensor` compute backend kind: 0=cpu_simd, 1=apple_accelerate, 2=apple_metal, 3=vulkan, 4=cuda.
export fn zv_backend_kind_v1() u32 {
    return @backingInt(vision.tensor.backend.detectBest().kind);
}

export fn zv_analyze_plant_encoded_v1(
    bytes: ?[*]const u8,
    len: usize,
    min_blur_var: f32,
    known_px_per_mm: f32,
    out: ?*PlantAnalysisOut,
) Status {
    const bp = bytes orelse return .invalid_argument;
    const dst = out orelse return .invalid_argument;
    if (len == 0 or dst.size < @sizeOf(PlantAnalysisOut)) return .invalid_argument;
    const a = std.heap.c_allocator;
    var rgb = image.decodeRgb(a, bp[0..len]) catch |err| return switch (err) {
        error.UnsupportedFormat => .unsupported_format,
        error.OutOfMemory => .out_of_memory,
        else => .invalid_image,
    };
    defer rgb.deinit(a);
    const res = vision.agronomy.plant.analyzePlantRgb(a, rgb, min_blur_var, known_px_per_mm) catch return .out_of_memory;
    dst.* = .{
        .size = @sizeOf(PlantAnalysisOut),
        .quality_passed = if (res.quality.passed) 1 else 0,
        .is_blurry = if (res.quality.is_blurry) 1 else 0,
        .is_poorly_exposed = if (res.quality.is_poorly_exposed) 1 else 0,
        .has_excessive_glare = if (res.quality.has_excessive_glare) 1 else 0,
        .card_detected = if (res.card_detected) 1 else 0,
        ._pad0 = .{ 0, 0, 0 },
        .blur_laplacian_var = res.quality.blur_laplacian_var,
        .px_per_mm = res.px_per_mm,
        .dew_masked_pct = res.dew_masked_pct,
        .leaf_cover_pct = res.leaf_cover_pct,
        .healthy_leaf_pct = res.healthy_leaf_pct,
        .chlorosis_pct = res.chlorosis_pct,
        .necrosis_pct = res.necrosis_pct,
        .powdery_mildew_pct = res.powdery_mildew_pct,
        .rust_pustule_pct = res.rust_pustule_pct,
        .eppo_severity_pct = res.eppo_severity_pct,
        .lesion_count = res.lesion_count,
        .mean_lesion_mm = res.mean_lesion_mm,
    };
    return .ok;
}

export fn zv_analyze_soil_encoded_v1(
    bytes: ?[*]const u8,
    len: usize,
    min_blur_var: f32,
    known_px_per_mm: f32,
    has_dry_baseline: u8,
    out: ?*SoilSurfaceOut,
) Status {
    const bp = bytes orelse return .invalid_argument;
    const dst = out orelse return .invalid_argument;
    if (len == 0 or dst.size < @sizeOf(SoilSurfaceOut)) return .invalid_argument;
    const a = std.heap.c_allocator;
    var rgb = image.decodeRgb(a, bp[0..len]) catch |err| return switch (err) {
        error.UnsupportedFormat => .unsupported_format,
        error.OutOfMemory => .out_of_memory,
        else => .invalid_image,
    };
    defer rgb.deinit(a);
    const res = vision.agronomy.soil.analyzeSoilSurfaceRgb(a, rgb, min_blur_var, known_px_per_mm, has_dry_baseline != 0) catch return .out_of_memory;
    dst.* = .{
        .size = @sizeOf(SoilSurfaceOut),
        .quality_passed = if (res.quality.passed) 1 else 0,
        .calibration_status = @backingInt(res.calibration_status),
        .crusting_class = @backingInt(res.crusting_class),
        ._pad0 = 0,
        .blur_laplacian_var = res.quality.blur_laplacian_var,
        .px_per_mm = res.px_per_mm,
        .green_cover_pct = res.green_cover_pct,
        .residue_cover_pct = res.residue_cover_pct,
        .bare_soil_pct = res.bare_soil_pct,
        .ponded_water_pct = res.ponded_water_pct,
        .glcm_contrast = res.glcm.contrast,
        .glcm_homogeneity = res.glcm.homogeneity,
        .erosion_rill_score = res.erosion_rill_score,
        .tramline_count = res.tramline_count,
        .clod_count = @intCast(res.clods.clod_count),
        .clod_d50_mm = res.clods.d50_mm,
        .clod_d90_mm = res.clods.d90_mm,
        .mean_lab_l = res.mean_lab_l,
        .mean_lab_a = res.mean_lab_a,
        .mean_lab_b = res.mean_lab_b,
        .moisture_proxy = res.moisture_proxy,
    };
    return .ok;
}

export fn zv_analyze_vess_encoded_v1(
    bytes: ?[*]const u8,
    len: usize,
    min_blur_var: f32,
    known_px_per_mm: f32,
    out: ?*VessOut,
) Status {
    const bp = bytes orelse return .invalid_argument;
    const dst = out orelse return .invalid_argument;
    if (len == 0 or dst.size < @sizeOf(VessOut)) return .invalid_argument;
    const a = std.heap.c_allocator;
    var rgb = image.decodeRgb(a, bp[0..len]) catch |err| return switch (err) {
        error.UnsupportedFormat => .unsupported_format,
        error.OutOfMemory => .out_of_memory,
        else => .invalid_image,
    };
    defer rgb.deinit(a);
    const res = vision.agronomy.soil.analyzeVessSpadeRgb(a, rgb, min_blur_var, known_px_per_mm) catch return .out_of_memory;
    dst.* = .{
        .size = @sizeOf(VessOut),
        .quality_passed = if (res.quality.passed) 1 else 0,
        .card_detected = if (res.card_detected) 1 else 0,
        ._pad0 = .{ 0, 0 },
        .blur_laplacian_var = res.quality.blur_laplacian_var,
        .px_per_mm = res.px_per_mm,
        .vess_sq_score = res.vess_sq_score,
        .horizontal_pan_score = res.horizontal_pan_score,
        .anaerobic_mottling_pct = res.anaerobic_mottling_pct,
        .porosity_texture_contrast = res.porosity_texture_contrast,
    };
    return .ok;
}

export fn zv_scan_drone_frame_encoded_v1(
    bytes: ?[*]const u8,
    len: usize,
    tile_size: u32,
    overlap: f32,
    gsd_cm: f32,
    out_boxes: ?[*]DroneBoxOut,
    out_cap: usize,
    out_count: ?*usize,
) Status {
    const bp = bytes orelse return .invalid_argument;
    const oc = out_count orelse return .invalid_argument;
    if (len == 0 or tile_size == 0 or gsd_cm <= 0.0) return .invalid_argument;
    const a = std.heap.c_allocator;
    var rgb = image.decodeRgb(a, bp[0..len]) catch |err| return switch (err) {
        error.UnsupportedFormat => .unsupported_format,
        error.OutOfMemory => .out_of_memory,
        else => .invalid_image,
    };
    defer rgb.deinit(a);
    const boxes = vision.drone.tiling.scanDroneFrameTiles(a, rgb, tile_size, overlap, gsd_cm) catch return .out_of_memory;
    defer a.free(boxes);

    const written = @min(boxes.len, out_cap);
    if (written > 0) {
        const dst = out_boxes orelse return .invalid_argument;
        for (0..written) |i| {
            dst[i] = .{
                .x1 = boxes[i].x1,
                .y1 = boxes[i].y1,
                .x2 = boxes[i].x2,
                .y2 = boxes[i].y2,
                .score = boxes[i].score,
                .class_id = boxes[i].class_id,
            };
        }
    }
    oc.* = written;
    return .ok;
}

/// Native SIMD multispectral temporal change detection (baseline Red/NIR vs current Red/NIR Float32 rasters):
/// Computes NDVI on both flights, pixel-aligned z-score drop patches, and emits ranked Pass-2 macro waypoints.
export fn zv_multispectral_change_v1(
    base_red: ?[*]const f32,
    base_nir: ?[*]const f32,
    curr_red: ?[*]const f32,
    curr_nir: ?[*]const f32,
    width: u32,
    height: u32,
    min_drop: f32,
    min_z: f32,
    min_patch_px: u32,
    weather_mult: f32,
    out_waypoints: ?[*]MacroWaypointOut,
    out_cap: usize,
    out_count: ?*usize,
) Status {
    const br = base_red orelse return .invalid_argument;
    const bn = base_nir orelse return .invalid_argument;
    const cr = curr_red orelse return .invalid_argument;
    const cn = curr_nir orelse return .invalid_argument;
    const oc = out_count orelse return .invalid_argument;
    const n = image.Image.validateDimensions(width, height) catch return .invalid_argument;
    const a = std.heap.c_allocator;

    const b_red = image.BandImageF32{ .width = width, .height = height, .values = @constCast(br[0..n]) };
    const b_nir = image.BandImageF32{ .width = width, .height = height, .values = @constCast(bn[0..n]) };
    const c_red = image.BandImageF32{ .width = width, .height = height, .values = @constCast(cr[0..n]) };
    const c_nir = image.BandImageF32{ .width = width, .height = height, .values = @constCast(cn[0..n]) };

    const base_ndvi = vision.drone.radiometry.computeNdviBand(a, b_red, b_nir) catch return .out_of_memory;
    defer base_ndvi.deinit(a);
    const curr_ndvi = vision.drone.radiometry.computeNdviBand(a, c_red, c_nir) catch return .out_of_memory;
    defer curr_ndvi.deinit(a);

    const patches = vision.drone.radiometry.detectTemporalAnomalies(a, base_ndvi, curr_ndvi, min_drop, min_z, min_patch_px) catch return .out_of_memory;
    defer a.free(patches);
    const wps = vision.drone.radiometry.planMacroWaypoints(a, patches, weather_mult, out_cap) catch return .out_of_memory;
    defer a.free(wps);

    if (wps.len > 0) {
        const dst = out_waypoints orelse return .invalid_argument;
        for (wps, 0..) |wp, i| {
            dst[i] = .{
                .norm_x = wp.norm_x,
                .norm_y = wp.norm_y,
                .target_altitude_m = wp.target_altitude_m,
                .target_gsd_cm = wp.target_gsd_cm,
                .priority_score = wp.priority_score,
                .mean_drop = wp.mean_drop,
                .area_px = @intCast(wp.area_px),
            };
        }
    }
    oc.* = wps.len;
    return .ok;
}

/// Score a feature/embedding vector through a trained `.safetensors` `HierarchicalMultiLabelHead`
/// with temperature calibration `T`, writing calibrated L1 softmax probs `[3]`, L2 sigmoid probs `[num_classes]`,
/// and EPPO severity percentage.
export fn zv_score_neural_head_v1(
    head_safetensors: ?[*]const u8,
    head_len: usize,
    embedding: ?[*]const f32,
    emb_dim: usize,
    temperature: f32,
    out_l1_probs: ?[*]f32,
    out_l2_probs: ?[*]f32,
    l2_cap: usize,
    out_l2_len: ?*usize,
    out_severity_pct: ?*f32,
) Status {
    const hb = head_safetensors orelse return .invalid_argument;
    const ep = embedding orelse return .invalid_argument;
    const l1p = out_l1_probs orelse return .invalid_argument;
    const l2p = out_l2_probs orelse return .invalid_argument;
    const l2l = out_l2_len orelse return .invalid_argument;
    const sp = out_severity_pct orelse return .invalid_argument;
    if (head_len == 0 or emb_dim == 0 or temperature <= 0.0) return .invalid_argument;

    const a = std.heap.c_allocator;
    var head = vision.ml.nn.Heads.HierarchicalMultiLabelHead.loadSafetensorsBytes(a, hb[0..head_len]) catch return .invalid_image;
    defer head.deinit(a);
    if (head.in_dim != emb_dim or head.num_classes > l2_cap) return .invalid_argument;

    var l1_logits: [3]f32 = undefined;
    const l2_logits = a.alloc(f32, head.num_classes) catch return .out_of_memory;
    defer a.free(l2_logits);

    const sev = head.forward(ep[0..emb_dim], &l1_logits, l2_logits);
    const inv_t = 1.0 / temperature;
    for (&l1_logits) |*v| v.* *= inv_t;
    vision.tensor.ops.softmaxInplace(&l1_logits);
    @memcpy(l1p[0..3], &l1_logits);

    for (0..head.num_classes) |i| {
        const z = std.math.clamp(l2_logits[i] * inv_t, -20.0, 20.0);
        l2p[i] = 1.0 / (1.0 + @exp(-z));
    }
    l2l.* = head.num_classes;
    sp.* = sev;
    return .ok;
}

/// Pure-Zig training C-ABI: trains a `HierarchicalMultiLabelHead` on `[num_samples, emb_dim]` embeddings,
/// writes the serialized `.safetensors` weights into `out_buf`, and outputs `out_len` & final loss.
export fn zv_train_head_v1(
    embeddings: ?[*]const f32,
    l1_targets: ?[*]const u32,
    l2_targets: ?[*]const f32,
    severities: ?[*]const f32,
    tiers: ?[*]const u8,
    num_samples: usize,
    emb_dim: usize,
    num_classes: usize,
    epochs: u32,
    lr: f32,
    out_buf: ?[*]u8,
    out_cap: usize,
    out_len: ?*usize,
    out_final_loss: ?*f32,
) Status {
    const ep = embeddings orelse return .invalid_argument;
    const l1t = l1_targets orelse return .invalid_argument;
    const l2t = l2_targets orelse return .invalid_argument;
    const sevp = severities orelse return .invalid_argument;
    const tp = tiers orelse return .invalid_argument;
    const ob = out_buf orelse return .invalid_argument;
    const ol = out_len orelse return .invalid_argument;
    const fl = out_final_loss orelse return .invalid_argument;
    if (num_samples == 0 or emb_dim == 0 or num_classes == 0 or epochs == 0) return .invalid_argument;

    const a = std.heap.c_allocator;
    var head = vision.ml.nn.Heads.HierarchicalMultiLabelHead.init(a, emb_dim, num_classes, 2026) catch return .out_of_memory;
    defer head.deinit(a);

    const samples = a.alloc(vision.ml.train.Trainer.TrainSample, num_samples) catch return .out_of_memory;
    defer a.free(samples);
    for (0..num_samples) |i| {
        const tier: vision.ml.train.Trainer.SourceTier = switch (tp[i]) {
            0 => .lab_ground_truth,
            1 => .adjudicated_staff,
            2 => .farmer_confirmed,
            else => .pseudo_ema,
        };
        samples[i] = .{
            .embedding = ep[i * emb_dim .. (i + 1) * emb_dim],
            .l1_target = @min(@as(usize, 2), @as(usize, l1t[i])),
            .l2_targets = l2t[i * num_classes .. (i + 1) * num_classes],
            .severity_pct = sevp[i],
            .tier = tier,
        };
    }

    const summary = vision.ml.train.Trainer.trainHierarchicalHead(a, &head, samples, .{
        .epochs = epochs,
        .lr = lr,
        .warmup_steps = @min(@as(usize, 5), num_samples),
    }) catch return .invalid_argument;

    const st_bytes = head.saveSafetensorsBytes(a) catch return .out_of_memory;
    defer a.free(st_bytes);
    if (st_bytes.len > out_cap) return .out_of_memory;
    @memcpy(ob[0..st_bytes.len], st_bytes);
    ol.* = st_bytes.len;
    fl.* = summary.final_loss;
    return .ok;
}

// ---------------------------------------------------------------------------
// Persistent Cached Native Handles (Encoder + AgriculturalHeadBundle)
// ---------------------------------------------------------------------------

export fn zv_encoder_load_v1(
    safetensors_bytes: ?[*]const u8,
    len: usize,
    input_size_override: u32,
    num_heads: u32,
    out_handle: ?*?*anyopaque,
    out_embed_dim: ?*usize,
) Status {
    const sb = safetensors_bytes orelse return .invalid_argument;
    const oh = out_handle orelse return .invalid_argument;
    const od = out_embed_dim orelse return .invalid_argument;
    if (len == 0 or num_heads == 0) return .invalid_argument;
    const a = std.heap.c_allocator;
    const enc = a.create(vision.models.backbone.DinoV2Encoder) catch return .out_of_memory;
    enc.* = vision.models.backbone.DinoV2Encoder.loadSafetensorsBytes(a, sb[0..len], input_size_override, num_heads) catch {
        a.destroy(enc);
        return .invalid_image;
    };
    oh.* = @ptrCast(enc);
    od.* = enc.outputDim();
    return .ok;
}

export fn zv_encoder_free_v1(handle: ?*anyopaque) void {
    const h = handle orelse return;
    const a = std.heap.c_allocator;
    const enc: *vision.models.backbone.DinoV2Encoder = @ptrCast(@alignCast(h));
    enc.deinit(a);
    a.destroy(enc);
}

/// Extract an L2-normalized embedding from an encoded image (JPEG/PNG/TIFF/PPM, EXIF auto-oriented).
/// If `encoder_handle != null`, runs the cached `DinoV2Encoder`; otherwise runs the deterministic
/// 32-dim `extractAgronomicFeatureEmbedding` directly from pixels.
export fn zv_encoder_extract_encoded_v1(
    encoder_handle: ?*anyopaque,
    img_bytes: ?[*]const u8,
    img_len: usize,
    mask_foreground: u8,
    out_emb: ?[*]f32,
    emb_cap: usize,
    out_dim: ?*usize,
) Status {
    const bp = img_bytes orelse return .invalid_argument;
    const oe = out_emb orelse return .invalid_argument;
    const od = out_dim orelse return .invalid_argument;
    if (img_len == 0) return .invalid_argument;
    const a = std.heap.c_allocator;

    var rgb = image.decodeRgb(a, bp[0..img_len]) catch |err| return switch (err) {
        error.UnsupportedFormat => .unsupported_format,
        error.OutOfMemory => .out_of_memory,
        else => .invalid_image,
    };
    defer rgb.deinit(a);

    if (encoder_handle) |h| {
        const enc: *const vision.models.backbone.DinoV2Encoder = @ptrCast(@alignCast(h));
        const d = enc.outputDim();
        if (emb_cap < d) return .invalid_argument;
        enc.extractEmbedding(a, rgb, mask_foreground != 0, oe[0..d]) catch return .out_of_memory;
        od.* = d;
    } else {
        const d = vision.models.backbone.AGRONOMIC_FEATURE_DIM;
        if (emb_cap < d) return .invalid_argument;
        vision.models.backbone.extractAgronomicFeatureEmbedding(a, rgb, oe[0..d]) catch return .out_of_memory;
        od.* = d;
    }
    return .ok;
}

export fn zv_bundle_load_v1(
    safetensors_bytes: ?[*]const u8,
    len: usize,
    out_handle: ?*?*anyopaque,
    out_in_dim: ?*usize,
    out_num_classes: ?*usize,
    out_temperature: ?*f32,
) Status {
    const sb = safetensors_bytes orelse return .invalid_argument;
    const oh = out_handle orelse return .invalid_argument;
    const od = out_in_dim orelse return .invalid_argument;
    const onc = out_num_classes orelse return .invalid_argument;
    const ot = out_temperature orelse return .invalid_argument;
    if (len == 0) return .invalid_argument;
    const a = std.heap.c_allocator;

    const bundle = a.create(vision.ml.nn.Heads.AgriculturalHeadBundle) catch return .out_of_memory;
    bundle.* = vision.ml.nn.Heads.AgriculturalHeadBundle.loadSafetensorsBytes(a, sb[0..len]) catch {
        a.destroy(bundle);
        return .invalid_image;
    };
    oh.* = @ptrCast(bundle);
    od.* = bundle.head.in_dim;
    onc.* = bundle.head.num_classes;
    ot.* = bundle.temperature;
    return .ok;
}

export fn zv_bundle_free_v1(handle: ?*anyopaque) void {
    const h = handle orelse return;
    const a = std.heap.c_allocator;
    const bundle: *vision.ml.nn.Heads.AgriculturalHeadBundle = @ptrCast(@alignCast(h));
    bundle.deinit(a);
    a.destroy(bundle);
}

/// Score 1..N view embeddings through a cached `AgriculturalHeadBundle` handle
/// (MultiViewAttentionPool + temperature-calibrated HierarchicalMultiLabelHead + Prototype OOD).
export fn zv_bundle_score_multiview_v1(
    bundle_handle: ?*anyopaque,
    views_emb: ?[*]const f32,
    num_views: usize,
    emb_dim: usize,
    out_l1_probs: ?[*]f32,
    out_l2_probs: ?[*]f32,
    l2_cap: usize,
    out_l2_len: ?*usize,
    out_severity_pct: ?*f32,
    out_ood_distance: ?*f32,
    out_has_prototypes: ?*u8,
) Status {
    const h = bundle_handle orelse return .invalid_argument;
    const ve = views_emb orelse return .invalid_argument;
    const l1p = out_l1_probs orelse return .invalid_argument;
    const l2p = out_l2_probs orelse return .invalid_argument;
    const l2l = out_l2_len orelse return .invalid_argument;
    const sp = out_severity_pct orelse return .invalid_argument;
    const oodp = out_ood_distance orelse return .invalid_argument;
    const hpp = out_has_prototypes orelse return .invalid_argument;

    const bundle: *const vision.ml.nn.Heads.AgriculturalHeadBundle = @ptrCast(@alignCast(h));
    if (num_views == 0 or emb_dim != bundle.head.in_dim or bundle.head.num_classes > l2_cap) return .invalid_argument;

    const a = std.heap.c_allocator;
    const pred = bundle.scoreMultiView(a, ve[0 .. num_views * emb_dim], num_views, l2p[0..bundle.head.num_classes]) catch return .out_of_memory;
    @memcpy(l1p[0..3], &pred.l1_probs);
    l2l.* = bundle.head.num_classes;
    sp.* = pred.severity_pct;
    oodp.* = pred.ood_distance;
    hpp.* = if (pred.has_prototypes) 1 else 0;
    return .ok;
}

/// Leak-free pure-Zig training, prototype fitting, validation temperature calibration,
/// optional Round-2 semi-supervised EMA pseudo-labeling, and holdout-farm promotion evaluation.
/// `split_ids`: 0 = train, 1 = val (temperature calibration only), 2 = holdout_farm (eval only), 3 = unlabeled.
export fn zv_train_calibrated_bundle_v1(
    embeddings: ?[*]const f32,
    l1_targets: ?[*]const u32,
    l2_targets: ?[*]const f32,
    severities: ?[*]const f32,
    tiers: ?[*]const u8,
    split_ids: ?[*]const u8,
    num_samples: usize,
    emb_dim: usize,
    num_classes: usize,
    epochs: u32,
    lr: f32,
    min_holdout_f1: f32,
    max_ece: f32,
    out_buf: ?[*]u8,
    out_cap: usize,
    out_len: ?*usize,
    out_eval: ?*BundleEvalOut,
) Status {
    const ep = embeddings orelse return .invalid_argument;
    const l1t = l1_targets orelse return .invalid_argument;
    const l2t = l2_targets orelse return .invalid_argument;
    const sevp = severities orelse return .invalid_argument;
    const tp = tiers orelse return .invalid_argument;
    const sp = split_ids orelse return .invalid_argument;
    const ob = out_buf orelse return .invalid_argument;
    const ol = out_len orelse return .invalid_argument;
    const oe = out_eval orelse return .invalid_argument;
    if (num_samples == 0 or emb_dim == 0 or num_classes == 0 or epochs == 0 or oe.size < @sizeOf(BundleEvalOut))
        return .invalid_argument;

    const a = std.heap.c_allocator;
    const TrainSample = vision.ml.train.Trainer.TrainSample;
    var train_list: std.ArrayList(TrainSample) = .empty;
    defer train_list.deinit(a);
    var val_list: std.ArrayList(TrainSample) = .empty;
    defer val_list.deinit(a);
    var hold_list: std.ArrayList(TrainSample) = .empty;
    defer hold_list.deinit(a);
    var unlab_list: std.ArrayList([]const f32) = .empty;
    defer unlab_list.deinit(a);

    for (0..num_samples) |i| {
        const emb_slice = ep[i * emb_dim .. (i + 1) * emb_dim];
        if (sp[i] == 3) {
            unlab_list.append(a, emb_slice) catch return .out_of_memory;
            continue;
        }
        const tier: vision.ml.train.Trainer.SourceTier = switch (tp[i]) {
            0 => .lab_ground_truth,
            1 => .adjudicated_staff,
            2 => .farmer_confirmed,
            else => .pseudo_ema,
        };
        const sample = TrainSample{
            .embedding = emb_slice,
            .l1_target = @min(@as(usize, 2), @as(usize, l1t[i])),
            .l2_targets = l2t[i * num_classes .. (i + 1) * num_classes],
            .severity_pct = sevp[i],
            .tier = tier,
        };
        if (sp[i] == 1) {
            val_list.append(a, sample) catch return .out_of_memory;
        } else if (sp[i] == 2) {
            hold_list.append(a, sample) catch return .out_of_memory;
        } else {
            train_list.append(a, sample) catch return .out_of_memory;
        }
    }
    if (train_list.items.len == 0) return .invalid_argument;

    var bundle = vision.ml.nn.Heads.AgriculturalHeadBundle.init(a, emb_dim, num_classes, 2026) catch return .out_of_memory;
    defer bundle.deinit(a);

    const eval = vision.ml.train.Trainer.trainAndCalibrateBundle(
        a,
        &bundle,
        train_list.items,
        val_list.items,
        hold_list.items,
        unlab_list.items,
        .{ .epochs = epochs, .lr = lr, .warmup_steps = @min(@as(usize, 5), train_list.items.len) },
        min_holdout_f1,
        max_ece,
    ) catch return .invalid_argument;

    const st_bytes = bundle.saveSafetensorsBytes(a) catch return .out_of_memory;
    defer a.free(st_bytes);
    if (st_bytes.len > out_cap) return .out_of_memory;
    @memcpy(ob[0..st_bytes.len], st_bytes);
    ol.* = st_bytes.len;

    oe.* = .{
        .size = @sizeOf(BundleEvalOut),
        .promotion_passed = if (eval.promotion_passed) 1 else 0,
        ._pad0 = .{ 0, 0, 0 },
        .initial_loss = eval.initial_loss,
        .final_loss = eval.final_loss,
        .best_temperature = eval.best_temperature,
        .ece_before = eval.ece_before,
        .ece_after = eval.ece_after,
        .holdout_l1_macro_f1 = eval.holdout_l1_macro_f1,
        .holdout_l2_macro_f1 = eval.holdout_l2_macro_f1,
        .holdout_severity_mae = eval.holdout_severity_mae,
        .holdout_mean_ood = eval.holdout_mean_ood,
        .pseudo_accepted = @intCast(eval.pseudo_accepted),
    };
    return .ok;
}

/// Decode 16-bit or Float32 GeoTIFF Red/NIR baseline & current bands directly in Zig,
/// compute temporal NDVI z-score anomaly patches, and emit ranked Pass-2 macro waypoints.
export fn zv_multispectral_geotiff_change_v1(
    base_red_tiff: ?[*]const u8,
    base_red_len: usize,
    base_nir_tiff: ?[*]const u8,
    base_nir_len: usize,
    curr_red_tiff: ?[*]const u8,
    curr_red_len: usize,
    curr_nir_tiff: ?[*]const u8,
    curr_nir_len: usize,
    min_drop: f32,
    min_z: f32,
    min_patch_px: u32,
    weather_mult: f32,
    out_waypoints: ?[*]MacroWaypointOut,
    out_cap: usize,
    out_count: ?*usize,
) Status {
    const brp = base_red_tiff orelse return .invalid_argument;
    const bnp = base_nir_tiff orelse return .invalid_argument;
    const crp = curr_red_tiff orelse return .invalid_argument;
    const cnp = curr_nir_tiff orelse return .invalid_argument;
    const oc = out_count orelse return .invalid_argument;
    if (base_red_len == 0 or base_nir_len == 0 or curr_red_len == 0 or curr_nir_len == 0) return .invalid_argument;

    const a = std.heap.c_allocator;
    const b_red = image.decodeBandF32(a, brp[0..base_red_len]) catch return .invalid_image;
    defer b_red.deinit(a);
    const b_nir = image.decodeBandF32(a, bnp[0..base_nir_len]) catch return .invalid_image;
    defer b_nir.deinit(a);
    const c_red = image.decodeBandF32(a, crp[0..curr_red_len]) catch return .invalid_image;
    defer c_red.deinit(a);
    const c_nir = image.decodeBandF32(a, cnp[0..curr_nir_len]) catch return .invalid_image;
    defer c_nir.deinit(a);

    if (b_red.width != b_nir.width or b_red.height != b_nir.height or
        b_red.width != c_red.width or b_red.height != c_red.height or
        b_red.width != c_nir.width or b_red.height != c_nir.height) return .invalid_argument;

    const base_ndvi = vision.drone.radiometry.computeNdviBand(a, b_red, b_nir) catch return .out_of_memory;
    defer base_ndvi.deinit(a);
    const curr_ndvi = vision.drone.radiometry.computeNdviBand(a, c_red, c_nir) catch return .out_of_memory;
    defer curr_ndvi.deinit(a);

    const patches = vision.drone.radiometry.detectTemporalAnomalies(a, base_ndvi, curr_ndvi, min_drop, min_z, min_patch_px) catch return .out_of_memory;
    defer a.free(patches);
    const wps = vision.drone.radiometry.planMacroWaypoints(a, patches, weather_mult, out_cap) catch return .out_of_memory;
    defer a.free(wps);

    if (wps.len > 0) {
        const dst = out_waypoints orelse return .invalid_argument;
        for (wps, 0..) |wp, i| {
            dst[i] = .{
                .norm_x = wp.norm_x,
                .norm_y = wp.norm_y,
                .target_altitude_m = wp.target_altitude_m,
                .target_gsd_cm = wp.target_gsd_cm,
                .priority_score = wp.priority_score,
                .mean_drop = wp.mean_drop,
                .area_px = @intCast(wp.area_px),
            };
        }
    }
    oc.* = wps.len;
    return .ok;
}

/// GSD-aware tiled drone scanner fused with optional cached neural encoder + bundle handles.
export fn zv_scan_drone_frame_neural_v1(
    bytes: ?[*]const u8,
    len: usize,
    tile_size: u32,
    overlap: f32,
    gsd_cm: f32,
    encoder_handle: ?*anyopaque,
    bundle_handle: ?*anyopaque,
    out_boxes: ?[*]DroneBoxOut,
    out_cap: usize,
    out_count: ?*usize,
) Status {
    const bp = bytes orelse return .invalid_argument;
    const oc = out_count orelse return .invalid_argument;
    if (len == 0 or tile_size == 0 or gsd_cm <= 0.0) return .invalid_argument;
    const a = std.heap.c_allocator;
    var rgb = image.decodeRgb(a, bp[0..len]) catch |err| return switch (err) {
        error.UnsupportedFormat => .unsupported_format,
        error.OutOfMemory => .out_of_memory,
        else => .invalid_image,
    };
    defer rgb.deinit(a);

    const enc: ?*const vision.models.backbone.DinoV2Encoder = if (encoder_handle) |h| @ptrCast(@alignCast(h)) else null;
    const bun: ?*const vision.ml.nn.Heads.AgriculturalHeadBundle = if (bundle_handle) |h| @ptrCast(@alignCast(h)) else null;

    const boxes = vision.drone.tiling.scanDroneFrameTilesWithBundle(a, rgb, tile_size, overlap, gsd_cm, enc, bun) catch return .out_of_memory;
    defer a.free(boxes);

    const written = @min(boxes.len, out_cap);
    if (written > 0) {
        const dst = out_boxes orelse return .invalid_argument;
        for (0..written) |i| {
            dst[i] = .{
                .x1 = boxes[i].x1,
                .y1 = boxes[i].y1,
                .x2 = boxes[i].x2,
                .y2 = boxes[i].y2,
                .score = boxes[i].score,
                .class_id = boxes[i].class_id,
            };
        }
    }
    oc.* = written;
    return .ok;
}

/// Extract an L2-normalized embedding with `tta_views` (`1` or `4` D4 dihedral TTA averaging).
export fn zv_encoder_extract_tta_v1(
    encoder_handle: ?*anyopaque,
    img_bytes: ?[*]const u8,
    img_len: usize,
    mask_foreground: u8,
    tta_views: u8,
    out_emb: ?[*]f32,
    emb_cap: usize,
    out_dim: ?*usize,
) Status {
    const bp = img_bytes orelse return .invalid_argument;
    const oe = out_emb orelse return .invalid_argument;
    const od = out_dim orelse return .invalid_argument;
    if (img_len == 0) return .invalid_argument;
    const a = std.heap.c_allocator;

    var rgb = image.decodeRgb(a, bp[0..img_len]) catch |err| return switch (err) {
        error.UnsupportedFormat => .unsupported_format,
        error.OutOfMemory => .out_of_memory,
        else => .invalid_image,
    };
    defer rgb.deinit(a);

    if (encoder_handle) |h| {
        const enc: *const vision.models.backbone.DinoV2Encoder = @ptrCast(@alignCast(h));
        const d = enc.outputDim();
        if (emb_cap < d) return .invalid_argument;
        enc.extractEmbeddingTta(a, rgb, mask_foreground != 0, tta_views, oe[0..d]) catch return .out_of_memory;
        od.* = d;
    } else {
        const d = vision.models.backbone.AGRONOMIC_FEATURE_DIM;
        if (emb_cap < d) return .invalid_argument;
        vision.models.backbone.extractAgronomicFeatureEmbeddingTta(a, rgb, tta_views, oe[0..d]) catch return .out_of_memory;
        od.* = d;
    }
    return .ok;
}

/// Emit all 4 D4 dihedral augmented embeddings `[4 * D]` for a training photo (orig, mirror_h, mirror_v, rot180).
export fn zv_encoder_extract_d4_batch_v1(
    encoder_handle: ?*anyopaque,
    img_bytes: ?[*]const u8,
    img_len: usize,
    mask_foreground: u8,
    out_embs: ?[*]f32,
    emb_cap_per_view: usize,
    out_dim: ?*usize,
) Status {
    const bp = img_bytes orelse return .invalid_argument;
    const oe = out_embs orelse return .invalid_argument;
    const od = out_dim orelse return .invalid_argument;
    if (img_len == 0) return .invalid_argument;
    const a = std.heap.c_allocator;

    var rgb = image.decodeRgb(a, bp[0..img_len]) catch |err| return switch (err) {
        error.UnsupportedFormat => .unsupported_format,
        error.OutOfMemory => .out_of_memory,
        else => .invalid_image,
    };
    defer rgb.deinit(a);

    const dim: usize = if (encoder_handle) |h| blk: {
        const enc: *const vision.models.backbone.DinoV2Encoder = @ptrCast(@alignCast(h));
        break :blk enc.outputDim();
    } else vision.models.backbone.AGRONOMIC_FEATURE_DIM;
    if (emb_cap_per_view < dim) return .invalid_argument;

    for (0..4) |v| {
        var var_img = vision.models.backbone.makeD4Variant(a, rgb, @intCast(v)) catch return .out_of_memory;
        defer var_img.deinit(a);
        const dst = oe[v * dim .. (v + 1) * dim];
        if (encoder_handle) |h| {
            const enc: *const vision.models.backbone.DinoV2Encoder = @ptrCast(@alignCast(h));
            enc.extractEmbedding(a, var_img, mask_foreground != 0, dst) catch return .out_of_memory;
        } else {
            vision.models.backbone.extractAgronomicFeatureEmbedding(a, var_img, dst) catch return .out_of_memory;
        }
    }
    od.* = dim;
    return .ok;
}

/// Persistent cached ConvNeXt encoder handle (`.safetensors` timm pyramid).
export fn zv_convnext_load_v1(
    safetensors_bytes: ?[*]const u8,
    len: usize,
    input_size: u32,
    out_handle: ?*?*anyopaque,
    out_embed_dim: ?*usize,
) Status {
    const sb = safetensors_bytes orelse return .invalid_argument;
    const oh = out_handle orelse return .invalid_argument;
    const od = out_embed_dim orelse return .invalid_argument;
    if (len == 0 or input_size < 4) return .invalid_argument;
    const a = std.heap.c_allocator;
    const enc = a.create(vision.models.backbone.ConvNeXtEncoder) catch return .out_of_memory;
    enc.* = vision.models.backbone.ConvNeXtEncoder.loadSafetensorsBytes(a, sb[0..len], input_size) catch {
        a.destroy(enc);
        return .invalid_image;
    };
    oh.* = @ptrCast(enc);
    od.* = enc.out_channels;
    return .ok;
}

export fn zv_convnext_free_v1(handle: ?*anyopaque) void {
    const h = handle orelse return;
    const a = std.heap.c_allocator;
    const enc: *vision.models.backbone.ConvNeXtEncoder = @ptrCast(@alignCast(h));
    enc.deinit(a);
    a.destroy(enc);
}

export fn zv_convnext_extract_tta_v1(
    handle: ?*anyopaque,
    img_bytes: ?[*]const u8,
    img_len: usize,
    tta_views: u8,
    out_emb: ?[*]f32,
    emb_cap: usize,
    out_dim: ?*usize,
) Status {
    const h = handle orelse return .invalid_argument;
    const bp = img_bytes orelse return .invalid_argument;
    const oe = out_emb orelse return .invalid_argument;
    const od = out_dim orelse return .invalid_argument;
    if (img_len == 0) return .invalid_argument;
    const enc: *const vision.models.backbone.ConvNeXtEncoder = @ptrCast(@alignCast(h));
    if (emb_cap < enc.out_channels) return .invalid_argument;
    const a = std.heap.c_allocator;
    var rgb = image.decodeRgb(a, bp[0..img_len]) catch return .invalid_image;
    defer rgb.deinit(a);
    enc.extractEmbeddingTta(a, rgb, tta_views, oe[0..enc.out_channels]) catch return .out_of_memory;
    od.* = enc.out_channels;
    return .ok;
}

/// Read calibrated per-class L2 decision thresholds from a cached `AgriculturalHeadBundle`.
export fn zv_bundle_get_l2_thresholds_v1(
    bundle_handle: ?*anyopaque,
    out_thresholds: ?[*]f32,
    cap: usize,
    out_len: ?*usize,
) Status {
    const h = bundle_handle orelse return .invalid_argument;
    const ot = out_thresholds orelse return .invalid_argument;
    const ol = out_len orelse return .invalid_argument;
    const bundle: *const vision.ml.nn.Heads.AgriculturalHeadBundle = @ptrCast(@alignCast(h));
    if (bundle.l2_thresholds.len > cap) return .invalid_argument;
    @memcpy(ot[0..bundle.l2_thresholds.len], bundle.l2_thresholds);
    ol.* = bundle.l2_thresholds.len;
    return .ok;
}

/// Session-grouped multi-view calibrated bundle trainer: groups samples sharing `session_ids[i] != 0`
/// into multi-view bags to jointly train `MultiViewAttentionPool` + `HierarchicalMultiLabelHead`
/// with rare-class `pos_weight`, best-`val` checkpoint restore, per-class L2 thresholds, and holdout eval.
export fn zv_train_calibrated_multiview_bundle_v1(
    embeddings: ?[*]const f32,
    l1_targets: ?[*]const u32,
    l2_targets: ?[*]const f32,
    severities: ?[*]const f32,
    tiers: ?[*]const u8,
    split_ids: ?[*]const u8,
    session_ids: ?[*]const u32,
    num_samples: usize,
    emb_dim: usize,
    num_classes: usize,
    epochs: u32,
    lr: f32,
    min_holdout_f1: f32,
    max_ece: f32,
    out_buf: ?[*]u8,
    out_cap: usize,
    out_len: ?*usize,
    out_eval: ?*BundleEvalOut,
) Status {
    const ep = embeddings orelse return .invalid_argument;
    const l1t = l1_targets orelse return .invalid_argument;
    const l2t = l2_targets orelse return .invalid_argument;
    const sevp = severities orelse return .invalid_argument;
    const tp = tiers orelse return .invalid_argument;
    const sp = split_ids orelse return .invalid_argument;
    const sids = session_ids orelse return .invalid_argument;
    const ob = out_buf orelse return .invalid_argument;
    const ol = out_len orelse return .invalid_argument;
    const oe = out_eval orelse return .invalid_argument;
    if (num_samples == 0 or emb_dim == 0 or num_classes == 0 or epochs == 0 or oe.size < @sizeOf(BundleEvalOut))
        return .invalid_argument;

    const a = std.heap.c_allocator;
    const TrainSample = vision.ml.train.Trainer.TrainSample;
    var train_list: std.ArrayList(TrainSample) = .empty;
    defer train_list.deinit(a);
    var val_list: std.ArrayList(TrainSample) = .empty;
    defer val_list.deinit(a);
    var hold_list: std.ArrayList(TrainSample) = .empty;
    defer hold_list.deinit(a);
    var unlab_list: std.ArrayList([]const f32) = .empty;
    defer unlab_list.deinit(a);

    for (0..num_samples) |i| {
        const emb_slice = ep[i * emb_dim .. (i + 1) * emb_dim];
        if (sp[i] == 3) {
            unlab_list.append(a, emb_slice) catch return .out_of_memory;
            continue;
        }
        const tier: vision.ml.train.Trainer.SourceTier = switch (tp[i]) {
            0 => .lab_ground_truth,
            1 => .adjudicated_staff,
            2 => .farmer_confirmed,
            else => .pseudo_ema,
        };
        const sample = TrainSample{
            .embedding = emb_slice,
            .l1_target = @min(@as(usize, 2), @as(usize, l1t[i])),
            .l2_targets = l2t[i * num_classes .. (i + 1) * num_classes],
            .severity_pct = sevp[i],
            .tier = tier,
            .session_id = sids[i],
        };
        if (sp[i] == 1) {
            val_list.append(a, sample) catch return .out_of_memory;
        } else if (sp[i] == 2) {
            hold_list.append(a, sample) catch return .out_of_memory;
        } else {
            train_list.append(a, sample) catch return .out_of_memory;
        }
    }
    if (train_list.items.len == 0) return .invalid_argument;

    var bundle = vision.ml.nn.Heads.AgriculturalHeadBundle.init(a, emb_dim, num_classes, 2026) catch return .out_of_memory;
    defer bundle.deinit(a);

    const eval = vision.ml.train.Trainer.trainAndCalibrateBundle(
        a,
        &bundle,
        train_list.items,
        val_list.items,
        hold_list.items,
        unlab_list.items,
        .{ .epochs = epochs, .lr = lr, .warmup_steps = @min(@as(usize, 5), train_list.items.len) },
        min_holdout_f1,
        max_ece,
    ) catch return .invalid_argument;

    const st_bytes = bundle.saveSafetensorsBytes(a) catch return .out_of_memory;
    defer a.free(st_bytes);
    if (st_bytes.len > out_cap) return .out_of_memory;
    @memcpy(ob[0..st_bytes.len], st_bytes);
    ol.* = st_bytes.len;

    oe.* = .{
        .size = @sizeOf(BundleEvalOut),
        .promotion_passed = if (eval.promotion_passed) 1 else 0,
        ._pad0 = .{ 0, 0, 0 },
        .initial_loss = eval.initial_loss,
        .final_loss = eval.final_loss,
        .best_temperature = eval.best_temperature,
        .ece_before = eval.ece_before,
        .ece_after = eval.ece_after,
        .holdout_l1_macro_f1 = eval.holdout_l1_macro_f1,
        .holdout_l2_macro_f1 = eval.holdout_l2_macro_f1,
        .holdout_severity_mae = eval.holdout_severity_mae,
        .holdout_mean_ood = eval.holdout_mean_ood,
        .pseudo_accepted = @intCast(eval.pseudo_accepted),
    };
    return .ok;
}

/// Extract a `[grid_size x grid_size]` spatial disease saliency heatmap (`[0..1]`) and
/// top hotspot bounding box `[x1, y1, x2, y2]` in `[0..1]`.
export fn zv_extract_saliency_heatmap_v1(
    encoder_handle: ?*anyopaque,
    img_bytes: ?[*]const u8,
    img_len: usize,
    mask_foreground: u8,
    out_grid_size: ?*usize,
    out_cells: ?[*]f32,
    cells_cap: usize,
    out_hotspot_box: ?[*]f32,
) Status {
    const bp = img_bytes orelse return .invalid_argument;
    const ogs = out_grid_size orelse return .invalid_argument;
    const oc = out_cells orelse return .invalid_argument;
    const ohb = out_hotspot_box orelse return .invalid_argument;
    if (img_len == 0 or cells_cap < 64) return .invalid_argument;
    const a = std.heap.c_allocator;

    var rgb = image.decodeRgb(a, bp[0..img_len]) catch |err| return switch (err) {
        error.UnsupportedFormat => .unsupported_format,
        error.OutOfMemory => .out_of_memory,
        else => .invalid_image,
    };
    defer rgb.deinit(a);

    if (encoder_handle) |h| {
        const enc: *const vision.models.backbone.DinoV2Encoder = @ptrCast(@alignCast(h));
        const grid = @as(usize, enc.input_size) / enc.patch_size;
        if (cells_cap < grid * grid) return .invalid_argument;
        const emb = a.alloc(f32, enc.outputDim()) catch return .out_of_memory;
        defer a.free(emb);
        var box: [4]f32 = .{ 0, 0, 0, 0 };
        var gs: usize = grid;
        enc.extractEmbeddingAndHeatmap(a, rgb, mask_foreground != 0, emb, oc[0 .. grid * grid], &gs, &box) catch return .out_of_memory;
        ogs.* = gs;
        @memcpy(ohb[0..4], &box);
    } else {
        var cells: [64]f32 = undefined;
        var box: [4]f32 = .{ 0, 0, 0, 0 };
        vision.models.backbone.extractAgronomicSaliencyGrid(a, rgb, &cells, &box) catch return .out_of_memory;
        ogs.* = 8;
        @memcpy(oc[0..64], &cells);
        @memcpy(ohb[0..4], &box);
    }
    return .ok;
}

pub const StandAndWeedOut = extern struct {
    size: u32,
    row_count: u32,
    plants_detected: u32,
    weed_patch_count: u32,
    row_angle_deg: f32,
    estimated_row_spacing_cm: f32,
    plants_per_m2: f32,
    emergence_uniformity_pct: f32,
    row_gap_pct: f32,
    crop_cover_pct: f32,
    inter_row_weed_cover_pct: f32,
    spot_spray_grid_8x8: [64]f32,
};

/// Analyze an encoded drone frame for row-aligned crop emergence stand count (`plants/m^2`)
/// and inter-row weed cover % + 8x8 spot-spray prescription grid.
export fn zv_analyze_stand_and_weeds_encoded_v1(
    bytes: ?[*]const u8,
    len: usize,
    gsd_cm: f32,
    out: ?*StandAndWeedOut,
) Status {
    const bp = bytes orelse return .invalid_argument;
    const o = out orelse return .invalid_argument;
    if (len == 0 or o.size < @sizeOf(StandAndWeedOut)) return .invalid_argument;
    const a = std.heap.c_allocator;

    var rgb = image.decodeRgb(a, bp[0..len]) catch |err| return switch (err) {
        error.UnsupportedFormat => .unsupported_format,
        error.OutOfMemory => .out_of_memory,
        else => .invalid_image,
    };
    defer rgb.deinit(a);

    const r = vision.drone.stand_weed.analyzeCropStandAndRowWeeds(a, rgb, gsd_cm) catch return .out_of_memory;
    o.* = .{
        .size = @sizeOf(StandAndWeedOut),
        .row_count = r.row_count,
        .plants_detected = r.plants_detected,
        .weed_patch_count = r.weed_patch_count,
        .row_angle_deg = r.row_angle_deg,
        .estimated_row_spacing_cm = r.estimated_row_spacing_cm,
        .plants_per_m2 = r.plants_per_m2,
        .emergence_uniformity_pct = r.emergence_uniformity_pct,
        .row_gap_pct = r.row_gap_pct,
        .crop_cover_pct = r.crop_cover_pct,
        .inter_row_weed_cover_pct = r.inter_row_weed_cover_pct,
        .spot_spray_grid_8x8 = r.spot_spray_grid_8x8,
    };
    return .ok;
}

/// Fuse 5-band multispectral (Green, Red, RedEdge, NIR) + optional Thermal CWSI bands
/// across baseline and current flights to detect pre-visual stress (NDRE + OSAVI + GNDVI + CWSI)
/// and emit ranked Pass-2 low-altitude macro waypoints.
export fn zv_multispectral_5band_change_v1(
    base_green: ?[*]const f32,
    base_red: ?[*]const f32,
    base_red_edge: ?[*]const f32,
    base_nir: ?[*]const f32,
    curr_green: ?[*]const f32,
    curr_red: ?[*]const f32,
    curr_red_edge: ?[*]const f32,
    curr_nir: ?[*]const f32,
    curr_thermal_c: ?[*]const f32,
    width: u32,
    height: u32,
    min_drop: f32,
    min_z: f32,
    min_patch_px: u32,
    weather_mult: f32,
    out_waypoints: ?[*]MacroWaypointOut,
    out_cap: usize,
    out_count: ?*usize,
) Status {
    const bgp = base_green orelse return .invalid_argument;
    const brp = base_red orelse return .invalid_argument;
    const brep = base_red_edge orelse return .invalid_argument;
    const bnp = base_nir orelse return .invalid_argument;
    const cgp = curr_green orelse return .invalid_argument;
    const crp = curr_red orelse return .invalid_argument;
    const crep = curr_red_edge orelse return .invalid_argument;
    const cnp = curr_nir orelse return .invalid_argument;
    const oc = out_count orelse return .invalid_argument;
    if (width == 0 or height == 0) return .invalid_argument;
    const n: usize = @as(usize, width) * @as(usize, height);
    const a = std.heap.c_allocator;

    const mkBand = struct {
        fn make(p: [*]const f32, w: u32, h: u32, count: usize) image.BandImageF32 {
            return .{ .width = w, .height = h, .values = @constCast(p[0..count]) };
        }
    }.make;

    var base_idx = vision.drone.radiometry.computeFused5BandHealthIndex(
        a,
        mkBand(bgp, width, height, n),
        mkBand(brp, width, height, n),
        mkBand(brep, width, height, n),
        mkBand(bnp, width, height, n),
        null,
    ) catch return .out_of_memory;
    defer base_idx.deinit(a);

    const thermal_opt: ?image.BandImageF32 = if (curr_thermal_c) |tp| mkBand(tp, width, height, n) else null;
    var curr_idx = vision.drone.radiometry.computeFused5BandHealthIndex(
        a,
        mkBand(cgp, width, height, n),
        mkBand(crp, width, height, n),
        mkBand(crep, width, height, n),
        mkBand(cnp, width, height, n),
        thermal_opt,
    ) catch return .out_of_memory;
    defer curr_idx.deinit(a);

    const patches = vision.drone.radiometry.detectTemporalAnomalies(a, base_idx, curr_idx, min_drop, min_z, min_patch_px) catch return .out_of_memory;
    defer a.free(patches);
    const wps = vision.drone.radiometry.planMacroWaypoints(a, patches, weather_mult, @max(out_cap, 1)) catch return .out_of_memory;
    defer a.free(wps);

    const written = @min(wps.len, out_cap);
    if (out_waypoints) |ow| {
        for (0..written) |i| {
            ow[i] = .{
                .norm_x = wps[i].norm_x,
                .norm_y = wps[i].norm_y,
                .target_altitude_m = wps[i].target_altitude_m,
                .target_gsd_cm = wps[i].target_gsd_cm,
                .priority_score = wps[i].priority_score,
                .mean_drop = wps[i].mean_drop,
                .area_px = @intCast(wps[i].area_px),
            };
        }
    }
    oc.* = written;
    return .ok;
}

/// Extract a `[grid_size x grid_size]` Class Activation Map (Patch-CAM) using optional cached
/// DINOv2 encoder AND optional trained `AgriculturalHeadBundle`, plus tight lesion `hotspotBox`.
export fn zv_extract_cam_heatmap_v1(
    encoder_handle: ?*anyopaque,
    bundle_handle: ?*anyopaque,
    img_bytes: ?[*]const u8,
    img_len: usize,
    mask_foreground: u8,
    out_grid_size: ?*usize,
    out_cells: ?[*]f32,
    cells_cap: usize,
    out_hotspot_box: ?[*]f32,
) Status {
    const bp = img_bytes orelse return .invalid_argument;
    const ogs = out_grid_size orelse return .invalid_argument;
    const oc = out_cells orelse return .invalid_argument;
    const ohb = out_hotspot_box orelse return .invalid_argument;
    if (img_len == 0 or cells_cap < 64) return .invalid_argument;
    const a = std.heap.c_allocator;

    var rgb = image.decodeRgb(a, bp[0..img_len]) catch |err| return switch (err) {
        error.UnsupportedFormat => .unsupported_format,
        error.OutOfMemory => .out_of_memory,
        else => .invalid_image,
    };
    defer rgb.deinit(a);

    if (encoder_handle) |h| {
        const enc: *const vision.models.backbone.DinoV2Encoder = @ptrCast(@alignCast(h));
        const b_opt: ?*const vision.ml.nn.Heads.AgriculturalHeadBundle = if (bundle_handle) |bh| @ptrCast(@alignCast(bh)) else null;
        const grid = @as(usize, enc.input_size) / enc.patch_size;
        if (cells_cap < grid * grid) return .invalid_argument;
        const emb = a.alloc(f32, enc.outputDim()) catch return .out_of_memory;
        defer a.free(emb);
        var box: [4]f32 = .{ 0, 0, 0, 0 };
        var gs: usize = grid;
        enc.extractCamHeatmap(a, rgb, mask_foreground != 0, b_opt, emb, oc[0 .. grid * grid], &gs, &box) catch return .out_of_memory;
        ogs.* = gs;
        @memcpy(ohb[0..4], &box);
    } else {
        var cells: [64]f32 = undefined;
        var box: [4]f32 = .{ 0, 0, 0, 0 };
        vision.models.backbone.extractAgronomicSaliencyGrid(a, rgb, &cells, &box) catch return .out_of_memory;
        ogs.* = 8;
        @memcpy(oc[0..64], &cells);
        @memcpy(ohb[0..4], &box);
    }
    return .ok;
}

/// Extract 1 or 2 multi-scale embeddings from a single plant photo:
/// - View 0: full foreground-masked leaf image (global lesion distribution)
/// - View 1 (when a localized hotspot covering 1%..75% of the frame is detected): native-pixel
///   high-resolution zoom crop around the hotspot (+15% margin) so sub-mm pycnidia/pustules survive.
export fn zv_extract_global_and_lesion_embs_v1(
    encoder_handle: ?*anyopaque,
    img_bytes: ?[*]const u8,
    img_len: usize,
    mask_foreground: u8,
    out_embs: ?[*]f32,
    emb_cap_per_view: usize,
    out_dim: ?*usize,
    out_num_views: ?*usize,
    out_hotspot_box: ?[*]f32,
) Status {
    const bp = img_bytes orelse return .invalid_argument;
    const oe = out_embs orelse return .invalid_argument;
    const od = out_dim orelse return .invalid_argument;
    const onv = out_num_views orelse return .invalid_argument;
    const ohb = out_hotspot_box orelse return .invalid_argument;
    if (img_len == 0) return .invalid_argument;
    const a = std.heap.c_allocator;

    var rgb = image.decodeRgb(a, bp[0..img_len]) catch |err| return switch (err) {
        error.UnsupportedFormat => .unsupported_format,
        error.OutOfMemory => .out_of_memory,
        else => .invalid_image,
    };
    defer rgb.deinit(a);

    var box: [4]f32 = .{ 0, 0, 0, 0 };
    var dim: usize = vision.models.backbone.AGRONOMIC_FEATURE_DIM;
    if (encoder_handle) |h| {
        const enc: *const vision.models.backbone.DinoV2Encoder = @ptrCast(@alignCast(h));
        dim = enc.outputDim();
        if (emb_cap_per_view < dim) return .invalid_argument;
        const grid = @as(usize, enc.input_size) / enc.patch_size;
        const hm = a.alloc(f32, grid * grid) catch return .out_of_memory;
        defer a.free(hm);
        var gs: usize = grid;
        enc.extractEmbeddingAndHeatmap(a, rgb, mask_foreground != 0, oe[0..dim], hm, &gs, &box) catch return .out_of_memory;
    } else {
        if (emb_cap_per_view < dim) return .invalid_argument;
        vision.models.backbone.extractAgronomicFeatureEmbeddingTta(a, rgb, 4, oe[0..dim]) catch return .out_of_memory;
        var cells: [64]f32 = undefined;
        vision.models.backbone.extractAgronomicSaliencyGrid(a, rgb, &cells, &box) catch return .out_of_memory;
    }

    var n_views: usize = 1;
    const bw = @max(0.0, box[2] - box[0]);
    const bh = @max(0.0, box[3] - box[1]);
    const area = bw * bh;
    if (area >= 0.01 and area <= 0.75) {
        var crop = vision.models.backbone.cropNormalizedBoxRgb(a, rgb, box, 0.15) catch return .out_of_memory;
        defer crop.deinit(a);
        if (encoder_handle) |h| {
            const enc: *const vision.models.backbone.DinoV2Encoder = @ptrCast(@alignCast(h));
            enc.extractEmbedding(a, crop, false, oe[dim .. 2 * dim]) catch return .out_of_memory;
        } else {
            vision.models.backbone.extractAgronomicFeatureEmbeddingTta(a, crop, 4, oe[dim .. 2 * dim]) catch return .out_of_memory;
        }
        n_views = 2;
    }

    od.* = dim;
    onv.* = n_views;
    @memcpy(ohb[0..4], &box);
    return .ok;
}

/// Online few-shot prototype update: add one verified lab/agronomist embedding to `PrototypeMemoryHead`
/// inside a live cached `AgriculturalHeadBundle` handle in < 1 ms without full retraining.
export fn zv_bundle_add_prototype_v1(
    bundle_handle: ?*anyopaque,
    class_id: u32,
    embedding: ?[*]const f32,
    emb_dim: usize,
) Status {
    const h = bundle_handle orelse return .invalid_argument;
    const ep = embedding orelse return .invalid_argument;
    const bundle: *vision.ml.nn.Heads.AgriculturalHeadBundle = @ptrCast(@alignCast(h));
    if (emb_dim != bundle.head.in_dim or class_id >= bundle.prototypes.num_classes) return .invalid_argument;
    bundle.prototypes.addPrototypeSample(class_id, ep[0..emb_dim]) catch return .invalid_argument;
    return .ok;
}

/// Serialize a live `AgriculturalHeadBundle` handle (including newly added online prototypes)
/// back into a `.safetensors` byte buffer for atomic disk persistence.
export fn zv_bundle_serialize_v1(
    bundle_handle: ?*anyopaque,
    out_buf: ?[*]u8,
    out_cap: usize,
    out_len: ?*usize,
) Status {
    const h = bundle_handle orelse return .invalid_argument;
    const ob = out_buf orelse return .invalid_argument;
    const ol = out_len orelse return .invalid_argument;
    const bundle: *const vision.ml.nn.Heads.AgriculturalHeadBundle = @ptrCast(@alignCast(h));
    const a = std.heap.c_allocator;
    const bytes = bundle.saveSafetensorsBytes(a) catch return .out_of_memory;
    defer a.free(bytes);
    if (bytes.len > out_cap) return .invalid_argument;
    @memcpy(ob[0..bytes.len], bytes);
    ol.* = bytes.len;
    return .ok;
}

/// Decode 5-band 16-bit/Float32 GeoTIFF reflectance rasters (Green, Red, RedEdge, NIR + optional
/// Thermal C) directly in Zig, compute fused NDRE + OSAVI + GNDVI + Thermal CWSI temporal anomaly
/// patches, and emit ranked Pass-2 low-altitude macro waypoints.
export fn zv_multispectral_5band_geotiff_change_v1(
    base_green_tiff: ?[*]const u8,
    base_green_len: usize,
    base_red_tiff: ?[*]const u8,
    base_red_len: usize,
    base_red_edge_tiff: ?[*]const u8,
    base_red_edge_len: usize,
    base_nir_tiff: ?[*]const u8,
    base_nir_len: usize,
    curr_green_tiff: ?[*]const u8,
    curr_green_len: usize,
    curr_red_tiff: ?[*]const u8,
    curr_red_len: usize,
    curr_red_edge_tiff: ?[*]const u8,
    curr_red_edge_len: usize,
    curr_nir_tiff: ?[*]const u8,
    curr_nir_len: usize,
    curr_thermal_tiff: ?[*]const u8,
    curr_thermal_len: usize,
    min_drop: f32,
    min_z: f32,
    min_patch_px: u32,
    weather_mult: f32,
    out_waypoints: ?[*]MacroWaypointOut,
    out_cap: usize,
    out_count: ?*usize,
) Status {
    const bgp = base_green_tiff orelse return .invalid_argument;
    const brp = base_red_tiff orelse return .invalid_argument;
    const brep = base_red_edge_tiff orelse return .invalid_argument;
    const bnp = base_nir_tiff orelse return .invalid_argument;
    const cgp = curr_green_tiff orelse return .invalid_argument;
    const crp = curr_red_tiff orelse return .invalid_argument;
    const crep = curr_red_edge_tiff orelse return .invalid_argument;
    const cnp = curr_nir_tiff orelse return .invalid_argument;
    const oc = out_count orelse return .invalid_argument;
    if (base_green_len == 0 or base_red_len == 0 or base_red_edge_len == 0 or base_nir_len == 0 or
        curr_green_len == 0 or curr_red_len == 0 or curr_red_edge_len == 0 or curr_nir_len == 0) return .invalid_argument;

    const a = std.heap.c_allocator;
    const bg = image.decodeBandF32(a, bgp[0..base_green_len]) catch return .invalid_image;
    defer bg.deinit(a);
    const br = image.decodeBandF32(a, brp[0..base_red_len]) catch return .invalid_image;
    defer br.deinit(a);
    const bre = image.decodeBandF32(a, brep[0..base_red_edge_len]) catch return .invalid_image;
    defer bre.deinit(a);
    const bn = image.decodeBandF32(a, bnp[0..base_nir_len]) catch return .invalid_image;
    defer bn.deinit(a);

    const cg = image.decodeBandF32(a, cgp[0..curr_green_len]) catch return .invalid_image;
    defer cg.deinit(a);
    const cr = image.decodeBandF32(a, crp[0..curr_red_len]) catch return .invalid_image;
    defer cr.deinit(a);
    const cre = image.decodeBandF32(a, crep[0..curr_red_edge_len]) catch return .invalid_image;
    defer cre.deinit(a);
    const cn = image.decodeBandF32(a, cnp[0..curr_nir_len]) catch return .invalid_image;
    defer cn.deinit(a);

    var cth_opt: ?image.BandImageF32 = null;
    defer if (cth_opt) |t| t.deinit(a);
    if (curr_thermal_tiff) |ctp| {
        if (curr_thermal_len > 0) {
            cth_opt = image.decodeBandF32(a, ctp[0..curr_thermal_len]) catch return .invalid_image;
        }
    }

    var base_idx = vision.drone.radiometry.computeFused5BandHealthIndex(a, bg, br, bre, bn, null) catch return .out_of_memory;
    defer base_idx.deinit(a);
    var curr_idx = vision.drone.radiometry.computeFused5BandHealthIndex(a, cg, cr, cre, cn, cth_opt) catch return .out_of_memory;
    defer curr_idx.deinit(a);

    const patches = vision.drone.radiometry.detectTemporalAnomalies(a, base_idx, curr_idx, min_drop, min_z, min_patch_px) catch return .out_of_memory;
    defer a.free(patches);
    const wps = vision.drone.radiometry.planMacroWaypoints(a, patches, weather_mult, @max(out_cap, 1)) catch return .out_of_memory;
    defer a.free(wps);

    const written = @min(wps.len, out_cap);
    if (out_waypoints) |ow| {
        for (0..written) |i| {
            ow[i] = .{
                .norm_x = wps[i].norm_x,
                .norm_y = wps[i].norm_y,
                .target_altitude_m = wps[i].target_altitude_m,
                .target_gsd_cm = wps[i].target_gsd_cm,
                .priority_score = wps[i].priority_score,
                .mean_drop = wps[i].mean_drop,
                .area_px = @intCast(wps[i].area_px),
            };
        }
    }
    oc.* = written;
    return .ok;
}

test "C ABI analyzes encoded PNG plant, soil, VESS, and drone tiles end-to-end" {
    const a = std.testing.allocator;
    try std.testing.expect(zv_version_v1() >= 100);

    var leaf = try image.RgbImage.initFill(a, 64, 64, .{ 38, 150, 44 });
    defer leaf.deinit(a);
    for (16..28) |y| {
        for (16..28) |x| leaf.set(@intCast(x), @intCast(y), .{ 195, 165, 45 });
    }
    const png_bytes = try image.codecs.png.encodeRgb(a, leaf);
    defer a.free(png_bytes);

    var pout = std.mem.zeroes(PlantAnalysisOut);
    pout.size = @sizeOf(PlantAnalysisOut);
    try std.testing.expectEqual(Status.ok, zv_analyze_plant_encoded_v1(png_bytes.ptr, png_bytes.len, 1.0, 2.0, &pout));
    try std.testing.expect(pout.chlorosis_pct > 2.0);

    var boxes: [8]DroneBoxOut = undefined;
    var count: usize = 0;
    try std.testing.expectEqual(Status.ok, zv_scan_drone_frame_encoded_v1(png_bytes.ptr, png_bytes.len, 40, 0.25, 1.5, &boxes, 8, &count));
    try std.testing.expectEqual(@as(usize, 1), count);
}
