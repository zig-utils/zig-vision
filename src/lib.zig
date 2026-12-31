//! `zig-vision` (`vision` module):
//! Pure-Zig agricultural & automated drone perception runtime built exclusively on
//! `zig-tensor`, `zig-image`, and `zig-ml`.
const std = @import("std");
const build_options = @import("build_options");

pub const version = std.SemanticVersion.parse(build_options.version) catch unreachable;
pub const tensor = @import("tensor");
pub const image = @import("image");
pub const ml = @import("ml");

pub const drone = struct {
    pub const radiometry = @import("drone/radiometry.zig");
    pub const tiling = @import("drone/tiling.zig");
    pub const edge_imx500 = @import("drone/edge_imx500.zig");
    pub const stand_weed = @import("drone/stand_weed.zig");
};

pub const models = struct {
    pub const backbone = @import("models/VisionBackbone.zig");
};

pub const agronomy = struct {
    pub const plant = @import("agronomy/plant_analyzer.zig");
    pub const soil = @import("agronomy/soil_analyzer.zig");
};

test {
    std.testing.refAllDecls(@This());
    std.testing.refAllDecls(drone);
    std.testing.refAllDecls(models);
    std.testing.refAllDecls(agronomy);
}
