const std = @import("std");
const vision = @import("vision");

pub fn main() !void {
    const v = vision.version;
    var buf: [128]u8 = undefined;
    const msg = try std.fmt.bufPrint(&buf, "zig-vision {d}.{d}.{d}\n", .{ v.major, v.minor, v.patch });
    _ = std.c.write(1, msg.ptr, msg.len);
}
