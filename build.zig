const std = @import("std");
const zon = @import("build.zig.zon");

const lib_name = "zig-vision";
const bin_name = "zig-vision";

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const strip = b.option(bool, "strip", "Strip debug info") orelse (optimize == .fast or optimize == .small);
    const accelerate = b.option(bool, "accelerate", "Enable Apple Accelerate BLAS/AMX on native macOS") orelse (target.query.isNative() and target.result.os.tag == .macos);
    const metal = b.option(bool, "metal", "Enable Apple Metal GPU compute on macOS") orelse false;

    const tensor_mod = b.dependency("tensor", .{ .target = target, .optimize = optimize, .accelerate = accelerate, .metal = metal }).module("tensor");
    const image_mod = b.dependency("image", .{ .target = target, .optimize = optimize }).module("image");
    const ml_mod = b.dependency("ml", .{ .target = target, .optimize = optimize, .accelerate = accelerate, .metal = metal }).module("ml");

    const options = b.addOptions();
    options.addOption([]const u8, "package_name", lib_name);
    options.addOption([]const u8, "version", zon.version);

    const lib_mod = b.addModule("vision", .{
        .root_source_file = b.path("src/lib.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .imports = &.{
            .{ .name = "tensor", .module = tensor_mod },
            .{ .name = "image", .module = image_mod },
            .{ .name = "ml", .module = ml_mod },
        },
    });
    lib_mod.addOptions("build_options", options);

    const exe = b.addExecutable(.{
        .name = bin_name,
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .strip = strip,
            .link_libc = true,
            .imports = &.{
                .{ .name = "vision", .module = lib_mod },
                .{ .name = "image", .module = image_mod },
            },
        }),
    });
    b.installArtifact(exe);

    const capi_mod = b.createModule(.{
        .root_source_file = b.path("src/capi.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "vision", .module = lib_mod },
            .{ .name = "image", .module = image_mod },
        },
    });
    const static_lib = b.addLibrary(.{ .linkage = .static, .name = lib_name, .root_module = capi_mod });
    const shared_lib = b.addLibrary(.{ .linkage = .dynamic, .name = lib_name, .root_module = capi_mod });
    const lib_step = b.step("lib", "Build static and shared C ABI libraries and install header");
    lib_step.dependOn(&b.addInstallArtifact(static_lib, .{}).step);
    lib_step.dependOn(&b.addInstallArtifact(shared_lib, .{}).step);
    lib_step.dependOn(&b.addInstallHeaderFile(b.path("include/zig_vision.h"), "zig_vision.h").step);

    const test_step = b.step("test", "Run all zig-vision tests");
    const lib_tests = b.addTest(.{ .root_module = lib_mod });
    const capi_tests = b.addTest(.{ .root_module = capi_mod });
    test_step.dependOn(&b.addRunArtifact(lib_tests).step);
    test_step.dependOn(&b.addRunArtifact(capi_tests).step);
}
