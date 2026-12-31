import { existsSync } from 'node:fs'
import { arch, platform } from 'node:os'
import { join } from 'node:path'
import { dlopen, FFIType, ptr, suffix } from 'bun:ffi'

const FILE = suffix === 'dll' ? 'zig-vision.dll' : `libzig-vision.${suffix}`

export function platformSlug(): string | null {
  const map: Record<string, string> = {
    'darwin-arm64': 'darwin-arm64',
    'darwin-x64': 'darwin-x64',
    'linux-arm64': 'linux-arm64',
    'linux-x64': 'linux-x64',
    'win32-x64': 'windows-x64',
    'win32-arm64': 'windows-arm64',
    'freebsd-x64': 'freebsd-x64',
  }
  return map[`${platform()}-${arch()}`] ?? null
}

const symbols = {
  zv_version_v1: { args: [], returns: FFIType.u32 },
  zv_backend_kind_v1: { args: [], returns: FFIType.u32 },
  zv_analyze_plant_encoded_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.f32, FFIType.f32, FFIType.ptr], returns: FFIType.i32 },
  zv_analyze_soil_encoded_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.f32, FFIType.f32, FFIType.u8, FFIType.ptr], returns: FFIType.i32 },
  zv_analyze_vess_encoded_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.f32, FFIType.f32, FFIType.ptr], returns: FFIType.i32 },
  zv_scan_drone_frame_encoded_v1: {
    args: [FFIType.ptr, FFIType.u64, FFIType.u32, FFIType.f32, FFIType.f32, FFIType.ptr, FFIType.u64, FFIType.ptr],
    returns: FFIType.i32,
  },
  zv_scan_drone_frame_neural_v1: {
    args: [FFIType.ptr, FFIType.u64, FFIType.u32, FFIType.f32, FFIType.f32, FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.ptr],
    returns: FFIType.i32,
  },
  zv_multispectral_change_v1: {
    args: [
      FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.ptr,
      FFIType.u32, FFIType.u32, FFIType.f32, FFIType.f32, FFIType.u32, FFIType.f32,
      FFIType.ptr, FFIType.u64, FFIType.ptr,
    ],
    returns: FFIType.i32,
  },
  zv_multispectral_geotiff_change_v1: {
    args: [
      FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.u64,
      FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.u64,
      FFIType.f32, FFIType.f32, FFIType.u32, FFIType.f32,
      FFIType.ptr, FFIType.u64, FFIType.ptr,
    ],
    returns: FFIType.i32,
  },
  zv_score_neural_head_v1: {
    args: [FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.u64, FFIType.f32, FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.ptr],
    returns: FFIType.i32,
  },
  zv_train_head_v1: {
    args: [
      FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.ptr,
      FFIType.u64, FFIType.u64, FFIType.u64, FFIType.u32, FFIType.f32,
      FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.ptr,
    ],
    returns: FFIType.i32,
  },
  zv_encoder_load_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.u32, FFIType.u32, FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },
  zv_encoder_free_v1: { args: [FFIType.ptr], returns: FFIType.void },
  zv_encoder_extract_encoded_v1: { args: [FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.u8, FFIType.ptr, FFIType.u64, FFIType.ptr], returns: FFIType.i32 },
  zv_encoder_extract_tta_v1: { args: [FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.u8, FFIType.u8, FFIType.ptr, FFIType.u64, FFIType.ptr], returns: FFIType.i32 },
  zv_encoder_extract_d4_batch_v1: { args: [FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.u8, FFIType.ptr, FFIType.u64, FFIType.ptr], returns: FFIType.i32 },
  zv_extract_saliency_heatmap_v1: { args: [FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.u8, FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.ptr], returns: FFIType.i32 },
  zv_convnext_load_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.u32, FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },
  zv_convnext_free_v1: { args: [FFIType.ptr], returns: FFIType.void },
  zv_convnext_extract_tta_v1: { args: [FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.u8, FFIType.ptr, FFIType.u64, FFIType.ptr], returns: FFIType.i32 },
  zv_bundle_load_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },
  zv_bundle_free_v1: { args: [FFIType.ptr], returns: FFIType.void },
  zv_bundle_get_l2_thresholds_v1: { args: [FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.ptr], returns: FFIType.i32 },
  zv_bundle_score_multiview_v1: {
    args: [FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.u64, FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.ptr],
    returns: FFIType.i32,
  },
  zv_train_calibrated_bundle_v1: {
    args: [
      FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.ptr,
      FFIType.u64, FFIType.u64, FFIType.u64, FFIType.u32, FFIType.f32, FFIType.f32, FFIType.f32,
      FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.ptr,
    ],
    returns: FFIType.i32,
  },
  zv_train_calibrated_multiview_bundle_v1: {
    args: [
      FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.ptr,
      FFIType.u64, FFIType.u64, FFIType.u64, FFIType.u32, FFIType.f32, FFIType.f32, FFIType.f32,
      FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.ptr,
    ],
    returns: FFIType.i32,
  },
  zv_analyze_stand_and_weeds_encoded_v1: {
    args: [FFIType.ptr, FFIType.u64, FFIType.f32, FFIType.ptr],
    returns: FFIType.i32,
  },
  zv_multispectral_5band_change_v1: {
    args: [
      FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.ptr,
      FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.ptr,
      FFIType.u32, FFIType.u32, FFIType.f32, FFIType.f32, FFIType.u32, FFIType.f32,
      FFIType.ptr, FFIType.u64, FFIType.ptr,
    ],
    returns: FFIType.i32,
  },
  zv_extract_cam_heatmap_v1: {
    args: [FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.u8, FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.ptr],
    returns: FFIType.i32,
  },
  zv_extract_global_and_lesion_embs_v1: {
    args: [FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.u8, FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.ptr, FFIType.ptr],
    returns: FFIType.i32,
  },
  zv_bundle_add_prototype_v1: {
    args: [FFIType.ptr, FFIType.u32, FFIType.ptr, FFIType.u64],
    returns: FFIType.i32,
  },
  zv_bundle_serialize_v1: {
    args: [FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.ptr],
    returns: FFIType.i32,
  },
  zv_multispectral_5band_geotiff_change_v1: {
    args: [
      FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.u64,
      FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.u64,
      FFIType.ptr, FFIType.u64, FFIType.f32, FFIType.f32, FFIType.u32, FFIType.f32,
      FFIType.ptr, FFIType.u64, FFIType.ptr,
    ],
    returns: FFIType.i32,
  },
} as const

let cachedLib: ReturnType<typeof dlopen<typeof symbols>> | null = null

export function candidatePaths(root = join(import.meta.dir, '..')): string[] {
  const slug = platformSlug()
  const paths: string[] = []
  if (typeof process !== 'undefined' && process.env.ZIG_VISION_LIB)
    paths.push(process.env.ZIG_VISION_LIB)
  paths.push(join(root, 'zig-out', 'lib', FILE), join(root, 'zig-out', 'bin', FILE))
  if (slug)
    paths.push(join(root, 'prebuilt', slug, FILE))
  return paths
}

function getLib() {
  if (cachedLib) return cachedLib
  const found = candidatePaths().find(p => existsSync(p))
  if (!found) throw new Error(`zig-vision native library not found. Run \`zig build lib\`.`)
  cachedLib = dlopen(found, symbols)
  return cachedLib
}

export function version(): number {
  return getLib().symbols.zv_version_v1()
}

export interface PlantVisionResult {
  qualityPassed: boolean
  isBlurry: boolean
  isPoorlyExposed: boolean
  hasExcessiveGlare: boolean
  cardDetected: boolean
  blurLaplacianVar: number
  pxPerMm: number
  dewMaskedPct: number
  leafCoverPct: number
  healthyLeafPct: number
  chlorosisPct: number
  necrosisPct: number
  powderyMildewPct: number
  rustPustulePct: number
  eppoSeverityPct: number
  lesionCount: number
  meanLesionMm: number
}

export function analyzePlantImage(bytes: Uint8Array, minBlurVar = 35.0, knownPxPerMm = 0.0): PlantVisionResult {
  const buf = new ArrayBuffer(60)
  const view = new DataView(buf)
  view.setUint32(0, 60, true)
  const rc = getLib().symbols.zv_analyze_plant_encoded_v1(ptr(bytes), bytes.length, minBlurVar, knownPxPerMm, ptr(new Uint8Array(buf)))
  if (rc !== 0) throw new Error(`zv_analyze_plant_encoded_v1 failed with status ${rc}`)
  return {
    qualityPassed: view.getUint8(4) === 1,
    isBlurry: view.getUint8(5) === 1,
    isPoorlyExposed: view.getUint8(6) === 1,
    hasExcessiveGlare: view.getUint8(7) === 1,
    cardDetected: view.getUint8(8) === 1,
    blurLaplacianVar: view.getFloat32(12, true),
    pxPerMm: view.getFloat32(16, true),
    dewMaskedPct: view.getFloat32(20, true),
    leafCoverPct: view.getFloat32(24, true),
    healthyLeafPct: view.getFloat32(28, true),
    chlorosisPct: view.getFloat32(32, true),
    necrosisPct: view.getFloat32(36, true),
    powderyMildewPct: view.getFloat32(40, true),
    rustPustulePct: view.getFloat32(44, true),
    eppoSeverityPct: view.getFloat32(48, true),
    lesionCount: view.getUint32(52, true),
    meanLesionMm: view.getFloat32(56, true),
  }
}

export type SoilCalibrationStatus = 'uncalibrated' | 'dry_baseline' | 'color_card'
export type SoilCrustingClass = 'crumbly' | 'moderate' | 'crusted_sealed'

export interface SoilSurfaceVisionResult {
  qualityPassed: boolean
  calibrationStatus: SoilCalibrationStatus
  crustingClass: SoilCrustingClass
  blurLaplacianVar: number
  pxPerMm: number
  greenCoverPct: number
  residueCoverPct: number
  bareSoilPct: number
  pondedWaterPct: number
  glcmContrast: number
  glcmHomogeneity: number
  erosionRillScore: number
  tramlineCount: number
  clodCount: number
  clodD50Mm: number
  clodD90Mm: number
  meanLabL: number
  meanLabA: number
  meanLabB: number
  moistureProxy: number
}

export function analyzeSoilSurfaceImage(
  bytes: Uint8Array,
  minBlurVar = 35.0,
  knownPxPerMm = 0.0,
  hasDryBaseline = false,
): SoilSurfaceVisionResult {
  const buf = new ArrayBuffer(76)
  const view = new DataView(buf)
  view.setUint32(0, 76, true)
  const rc = getLib().symbols.zv_analyze_soil_encoded_v1(
    ptr(bytes),
    bytes.length,
    minBlurVar,
    knownPxPerMm,
    hasDryBaseline ? 1 : 0,
    ptr(new Uint8Array(buf)),
  )
  if (rc !== 0) throw new Error(`zv_analyze_soil_encoded_v1 failed with status ${rc}`)
  const calMap: SoilCalibrationStatus[] = ['uncalibrated', 'dry_baseline', 'color_card']
  const crustMap: SoilCrustingClass[] = ['crumbly', 'moderate', 'crusted_sealed']
  return {
    qualityPassed: view.getUint8(4) === 1,
    calibrationStatus: calMap[view.getUint8(5)] ?? 'uncalibrated',
    crustingClass: crustMap[view.getUint8(6)] ?? 'moderate',
    blurLaplacianVar: view.getFloat32(8, true),
    pxPerMm: view.getFloat32(12, true),
    greenCoverPct: view.getFloat32(16, true),
    residueCoverPct: view.getFloat32(20, true),
    bareSoilPct: view.getFloat32(24, true),
    pondedWaterPct: view.getFloat32(28, true),
    glcmContrast: view.getFloat32(32, true),
    glcmHomogeneity: view.getFloat32(36, true),
    erosionRillScore: view.getFloat32(40, true),
    tramlineCount: view.getUint32(44, true),
    clodCount: view.getUint32(48, true),
    clodD50Mm: view.getFloat32(52, true),
    clodD90Mm: view.getFloat32(56, true),
    meanLabL: view.getFloat32(60, true),
    meanLabA: view.getFloat32(64, true),
    meanLabB: view.getFloat32(68, true),
    moistureProxy: view.getFloat32(72, true),
  }
}

export interface VessSpadeVisionResult {
  qualityPassed: boolean
  cardDetected: boolean
  blurLaplacianVar: number
  pxPerMm: number
  vessSqScore: number
  horizontalPanScore: number
  anaerobicMottlingPct: number
  porosityTextureContrast: number
}

export function analyzeVessSpadeImage(bytes: Uint8Array, minBlurVar = 35.0, knownPxPerMm = 0.0): VessSpadeVisionResult {
  const buf = new ArrayBuffer(32)
  const view = new DataView(buf)
  view.setUint32(0, 32, true)
  const rc = getLib().symbols.zv_analyze_vess_encoded_v1(ptr(bytes), bytes.length, minBlurVar, knownPxPerMm, ptr(new Uint8Array(buf)))
  if (rc !== 0) throw new Error(`zv_analyze_vess_encoded_v1 failed with status ${rc}`)
  return {
    qualityPassed: view.getUint8(4) === 1,
    cardDetected: view.getUint8(5) === 1,
    blurLaplacianVar: view.getFloat32(8, true),
    pxPerMm: view.getFloat32(12, true),
    vessSqScore: view.getFloat32(16, true),
    horizontalPanScore: view.getFloat32(20, true),
    anaerobicMottlingPct: view.getFloat32(24, true),
    porosityTextureContrast: view.getFloat32(28, true),
  }
}

export interface DroneTileBox {
  x1: number
  y1: number
  x2: number
  y2: number
  score: number
  classId: number
}

export function scanDroneFrameTiles(bytes: Uint8Array, tileSize = 512, overlap = 0.25, gsdCm = 1.5, maxBoxes = 64): DroneTileBox[] {
  const buf = new ArrayBuffer(maxBoxes * 24)
  const count = new BigUint64Array(1)
  const rc = getLib().symbols.zv_scan_drone_frame_encoded_v1(
    ptr(bytes),
    bytes.length,
    tileSize,
    overlap,
    gsdCm,
    ptr(new Uint8Array(buf)),
    maxBoxes,
    ptr(count),
  )
  if (rc !== 0) throw new Error(`zv_scan_drone_frame_encoded_v1 failed with status ${rc}`)
  const n = Number(count[0]!)
  const view = new DataView(buf)
  const out: DroneTileBox[] = []
  for (let i = 0; i < n; i++) {
    const off = i * 24
    out.push({
      x1: view.getFloat32(off, true),
      y1: view.getFloat32(off + 4, true),
      x2: view.getFloat32(off + 8, true),
      y2: view.getFloat32(off + 12, true),
      score: view.getFloat32(off + 16, true),
      classId: view.getUint32(off + 20, true),
    })
  }
  return out
}

export interface MultispectralMacroWaypoint {
  normX: number
  normY: number
  targetAltitudeM: number
  targetGsdCm: number
  priorityScore: number
  meanDrop: number
  areaPx: number
}

export function detectMultispectralChangeWaypoints(
  baseRed: Float32Array,
  baseNir: Float32Array,
  currRed: Float32Array,
  currNir: Float32Array,
  width: number,
  height: number,
  options: { minDrop?: number, minZ?: number, minPatchPx?: number, weatherMultiplier?: number, maxWaypoints?: number } = {},
): MultispectralMacroWaypoint[] {
  const maxWp = options.maxWaypoints ?? 16
  const buf = new ArrayBuffer(maxWp * 28)
  const count = new BigUint64Array(1)
  const rc = getLib().symbols.zv_multispectral_change_v1(
    ptr(baseRed),
    ptr(baseNir),
    ptr(currRed),
    ptr(currNir),
    width,
    height,
    options.minDrop ?? 0.14,
    options.minZ ?? 1.5,
    options.minPatchPx ?? 4,
    options.weatherMultiplier ?? 1.0,
    ptr(new Uint8Array(buf)),
    maxWp,
    ptr(count),
  )
  if (rc !== 0) throw new Error(`zv_multispectral_change_v1 failed with status ${rc}`)
  const n = Number(count[0]!)
  const view = new DataView(buf)
  const out: MultispectralMacroWaypoint[] = []
  for (let i = 0; i < n; i++) {
    const off = i * 28
    out.push({
      normX: view.getFloat32(off, true),
      normY: view.getFloat32(off + 4, true),
      targetAltitudeM: view.getFloat32(off + 8, true),
      targetGsdCm: view.getFloat32(off + 12, true),
      priorityScore: view.getFloat32(off + 16, true),
      meanDrop: view.getFloat32(off + 20, true),
      areaPx: view.getUint32(off + 24, true),
    })
  }
  return out
}

export interface NeuralHeadPrediction {
  l1Probs: [number, number, number]
  l2Probs: number[]
  severityPct: number
}

export function scoreNeuralHead(
  headSafetensors: Uint8Array,
  embedding: Float32Array,
  temperature = 1.0,
  maxClasses = 64,
): NeuralHeadPrediction {
  const l1 = new Float32Array(3)
  const l2 = new Float32Array(maxClasses)
  const l2Len = new BigUint64Array(1)
  const sev = new Float32Array(1)
  const rc = getLib().symbols.zv_score_neural_head_v1(
    ptr(headSafetensors),
    headSafetensors.length,
    ptr(embedding),
    embedding.length,
    temperature,
    ptr(l1),
    ptr(l2),
    maxClasses,
    ptr(l2Len),
    ptr(sev),
  )
  if (rc !== 0) throw new Error(`zv_score_neural_head_v1 failed with status ${rc}`)
  const nc = Number(l2Len[0]!)
  return {
    l1Probs: [l1[0]!, l1[1]!, l1[2]!],
    l2Probs: Array.from(l2.subarray(0, nc)),
    severityPct: sev[0]!,
  }
}

export function trainNeuralHead(input: {
  embeddings: Float32Array
  l1Targets: Uint32Array
  l2Targets: Float32Array
  severities: Float32Array
  tiers: Uint8Array
  numSamples: number
  embDim: number
  numClasses: number
  epochs?: number
  lr?: number
}): { safetensors: Uint8Array, finalLoss: number } {
  const cap = Math.max(65536, (3 * input.embDim + input.numClasses * input.embDim + input.embDim + 1024) * 8)
  const outBuf = new Uint8Array(cap)
  const outLen = new BigUint64Array(1)
  const finalLoss = new Float32Array(1)
  const rc = getLib().symbols.zv_train_head_v1(
    ptr(input.embeddings),
    ptr(input.l1Targets),
    ptr(input.l2Targets),
    ptr(input.severities),
    ptr(input.tiers),
    input.numSamples,
    input.embDim,
    input.numClasses,
    input.epochs ?? 60,
    input.lr ?? 0.05,
    ptr(outBuf),
    cap,
    ptr(outLen),
    ptr(finalLoss),
  )
  if (rc !== 0) throw new Error(`zv_train_head_v1 failed with status ${rc}`)
  return { safetensors: outBuf.slice(0, Number(outLen[0]!)), finalLoss: finalLoss[0]! }
}

export type ComputeBackendName = 'cpu-simd' | 'apple-accelerate' | 'apple-metal' | 'vulkan' | 'cuda'

export function backendKind(): ComputeBackendName {
  const names: ComputeBackendName[] = ['cpu-simd', 'apple-accelerate', 'apple-metal', 'vulkan', 'cuda']
  return names[getLib().symbols.zv_backend_kind_v1()] ?? 'cpu-simd'
}

export class CachedEncoderHandle {
  constructor(public readonly handle: bigint, public readonly embedDim: number) {}
  extract(imgBytes: Uint8Array, maskForeground = true): Float32Array {
    return extractImageEmbedding(imgBytes, maskForeground, this)
  }
  dispose(): void {
    getLib().symbols.zv_encoder_free_v1(this.handle)
  }
}

export function loadEncoderHandle(safetensorsBytes: Uint8Array, inputSizeOverride = 0, numHeads = 6): CachedEncoderHandle {
  const handleOut = new BigUint64Array(1)
  const dimOut = new BigUint64Array(1)
  const rc = getLib().symbols.zv_encoder_load_v1(ptr(safetensorsBytes), safetensorsBytes.length, inputSizeOverride, numHeads, ptr(handleOut), ptr(dimOut))
  if (rc !== 0) throw new Error(`zv_encoder_load_v1 failed with status ${rc}`)
  return new CachedEncoderHandle(handleOut[0]!, Number(dimOut[0]!))
}

export function extractImageEmbedding(imgBytes: Uint8Array, maskForeground = true, encoder: CachedEncoderHandle | null = null, ttaViews = 1): Float32Array {
  const cap = encoder ? encoder.embedDim : 32
  const out = new Float32Array(cap)
  const dimOut = new BigUint64Array(1)
  const rc = ttaViews > 1
    ? getLib().symbols.zv_encoder_extract_tta_v1(
        encoder ? encoder.handle : null,
        ptr(imgBytes),
        imgBytes.length,
        maskForeground ? 1 : 0,
        ttaViews,
        ptr(out),
        cap,
        ptr(dimOut),
      )
    : getLib().symbols.zv_encoder_extract_encoded_v1(
        encoder ? encoder.handle : null,
        ptr(imgBytes),
        imgBytes.length,
        maskForeground ? 1 : 0,
        ptr(out),
        cap,
        ptr(dimOut),
      )
  if (rc !== 0) throw new Error(`zv_encoder_extract failed with status ${rc}`)
  return out.slice(0, Number(dimOut[0]!))
}

export function extractImageD4Embeddings(imgBytes: Uint8Array, maskForeground = true, encoder: CachedEncoderHandle | null = null): Float32Array[] {
  const cap = encoder ? encoder.embedDim : 32
  const out = new Float32Array(cap * 4)
  const dimOut = new BigUint64Array(1)
  const rc = getLib().symbols.zv_encoder_extract_d4_batch_v1(
    encoder ? encoder.handle : null,
    ptr(imgBytes),
    imgBytes.length,
    maskForeground ? 1 : 0,
    ptr(out),
    cap,
    ptr(dimOut),
  )
  if (rc !== 0) throw new Error(`zv_encoder_extract_d4_batch_v1 failed with status ${rc}`)
  const d = Number(dimOut[0]!)
  return [0, 1, 2, 3].map(v => out.slice(v * d, (v + 1) * d))
}

export interface SpatialSaliencyHeatmap {
  gridSize: number
  cells: number[]
  hotspotBox: [number, number, number, number]
}

export function extractSaliencyHeatmap(
  imgBytes: Uint8Array,
  maskForeground = true,
  encoder: CachedEncoderHandle | null = null,
  bundle: CachedBundleHandle | null = null,
): SpatialSaliencyHeatmap {
  const cap = 2048 // up to 45x45 ViT patch grids (e.g. 518/14 = 37 -> 1369 cells)
  const cells = new Float32Array(cap)
  const gridOut = new BigUint64Array(1)
  const box = new Float32Array(4)
  const rc = bundle
    ? getLib().symbols.zv_extract_cam_heatmap_v1(
        encoder ? encoder.handle : null,
        bundle.handle,
        ptr(imgBytes),
        imgBytes.length,
        maskForeground ? 1 : 0,
        ptr(gridOut),
        ptr(cells),
        cap,
        ptr(box),
      )
    : getLib().symbols.zv_extract_saliency_heatmap_v1(
        encoder ? encoder.handle : null,
        ptr(imgBytes),
        imgBytes.length,
        maskForeground ? 1 : 0,
        ptr(gridOut),
        ptr(cells),
        cap,
        ptr(box),
      )
  if (rc !== 0) throw new Error(`zv_extract_saliency_heatmap_v1 failed with status ${rc}`)
  const g = Number(gridOut[0]!)
  return {
    gridSize: g,
    cells: Array.from(cells.subarray(0, g * g), v => Number(v.toFixed(3))),
    hotspotBox: [Number(box[0]!.toFixed(4)), Number(box[1]!.toFixed(4)), Number(box[2]!.toFixed(4)), Number(box[3]!.toFixed(4))],
  }
}

export function extractGlobalAndLesionEmbeddings(
  imgBytes: Uint8Array,
  maskForeground = true,
  encoder: CachedEncoderHandle | null = null,
): { embeddings: Float32Array[], hotspotBox: [number, number, number, number] } {
  const capPerView = encoder ? encoder.embedDim : 64
  const out = new Float32Array(2 * capPerView)
  const dimOut = new BigUint64Array(1)
  const viewsOut = new BigUint64Array(1)
  const box = new Float32Array(4)
  const rc = getLib().symbols.zv_extract_global_and_lesion_embs_v1(
    encoder ? encoder.handle : null,
    ptr(imgBytes),
    imgBytes.length,
    maskForeground ? 1 : 0,
    ptr(out),
    capPerView,
    ptr(dimOut),
    ptr(viewsOut),
    ptr(box),
  )
  if (rc !== 0) throw new Error(`zv_extract_global_and_lesion_embs_v1 failed with status ${rc}`)
  const d = Number(dimOut[0]!)
  const n = Number(viewsOut[0]!)
  const embeddings: Float32Array[] = []
  for (let i = 0; i < n; i++) embeddings.push(out.slice(i * d, (i + 1) * d))
  return {
    embeddings,
    hotspotBox: [Number(box[0]!.toFixed(4)), Number(box[1]!.toFixed(4)), Number(box[2]!.toFixed(4)), Number(box[3]!.toFixed(4))],
  }
}

export class CachedConvNeXtHandle {
  constructor(public readonly handle: bigint, public readonly embedDim: number) {}
  extract(imgBytes: Uint8Array, ttaViews = 1): Float32Array {
    const out = new Float32Array(this.embedDim)
    const dimOut = new BigUint64Array(1)
    const rc = getLib().symbols.zv_convnext_extract_tta_v1(this.handle, ptr(imgBytes), imgBytes.length, ttaViews, ptr(out), this.embedDim, ptr(dimOut))
    if (rc !== 0) throw new Error(`zv_convnext_extract_tta_v1 failed with status ${rc}`)
    return out.slice(0, Number(dimOut[0]!))
  }
  dispose(): void {
    getLib().symbols.zv_convnext_free_v1(this.handle)
  }
}

export function loadConvNeXtHandle(safetensorsBytes: Uint8Array, inputSize = 224): CachedConvNeXtHandle {
  const handleOut = new BigUint64Array(1)
  const dimOut = new BigUint64Array(1)
  const rc = getLib().symbols.zv_convnext_load_v1(ptr(safetensorsBytes), safetensorsBytes.length, inputSize, ptr(handleOut), ptr(dimOut))
  if (rc !== 0) throw new Error(`zv_convnext_load_v1 failed with status ${rc}`)
  return new CachedConvNeXtHandle(handleOut[0]!, Number(dimOut[0]!))
}

export interface BundleMultiViewPrediction {
  l1Probs: [number, number, number]
  l2Probs: number[]
  severityPct: number
  oodDistance: number
  hasPrototypes: boolean
}

export class CachedBundleHandle {
  constructor(
    public readonly handle: bigint,
    public readonly inDim: number,
    public readonly numClasses: number,
    public readonly temperature: number,
    public readonly l2Thresholds: number[],
  ) {}

  scoreMultiView(views: Float32Array, numViews: number): BundleMultiViewPrediction {
    const l1 = new Float32Array(3)
    const l2 = new Float32Array(Math.max(this.numClasses, 1))
    const l2Len = new BigUint64Array(1)
    const sev = new Float32Array(1)
    const ood = new Float32Array(1)
    const hasProto = new Uint8Array(1)
    const rc = getLib().symbols.zv_bundle_score_multiview_v1(
      this.handle,
      ptr(views),
      numViews,
      this.inDim,
      ptr(l1),
      ptr(l2),
      l2.length,
      ptr(l2Len),
      ptr(sev),
      ptr(ood),
      ptr(hasProto),
    )
    if (rc !== 0) throw new Error(`zv_bundle_score_multiview_v1 failed with status ${rc}`)
    return {
      l1Probs: [l1[0]!, l1[1]!, l1[2]!],
      l2Probs: Array.from(l2.subarray(0, Number(l2Len[0]!))),
      severityPct: sev[0]!,
      oodDistance: ood[0]!,
      hasPrototypes: hasProto[0] === 1,
    }
  }

  addPrototype(classId: number, embedding: Float32Array): void {
    const rc = getLib().symbols.zv_bundle_add_prototype_v1(this.handle, classId, ptr(embedding), embedding.length)
    if (rc !== 0) throw new Error(`zv_bundle_add_prototype_v1 failed with status ${rc}`)
  }

  serialize(maxBytes = 16 * 1024 * 1024): Uint8Array {
    const out = new Uint8Array(maxBytes)
    const outLen = new BigUint64Array(1)
    const rc = getLib().symbols.zv_bundle_serialize_v1(this.handle, ptr(out), out.length, ptr(outLen))
    if (rc !== 0) throw new Error(`zv_bundle_serialize_v1 failed with status ${rc}`)
    return out.slice(0, Number(outLen[0]!))
  }

  dispose(): void {
    getLib().symbols.zv_bundle_free_v1(this.handle)
  }
}

export function loadBundleHandle(safetensorsBytes: Uint8Array): CachedBundleHandle {
  const handleOut = new BigUint64Array(1)
  const dimOut = new BigUint64Array(1)
  const ncOut = new BigUint64Array(1)
  const tempOut = new Float32Array(1)
  const rc = getLib().symbols.zv_bundle_load_v1(ptr(safetensorsBytes), safetensorsBytes.length, ptr(handleOut), ptr(dimOut), ptr(ncOut), ptr(tempOut))
  if (rc !== 0) throw new Error(`zv_bundle_load_v1 failed with status ${rc}`)
  const handle = handleOut[0]!
  const nc = Number(ncOut[0]!)
  const threshBuf = new Float32Array(Math.max(nc, 1))
  const threshLen = new BigUint64Array(1)
  const trc = getLib().symbols.zv_bundle_get_l2_thresholds_v1(handle, ptr(threshBuf), threshBuf.length, ptr(threshLen))
  const thresholds = trc === 0 ? Array.from(threshBuf.subarray(0, Number(threshLen[0]!))) : Array.from({ length: nc }, () => 0.5)
  return new CachedBundleHandle(handle, Number(dimOut[0]!), nc, tempOut[0]!, thresholds)
}

export interface CalibratedBundleEval {
  promotionPassed: boolean
  initialLoss: number
  finalLoss: number
  bestTemperature: number
  eceBefore: number
  eceAfter: number
  holdoutL1MacroF1: number
  holdoutL2MacroF1: number
  holdoutSeverityMae: number
  holdoutMeanOod: number
  pseudoAccepted: number
}

export function trainCalibratedBundle(input: {
  embeddings: Float32Array
  l1Targets: Uint32Array
  l2Targets: Float32Array
  severities: Float32Array
  tiers: Uint8Array
  splitIds: Uint8Array // 0=train, 1=val, 2=holdout, 3=unlabeled
  sessionIds?: Uint32Array
  numSamples: number
  embDim: number
  numClasses: number
  epochs?: number
  lr?: number
  minHoldoutF1?: number
  maxEce?: number
}): { safetensors: Uint8Array, eval: CalibratedBundleEval } {
  const cap = Math.max(131072, ((3 + input.numClasses * 2 + 4) * input.embDim + 4096) * 8)
  const outBuf = new Uint8Array(cap)
  const outLen = new BigUint64Array(1)
  const evalBuf = new ArrayBuffer(48)
  const evalView = new DataView(evalBuf)
  evalView.setUint32(0, 48, true)

  const rc = input.sessionIds
    ? getLib().symbols.zv_train_calibrated_multiview_bundle_v1(
        ptr(input.embeddings),
        ptr(input.l1Targets),
        ptr(input.l2Targets),
        ptr(input.severities),
        ptr(input.tiers),
        ptr(input.splitIds),
        ptr(input.sessionIds),
        input.numSamples,
        input.embDim,
        input.numClasses,
        input.epochs ?? 70,
        input.lr ?? 0.06,
        input.minHoldoutF1 ?? 0.75,
        input.maxEce ?? 0.25,
        ptr(outBuf),
        cap,
        ptr(outLen),
        ptr(new Uint8Array(evalBuf)),
      )
    : getLib().symbols.zv_train_calibrated_bundle_v1(
        ptr(input.embeddings),
        ptr(input.l1Targets),
        ptr(input.l2Targets),
        ptr(input.severities),
        ptr(input.tiers),
        ptr(input.splitIds),
        input.numSamples,
        input.embDim,
        input.numClasses,
        input.epochs ?? 70,
        input.lr ?? 0.06,
        input.minHoldoutF1 ?? 0.75,
        input.maxEce ?? 0.25,
        ptr(outBuf),
        cap,
        ptr(outLen),
        ptr(new Uint8Array(evalBuf)),
      )
  if (rc !== 0) throw new Error(`zv_train_calibrated_bundle_v1 failed with status ${rc}`)
  return {
    safetensors: outBuf.slice(0, Number(outLen[0]!)),
    eval: {
      promotionPassed: evalView.getUint8(4) === 1,
      initialLoss: evalView.getFloat32(8, true),
      finalLoss: evalView.getFloat32(12, true),
      bestTemperature: evalView.getFloat32(16, true),
      eceBefore: evalView.getFloat32(20, true),
      eceAfter: evalView.getFloat32(24, true),
      holdoutL1MacroF1: evalView.getFloat32(28, true),
      holdoutL2MacroF1: evalView.getFloat32(32, true),
      holdoutSeverityMae: evalView.getFloat32(36, true),
      holdoutMeanOod: evalView.getFloat32(40, true),
      pseudoAccepted: evalView.getUint32(44, true),
    },
  }
}

export function detectMultispectralGeotiffChangeWaypoints(
  baseRedTiff: Uint8Array,
  baseNirTiff: Uint8Array,
  currRedTiff: Uint8Array,
  currNirTiff: Uint8Array,
  options: { minDrop?: number, minZ?: number, minPatchPx?: number, weatherMultiplier?: number, maxWaypoints?: number } = {},
): MultispectralMacroWaypoint[] {
  const maxWp = options.maxWaypoints ?? 16
  const buf = new ArrayBuffer(maxWp * 28)
  const count = new BigUint64Array(1)
  const rc = getLib().symbols.zv_multispectral_geotiff_change_v1(
    ptr(baseRedTiff),
    baseRedTiff.length,
    ptr(baseNirTiff),
    baseNirTiff.length,
    ptr(currRedTiff),
    currRedTiff.length,
    ptr(currNirTiff),
    currNirTiff.length,
    options.minDrop ?? 0.14,
    options.minZ ?? 1.5,
    options.minPatchPx ?? 4,
    options.weatherMultiplier ?? 1.0,
    ptr(new Uint8Array(buf)),
    maxWp,
    ptr(count),
  )
  if (rc !== 0) throw new Error(`zv_multispectral_geotiff_change_v1 failed with status ${rc}`)
  const n = Number(count[0]!)
  const view = new DataView(buf)
  const out: MultispectralMacroWaypoint[] = []
  for (let i = 0; i < n; i++) {
    const off = i * 28
    out.push({
      normX: view.getFloat32(off, true),
      normY: view.getFloat32(off + 4, true),
      targetAltitudeM: view.getFloat32(off + 8, true),
      targetGsdCm: view.getFloat32(off + 12, true),
      priorityScore: view.getFloat32(off + 16, true),
      meanDrop: view.getFloat32(off + 20, true),
      areaPx: view.getUint32(off + 24, true),
    })
  }
  return out
}

export function scanDroneFrameTilesNeural(
  bytes: Uint8Array,
  options: { tileSize?: number, overlap?: number, gsdCm?: number, maxBoxes?: number, encoder?: CachedEncoderHandle | null, bundle?: CachedBundleHandle | null } = {},
): DroneTileBox[] {
  const maxBoxes = options.maxBoxes ?? 64
  const buf = new ArrayBuffer(maxBoxes * 24)
  const count = new BigUint64Array(1)
  const rc = getLib().symbols.zv_scan_drone_frame_neural_v1(
    ptr(bytes),
    bytes.length,
    options.tileSize ?? 512,
    options.overlap ?? 0.25,
    options.gsdCm ?? 1.5,
    options.encoder ? options.encoder.handle : null,
    options.bundle ? options.bundle.handle : null,
    ptr(new Uint8Array(buf)),
    maxBoxes,
    ptr(count),
  )
  if (rc !== 0) throw new Error(`zv_scan_drone_frame_neural_v1 failed with status ${rc}`)
  const n = Number(count[0]!)
  const view = new DataView(buf)
  const out: DroneTileBox[] = []
  for (let i = 0; i < n; i++) {
    const off = i * 24
    out.push({
      x1: view.getFloat32(off, true),
      y1: view.getFloat32(off + 4, true),
      x2: view.getFloat32(off + 8, true),
      y2: view.getFloat32(off + 12, true),
      score: view.getFloat32(off + 16, true),
      classId: view.getUint32(off + 20, true),
    })
  }
  return out
}

export interface StandAndWeedVisionResult {
  rowCount: number
  plantsDetected: number
  weedPatchCount: number
  rowAngleDeg: number
  estimatedRowSpacingCm: number
  plantsPerM2: number
  emergenceUniformityPct: number
  rowGapPct: number
  cropCoverPct: number
  interRowWeedCoverPct: number
  spotSprayGrid8x8: number[]
}

export function analyzeCropStandAndRowWeeds(bytes: Uint8Array, gsdCm = 1.0): StandAndWeedVisionResult {
  const structSize = 44 + 64 * 4 // 300 bytes
  const buf = new ArrayBuffer(structSize)
  const view = new DataView(buf)
  view.setUint32(0, structSize, true)
  const rc = getLib().symbols.zv_analyze_stand_and_weeds_encoded_v1(ptr(bytes), bytes.length, gsdCm, ptr(new Uint8Array(buf)))
  if (rc !== 0) throw new Error(`zv_analyze_stand_and_weeds_encoded_v1 failed with status ${rc}`)
  const grid: number[] = []
  for (let i = 0; i < 64; i++) grid.push(Number(view.getFloat32(44 + i * 4, true).toFixed(3)))
  return {
    rowCount: view.getUint32(4, true),
    plantsDetected: view.getUint32(8, true),
    weedPatchCount: view.getUint32(12, true),
    rowAngleDeg: view.getFloat32(16, true),
    estimatedRowSpacingCm: view.getFloat32(20, true),
    plantsPerM2: view.getFloat32(24, true),
    emergenceUniformityPct: view.getFloat32(28, true),
    rowGapPct: view.getFloat32(32, true),
    cropCoverPct: view.getFloat32(36, true),
    interRowWeedCoverPct: view.getFloat32(40, true),
    spotSprayGrid8x8: grid,
  }
}

export function detectMultispectral5BandChangeWaypoints(input: {
  baseGreen: Float32Array
  baseRed: Float32Array
  baseRedEdge: Float32Array
  baseNir: Float32Array
  currGreen: Float32Array
  currRed: Float32Array
  currRedEdge: Float32Array
  currNir: Float32Array
  currThermalC?: Float32Array | null
  width: number
  height: number
  minDrop?: number
  minZ?: number
  minPatchPx?: number
  weatherMultiplier?: number
  maxWaypoints?: number
}): MultispectralMacroWaypoint[] {
  const maxWp = input.maxWaypoints ?? 16
  const buf = new ArrayBuffer(maxWp * 28)
  const count = new BigUint64Array(1)
  const rc = getLib().symbols.zv_multispectral_5band_change_v1(
    ptr(input.baseGreen),
    ptr(input.baseRed),
    ptr(input.baseRedEdge),
    ptr(input.baseNir),
    ptr(input.currGreen),
    ptr(input.currRed),
    ptr(input.currRedEdge),
    ptr(input.currNir),
    input.currThermalC ? ptr(input.currThermalC) : null,
    input.width,
    input.height,
    input.minDrop ?? 0.12,
    input.minZ ?? 1.5,
    input.minPatchPx ?? 4,
    input.weatherMultiplier ?? 1.0,
    ptr(new Uint8Array(buf)),
    maxWp,
    ptr(count),
  )
  if (rc !== 0) throw new Error(`zv_multispectral_5band_change_v1 failed with status ${rc}`)
  const n = Number(count[0]!)
  const view = new DataView(buf)
  const out: MultispectralMacroWaypoint[] = []
  for (let i = 0; i < n; i++) {
    const off = i * 28
    out.push({
      normX: view.getFloat32(off, true),
      normY: view.getFloat32(off + 4, true),
      targetAltitudeM: view.getFloat32(off + 8, true),
      targetGsdCm: view.getFloat32(off + 12, true),
      priorityScore: view.getFloat32(off + 16, true),
      meanDrop: view.getFloat32(off + 20, true),
      areaPx: view.getUint32(off + 24, true),
    })
  }
  return out
}

export function detectMultispectral5BandGeotiffChangeWaypoints(input: {
  baseGreenTiff: Uint8Array
  baseRedTiff: Uint8Array
  baseRedEdgeTiff: Uint8Array
  baseNirTiff: Uint8Array
  currGreenTiff: Uint8Array
  currRedTiff: Uint8Array
  currRedEdgeTiff: Uint8Array
  currNirTiff: Uint8Array
  currThermalTiff?: Uint8Array | null
  minDrop?: number
  minZ?: number
  minPatchPx?: number
  weatherMultiplier?: number
  maxWaypoints?: number
}): MultispectralMacroWaypoint[] {
  const maxWp = input.maxWaypoints ?? 16
  const buf = new ArrayBuffer(maxWp * 28)
  const count = new BigUint64Array(1)
  const rc = getLib().symbols.zv_multispectral_5band_geotiff_change_v1(
    ptr(input.baseGreenTiff),
    input.baseGreenTiff.length,
    ptr(input.baseRedTiff),
    input.baseRedTiff.length,
    ptr(input.baseRedEdgeTiff),
    input.baseRedEdgeTiff.length,
    ptr(input.baseNirTiff),
    input.baseNirTiff.length,
    ptr(input.currGreenTiff),
    input.currGreenTiff.length,
    ptr(input.currRedTiff),
    input.currRedTiff.length,
    ptr(input.currRedEdgeTiff),
    input.currRedEdgeTiff.length,
    ptr(input.currNirTiff),
    input.currNirTiff.length,
    input.currThermalTiff ? ptr(input.currThermalTiff) : null,
    input.currThermalTiff ? input.currThermalTiff.length : 0,
    input.minDrop ?? 0.12,
    input.minZ ?? 1.5,
    input.minPatchPx ?? 4,
    input.weatherMultiplier ?? 1.0,
    ptr(new Uint8Array(buf)),
    maxWp,
    ptr(count),
  )
  if (rc !== 0) throw new Error(`zv_multispectral_5band_geotiff_change_v1 failed with status ${rc}`)
  const n = Number(count[0]!)
  const view = new DataView(buf)
  const out: MultispectralMacroWaypoint[] = []
  for (let i = 0; i < n; i++) {
    const off = i * 28
    out.push({
      normX: view.getFloat32(off, true),
      normY: view.getFloat32(off + 4, true),
      targetAltitudeM: view.getFloat32(off + 8, true),
      targetGsdCm: view.getFloat32(off + 12, true),
      priorityScore: view.getFloat32(off + 16, true),
      meanDrop: view.getFloat32(off + 20, true),
      areaPx: view.getUint32(off + 24, true),
    })
  }
  return out
}
