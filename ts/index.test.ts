import { describe, expect, it } from 'bun:test'
import {
  analyzeCropStandAndRowWeeds,
  analyzePlantImage,
  analyzeSoilSurfaceImage,
  analyzeVessSpadeImage,
  backendKind,
  detectMultispectral5BandChangeWaypoints,
  detectMultispectralChangeWaypoints,
  extractGlobalAndLesionEmbeddings,
  extractImageD4Embeddings,
  extractImageEmbedding,
  extractSaliencyHeatmap,
  loadBundleHandle,
  scanDroneFrameTiles,
  scanDroneFrameTilesNeural,
  scoreNeuralHead,
  trainCalibratedBundle,
  trainNeuralHead,
  version,
} from './index'

function makePpm(w: number, h: number, fn: (x: number, y: number) => [number, number, number]): Uint8Array {
  const hdr = new TextEncoder().encode(`P6\n${w} ${h}\n255\n`)
  const out = new Uint8Array(hdr.length + w * h * 3)
  out.set(hdr, 0)
  let off = hdr.length
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const [r, g, b] = fn(x, y)
      out[off++] = r
      out[off++] = g
      out[off++] = b
    }
  }
  return out
}

describe('zig-vision Bun FFI', () => {
  it('analyzes plant sickness, soil surface, VESS spade test, and tiled drone frames natively', () => {
    expect(version()).toBeGreaterThanOrEqual(100)

    const leafPpm = makePpm(64, 64, (x, y) => {
      if (x >= 16 && x < 28 && y >= 16 && y < 28) return [195, 165, 45] // chlorotic patch
      return (x + y) % 2 === 0 ? [32, 145, 40] : [42, 158, 48]
    })
    const plant = analyzePlantImage(leafPpm, 5.0, 2.0)
    expect(plant.chlorosisPct).toBeGreaterThan(2)
    expect(plant.lesionCount).toBe(1)

    const boxes = scanDroneFrameTiles(leafPpm, 40, 0.25, 1.5)
    expect(boxes.length).toBe(1)

    const soilPpm = makePpm(64, 64, x => (x < 32 ? [205, 180, 115] : [88, 66, 48]))
    const soil = analyzeSoilSurfaceImage(soilPpm, 1.0, 1.0, false)
    expect(soil.residueCoverPct).toBeGreaterThan(40)
    expect(soil.bareSoilPct).toBeGreaterThan(40)
    expect(soil.calibrationStatus).toBe('uncalibrated')

    const vessPpm = makePpm(64, 64, (_x, y) => (y === 32 ? [30, 30, 30] : y === 33 ? [170, 170, 170] : [95, 92, 90]))
    const vess = analyzeVessSpadeImage(vessPpm, 1.0, 1.0)
    expect(vess.vessSqScore).toBeGreaterThanOrEqual(3.0)
  })

  it('runs native multispectral NDVI temporal change -> Pass-2 waypoints and pure-Zig neural head train/score round-trip', () => {
    const w = 16
    const h = 16
    const baseRed = new Float32Array(w * h).fill(0.08)
    const baseNir = new Float32Array(w * h).fill(0.68)
    const currRed = new Float32Array(w * h).fill(0.08)
    const currNir = new Float32Array(w * h).fill(0.67)
    // Inject a 4x4 fungal stress patch where red rises and NIR falls
    for (let y = 3; y < 7; y++) {
      for (let x = 4; x < 8; x++) {
        currRed[y * w + x] = 0.25
        currNir[y * w + x] = 0.40
      }
    }
    const wps = detectMultispectralChangeWaypoints(baseRed, baseNir, currRed, currNir, w, h, { weatherMultiplier: 1.5 })
    expect(wps.length).toBe(1)
    expect(wps[0]!.areaPx).toBe(16)
    expect(wps[0]!.targetAltitudeM).toBe(8)

    // Train a pure-Zig HierarchicalMultiLabelHead into .safetensors bytes and score with temperature calibration
    const trained = trainNeuralHead({
      embeddings: new Float32Array([
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
      ]),
      l1Targets: new Uint32Array([0, 1, 2]),
      l2Targets: new Float32Array([
        0, 0, 0,
        1, 0, 0,
        0, 1, 0,
      ]),
      severities: new Float32Array([0, 40, 15]),
      tiers: new Uint8Array([0, 0, 1]),
      numSamples: 3,
      embDim: 4,
      numClasses: 3,
      epochs: 80,
      lr: 0.08,
    })
    expect(trained.safetensors.length).toBeGreaterThan(64)
    expect(trained.finalLoss).toBeLessThan(1.0)

    const pred = scoreNeuralHead(trained.safetensors, new Float32Array([0, 1, 0, 0]), 1.0, 8)
    expect(pred.l1Probs[1]).toBeGreaterThan(0.6)
    expect(pred.l2Probs[0]).toBeGreaterThan(0.5)
    expect(pred.severityPct).toBeGreaterThan(20)
  })

  it('extracts deterministic image embeddings, trains calibrated OOD bundle with val/holdout splits, and caches native handle', () => {
    expect(['cpu-simd', 'apple-accelerate', 'apple-metal', 'vulkan', 'cuda']).toContain(backendKind())

    const healthyImg = makePpm(48, 48, (x, y) => ((x + y) % 2 === 0 ? [34, 150, 42] : [42, 160, 48]))
    const rustImg = makePpm(48, 48, (x, y) => (x >= 10 && x < 34 && y >= 10 && y < 34 ? [190, 95, 32] : [36, 148, 42]))
    const chloroImg = makePpm(48, 48, (x, y) => (x >= 8 && x < 36 && y >= 8 && y < 36 ? [210, 195, 45] : [38, 146, 44]))
    const oodBootImg = makePpm(48, 48, () => [20, 22, 180])

    const eH = extractImageEmbedding(healthyImg, true, null, 4)
    const eR = extractImageEmbedding(rustImg, true, null, 4)
    const eC = extractImageEmbedding(chloroImg, true, null, 4)
    const eOod = extractImageEmbedding(oodBootImg, true, null, 1)
    expect(eH.length).toBe(32)
    const d4 = extractImageD4Embeddings(rustImg, true)
    expect(d4.length).toBe(4)
    expect(d4[0]!.length).toBe(32)

    const heatmap = extractSaliencyHeatmap(rustImg, true, null)
    expect(heatmap.gridSize).toBe(8)
    expect(heatmap.cells.length).toBe(64)
    expect(heatmap.hotspotBox[2]).toBeGreaterThan(heatmap.hotspotBox[0])
    expect(heatmap.hotspotBox[3]).toBeGreaterThan(heatmap.hotspotBox[1])

    const allEmbs = new Float32Array(10 * 32)
    ;[eH, eR, eC, eH, eR, eC, eH, eR, eC, eR].forEach((e, i) => allEmbs.set(e, i * 32))
    const l1 = new Uint32Array([0, 1, 2, 0, 1, 2, 0, 1, 2, 0])
    const l2 = new Float32Array([
      0, 0, 1, 0, 0, 1,
      0, 0, 1, 0, 0, 1,
      0, 0, 1, 0, 0, 1,
      0, 0,
    ])
    const sev = new Float32Array([0, 35, 25, 0, 35, 25, 0, 35, 25, 0])
    const tiers = new Uint8Array([0, 0, 1, 0, 0, 1, 0, 0, 1, 3])
    const splits = new Uint8Array([0, 0, 0, 1, 1, 1, 2, 2, 2, 3])
    const sessionIds = new Uint32Array([1, 2, 3, 4, 5, 6, 7, 8, 9, 0])

    const trained = trainCalibratedBundle({
      embeddings: allEmbs,
      l1Targets: l1,
      l2Targets: l2,
      severities: sev,
      tiers,
      splitIds: splits,
      sessionIds,
      numSamples: 10,
      embDim: 32,
      numClasses: 2,
      epochs: 80,
      lr: 0.08,
      minHoldoutF1: 0.75,
      maxEce: 0.4,
    })
    expect(trained.eval.holdoutL1MacroF1).toBeGreaterThanOrEqual(0.75)
    expect(trained.eval.promotionPassed).toBe(true)

    const bundle = loadBundleHandle(trained.safetensors)
    try {
      expect(bundle.l2Thresholds.length).toBe(2)
      const twoViews = new Float32Array(64)
      twoViews.set(eR, 0)
      twoViews.set(eR, 32)
      const predIn = bundle.scoreMultiView(twoViews, 2)
      expect(predIn.hasPrototypes).toBe(true)
      expect(predIn.l1Probs[1]).toBeGreaterThan(0.55)
      expect(predIn.oodDistance).toBeLessThan(0.2)

      const predOod = bundle.scoreMultiView(eOod, 1)
      expect(predOod.oodDistance).toBeGreaterThan(predIn.oodDistance)

      const boxes = scanDroneFrameTilesNeural(chloroImg, { tileSize: 32, overlap: 0.25, gsdCm: 1.5, bundle })
      expect(boxes.length).toBeGreaterThanOrEqual(1)

      // Online few-shot prototype addition + round-trip serialization (< 5 ms, no retrain)
      const beforeOod = bundle.scoreMultiView(eOod, 1).oodDistance
      bundle.addPrototype(3, eOod)
      const afterOod = bundle.scoreMultiView(eOod, 1).oodDistance
      expect(afterOod).toBeLessThan(beforeOod)
      const serialized = bundle.serialize()
      expect(serialized.length).toBeGreaterThan(64)

      // Global + high-res lesion zoom multi-scale extraction
      const multiScale = extractGlobalAndLesionEmbeddings(rustImg, true, null)
      expect(multiScale.embeddings.length).toBe(2)
      expect(multiScale.embeddings[0]!.length).toBe(32)
      expect(multiScale.embeddings[1]!.length).toBe(32)
    } finally {
      bundle.dispose()
    }

    // 5-band NDRE/OSAVI/GNDVI/Thermal change detection + row-aligned stand count & inter-row weeds
    const n5 = 16 * 16
    const bG = new Float32Array(n5).fill(0.10)
    const bR = new Float32Array(n5).fill(0.06)
    const bRE = new Float32Array(n5).fill(0.22)
    const bN = new Float32Array(n5).fill(0.72)
    const cRE = new Float32Array(n5).fill(0.22)
    const cTh = new Float32Array(n5).fill(22.0)
    for (let y = 4; y < 8; y++) for (let x = 4; x < 8; x++) { cRE[y * 16 + x] = 0.48; cTh[y * 16 + x] = 26.5 }
    const wp5 = detectMultispectral5BandChangeWaypoints({
      baseGreen: bG, baseRed: bR, baseRedEdge: bRE, baseNir: bN,
      currGreen: bG, currRed: bR, currRedEdge: cRE, currNir: bN, currThermalC: cTh,
      width: 16, height: 16,
    })
    expect(wp5.length).toBe(1)

    const rowImg = makePpm(96, 80, (x, y) => {
      for (const ry of [16, 40, 64]) {
        if (Math.abs(y - ry) <= 2 && x >= 8 && x < 88 && ((x - 8) % 16) < 5) return [36, 152, 42]
      }
      if (y >= 26 && y < 31 && x >= 30 && x < 38) return [44, 165, 38]
      return [105, 78, 56]
    })
    const stand = analyzeCropStandAndRowWeeds(rowImg, 1.0)
    expect(stand.rowCount).toBe(3)
    expect(stand.plantsDetected).toBeGreaterThanOrEqual(12)
    expect(stand.weedPatchCount).toBe(1)
    expect(stand.spotSprayGrid8x8.length).toBe(64)
  })
})
