/// <reference types="@webgpu/types" />
import './style.css'

type GlyphData = {
  glyphs: string[]
  patterns: Float32Array
  brightness: Float32Array
  glyphQuality: number
}

type GpuContext = {
  device: GPUDevice
  queue: GPUQueue
  adapter: GPUAdapter
}

type RenderResources = {
  renderPipeline: GPURenderPipeline
  computePipeline: GPUComputePipeline
  paramsBuffer: GPUBuffer
  paramsArrayBuffer: ArrayBuffer
  paramsU32: Uint32Array
  paramsF32: Float32Array
  renderBindGroup: GPUBindGroup
  computeBindGroup: GPUBindGroup
  sourceTexture: GPUTexture
  sourceView: GPUTextureView
  sourceSampler: GPUSampler
  outputBuffer: GPUBuffer
  stagingBuffers: GPUBuffer[]
  stagingPromises: Array<Promise<void> | null>
  stagingHandlers: boolean[]
  glyphPatternBuffer: GPUBuffer
  glyphBrightnessBuffer: GPUBuffer
  gridWidth: number
  gridHeight: number
  renderWidth: number
  renderHeight: number
  glyphCount: number
  glyphQuality: number
  cellSize: number
  brightness: number
}

const app = document.querySelector<HTMLDivElement>('#app')!
app.innerHTML = `
  <div class="app">
    <header class="toolbar">
      <div class="metrics">FPS: <span id="fps">0</span></div>
      <button id="perfSweep" type="button">Perf sweep</button>
    </header>
    <section class="controls">
      <label class="control">Cell Size <input id="cellSize" type="range"/></label>
      <label class="control">Glyph Quality <input id="glyphQuality" type="range"/></label>
      <label class="control">Brightness <input id="brightness" type="range"/></label>
    </section>
    <pre id="ascii"></pre>
    <div id="status"></div>
  </div>
`

const asciiEl = document.querySelector<HTMLPreElement>('#ascii')!
const fpsEl = document.querySelector<HTMLSpanElement>('#fps')!
const statusEl = document.querySelector<HTMLDivElement>('#status')!
const cellSizeInput = document.querySelector<HTMLInputElement>('#cellSize')!
const glyphQualityInput = document.querySelector<HTMLInputElement>('#glyphQuality')!
const brightnessInput = document.querySelector<HTMLInputElement>('#brightness')!
const perfSweepButton = document.querySelector<HTMLButtonElement>('#perfSweep')!

const glyphs = Array.from({ length: 95 }, (_, i) => String.fromCharCode(32 + i))

const defaults = {
  cellSize: 8,
  glyphQuality: 8,
  brightness: 1.0
}

cellSizeInput.min = '4'
cellSizeInput.max = '24'
cellSizeInput.step = '1'
cellSizeInput.value = String(defaults.cellSize)

glyphQualityInput.min = '4'
glyphQualityInput.max = '16'
glyphQualityInput.step = '1'
glyphQualityInput.value = String(defaults.glyphQuality)

brightnessInput.min = '0.4'
brightnessInput.max = '2.0'
brightnessInput.step = '0.05'
brightnessInput.value = String(defaults.brightness)

const MAX_GLYPH_QUALITY = 16
const STAGING_COUNT = 2

const renderShaderCode = `
struct Params {
  renderSize: vec2<u32>,
  gridSize: vec2<u32>,
  cellSize: u32,
  glyphQuality: u32,
  glyphCount: u32,
  _pad0: u32,
  time: f32,
  brightness: f32,
  _pad1: vec2<f32>,
}

@group(0) @binding(0) var<uniform> params: Params;

struct VSOut {
  @builtin(position) position: vec4<f32>,
  @location(0) uv: vec2<f32>,
}

fn hash12(p: vec2<f32>) -> f32 {
  let h = dot(p, vec2<f32>(127.1, 311.7));
  return fract(sin(h) * 43758.5453);
}

fn hash22(p: vec2<f32>) -> vec2<f32> {
  let x = hash12(p);
  let y = hash12(p + vec2<f32>(19.1, 83.7));
  return vec2<f32>(x, y);
}

@vertex
fn vsMain(@builtin(vertex_index) index: u32) -> VSOut {
  var positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0)
  );
  var uvs = array<vec2<f32>, 3>(
    vec2<f32>(0.0, 0.0),
    vec2<f32>(2.0, 0.0),
    vec2<f32>(0.0, 2.0)
  );
  var out: VSOut;
  out.position = vec4<f32>(positions[index], 0.0, 1.0);
  out.uv = uvs[index];
  return out;
}

@fragment
fn fsMain(input: VSOut) -> @location(0) vec4<f32> {
  let uv = input.uv;
  let scale = 6.0;
  let pos = uv * scale;
  let cell = floor(pos);
  var min1 = 1e9;
  var min2 = 1e9;
  for (var y = -1; y <= 1; y = y + 1) {
    for (var x = -1; x <= 1; x = x + 1) {
      let neighbor = cell + vec2<f32>(f32(x), f32(y));
      let rand = hash22(neighbor);
      let wobble = 0.5 + 0.5 * sin(params.time * 0.5 + rand * 6.2831);
      let point = neighbor + wobble;
      let d = distance(pos, point);
      if (d < min1) {
        min2 = min1;
        min1 = d;
      } else if (d < min2) {
        min2 = d;
      }
    }
  }
  let edge = min2 - min1;
  let value = smoothstep(0.02, 0.2, edge);
  return vec4<f32>(vec3(value), 1.0);
}
`

const computeShaderCode = `
const MAX_QUALITY: u32 = ${MAX_GLYPH_QUALITY}u;

struct Params {
  renderSize: vec2<u32>,
  gridSize: vec2<u32>,
  cellSize: u32,
  glyphQuality: u32,
  glyphCount: u32,
  _pad0: u32,
  time: f32,
  brightness: f32,
  _pad1: vec2<f32>,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var srcSampler: sampler;
@group(0) @binding(2) var srcTexture: texture_2d<f32>;
@group(0) @binding(3) var<storage, read> glyphPatterns: array<f32>;
@group(0) @binding(4) var<storage, read> glyphBrightness: array<f32>;
@group(0) @binding(5) var<storage, read_write> output: array<u32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.gridSize.x || gid.y >= params.gridSize.y) {
    return;
  }

  let gridIndex = gid.y * params.gridSize.x + gid.x;
  let cellOrigin = vec2<f32>(
    f32(gid.x * params.cellSize),
    f32(gid.y * params.cellSize)
  );
  let renderSize = vec2<f32>(f32(params.renderSize.x), f32(params.renderSize.y));
  let glyphQuality = params.glyphQuality;
  let glyphStride = glyphQuality * glyphQuality;

  var samples: array<f32, ${MAX_GLYPH_QUALITY * MAX_GLYPH_QUALITY}>;
  var sampleSum = 0.0;

  for (var y = 0u; y < glyphQuality; y = y + 1u) {
    for (var x = 0u; x < glyphQuality; x = x + 1u) {
      let offset = vec2<f32>(
        (f32(x) + 0.5) * f32(params.cellSize) / f32(glyphQuality),
        (f32(y) + 0.5) * f32(params.cellSize) / f32(glyphQuality)
      );
      let uv = (cellOrigin + offset) / renderSize;
      let sample = textureSampleLevel(srcTexture, srcSampler, uv, 0.0).r * params.brightness;
      let clamped = clamp(sample, 0.0, 1.0);
      let sampleIndex = y * glyphQuality + x;
      samples[sampleIndex] = clamped;
      sampleSum = sampleSum + clamped;
    }
  }

  let sampleAvg = sampleSum / f32(glyphStride);

  var bestIndex = 0u;
  var bestDist = 1e12;

  for (var glyph = 0u; glyph < params.glyphCount; glyph = glyph + 1u) {
    let brightnessDist = (sampleAvg - glyphBrightness[glyph]);
    var spatialDist = 0.0;
    let baseIndex = glyph * glyphStride;

    for (var y = 0u; y < glyphQuality; y = y + 1u) {
      for (var x = 0u; x < glyphQuality; x = x + 1u) {
        let idx = y * glyphQuality + x;
        let glyphValue = glyphPatterns[baseIndex + idx];
        let diff = samples[idx] - glyphValue;
        spatialDist = spatialDist + diff * diff;
      }
    }

    let dist = spatialDist + brightnessDist * brightnessDist * f32(glyphStride);
    if (dist < bestDist) {
      bestDist = dist;
      bestIndex = glyph;
    }
  }

  output[gridIndex] = bestIndex;
}
`

async function init(): Promise<void> {
  if (!navigator.gpu) {
    statusEl.textContent = 'WebGPU not supported in this browser.'
    return
  }

  const adapter = await navigator.gpu.requestAdapter()
  if (!adapter) {
    statusEl.textContent = 'No GPU adapter found.'
    return
  }

  const device = await adapter.requestDevice()
  const gpu: GpuContext = { device, queue: device.queue, adapter }

  let glyphData = createGlyphData(defaults.glyphQuality)
  let resources = createResources(gpu, glyphData, defaults.cellSize, defaults.brightness)

  let lastFrame = performance.now()
  let fpsAccumulator = 0
  let fpsFrames = 0
  let lastFpsUpdate = performance.now()
  let frameIndex = 0

  const resizeObserver = new ResizeObserver(() => {
    const nextResources = updateRenderSize(gpu, resources, glyphData)
    resources = nextResources
  })

  resizeObserver.observe(asciiEl)

  cellSizeInput.addEventListener('input', () => {
    const next = clampNumber(parseInt(cellSizeInput.value, 10), 4, 24)
    resources.cellSize = next
    const nextResources = updateRenderSize(gpu, resources, glyphData)
    resources = nextResources
  })

  glyphQualityInput.addEventListener('input', () => {
    const next = clampNumber(parseInt(glyphQualityInput.value, 10), 4, MAX_GLYPH_QUALITY)
    glyphData = createGlyphData(next)
    const nextResources = updateGlyphData(gpu, resources, glyphData)
    resources = nextResources
  })

  brightnessInput.addEventListener('input', () => {
    resources.brightness = clampNumber(parseFloat(brightnessInput.value), 0.4, 2.0)
  })

  perfSweepButton.addEventListener('click', async () => {
    perfSweepButton.disabled = true
    const sizes = [4, 6, 8, 10, 12, 14, 16, 18, 20]
    const results: Record<number, number> = {}

    for (const size of sizes) {
      resources.cellSize = size
      cellSizeInput.value = String(size)
      resources = updateRenderSize(gpu, resources, glyphData)
      const fps = await sampleFps(1000)
      results[size] = fps
    }

    // eslint-disable-next-line no-console
    console.log('Perf sweep (cell size -> fps):', results)
    perfSweepButton.disabled = false
  })

  statusEl.textContent = `WebGPU: Active`

  function renderFrame(now: number): void {
    const delta = now - lastFrame
    lastFrame = now

    fpsAccumulator += 1000 / Math.max(delta, 1)
    fpsFrames += 1

    if (now - lastFpsUpdate > 300) {
      const avgFps = fpsAccumulator / fpsFrames
      fpsEl.textContent = avgFps.toFixed(1)
      lastFpsUpdate = now
      fpsAccumulator = 0
      fpsFrames = 0
    }

    const timeSeconds = now / 1000
    updateParamsBuffer(gpu, resources, timeSeconds)

    const commandEncoder = gpu.device.createCommandEncoder()

    const renderPass = commandEncoder.beginRenderPass({
      colorAttachments: [
        {
          view: resources.sourceView,
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
          loadOp: 'clear',
          storeOp: 'store'
        }
      ]
    })

    renderPass.setPipeline(resources.renderPipeline)
    renderPass.setBindGroup(0, resources.renderBindGroup)
    renderPass.draw(3)
    renderPass.end()

    const computePass = commandEncoder.beginComputePass()
    computePass.setPipeline(resources.computePipeline)
    computePass.setBindGroup(0, resources.computeBindGroup)
    computePass.dispatchWorkgroups(
      Math.ceil(resources.gridWidth / 8),
      Math.ceil(resources.gridHeight / 8)
    )
    computePass.end()

    const writeIndex = frameIndex % STAGING_COUNT
    const readIndex = (frameIndex + STAGING_COUNT - 1) % STAGING_COUNT
    const writeBuffer = resources.stagingBuffers[writeIndex]

    if (writeBuffer.mapState === 'unmapped') {
      commandEncoder.copyBufferToBuffer(
        resources.outputBuffer,
        0,
        writeBuffer,
        0,
        resources.gridWidth * resources.gridHeight * 4
      )
    }

    gpu.queue.submit([commandEncoder.finish()])

    if (writeBuffer.mapState === 'unmapped') {
      const promise = writeBuffer.mapAsync(GPUMapMode.READ)
      resources.stagingPromises[writeIndex] = promise
      resources.stagingHandlers[writeIndex] = false
    }

    const readPromise = resources.stagingPromises[readIndex]
    if (readPromise && !resources.stagingHandlers[readIndex]) {
      resources.stagingHandlers[readIndex] = true
      readPromise
        .then(() => {
          const mapped = resources.stagingBuffers[readIndex].getMappedRange()
          const data = new Uint32Array(mapped.slice(0))
          resources.stagingBuffers[readIndex].unmap()
          resources.stagingPromises[readIndex] = null
          resources.stagingHandlers[readIndex] = false
          asciiEl.textContent = decodeAscii(data, resources.gridWidth, resources.gridHeight)
        })
        .catch(() => {
          resources.stagingPromises[readIndex] = null
          resources.stagingHandlers[readIndex] = false
        })
    }

    frameIndex += 1
    requestAnimationFrame(renderFrame)
  }

  async function sampleFps(durationMs: number): Promise<number> {
    const start = performance.now()
    let frames = 0
    while (performance.now() - start < durationMs) {
      await new Promise((resolve) => requestAnimationFrame(resolve))
      frames += 1
    }
    return (frames * 1000) / durationMs
  }

  requestAnimationFrame(renderFrame)
}

function clampNumber(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value))
}

function createGlyphData(glyphQuality: number): GlyphData {
  const clampedQuality = clampNumber(glyphQuality, 4, MAX_GLYPH_QUALITY)
  const canvas = document.createElement('canvas')
  canvas.width = clampedQuality
  canvas.height = clampedQuality
  const ctx = canvas.getContext('2d')
  if (!ctx) {
    throw new Error('Canvas 2D context unavailable')
  }

  const patterns = new Float32Array(glyphs.length * clampedQuality * clampedQuality)
  const brightness = new Float32Array(glyphs.length)

  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  ctx.font = `${clampedQuality}px monospace`

  glyphs.forEach((glyph, index) => {
    ctx.clearRect(0, 0, clampedQuality, clampedQuality)
    ctx.fillStyle = 'black'
    ctx.fillRect(0, 0, clampedQuality, clampedQuality)
    ctx.fillStyle = 'white'
    ctx.fillText(glyph, clampedQuality / 2, clampedQuality / 2 + clampedQuality * 0.05)

    const image = ctx.getImageData(0, 0, clampedQuality, clampedQuality)
    let total = 0

    for (let y = 0; y < clampedQuality; y += 1) {
      for (let x = 0; x < clampedQuality; x += 1) {
        const offset = (y * clampedQuality + x) * 4
        const value = image.data[offset] / 255
        const idx = index * clampedQuality * clampedQuality + y * clampedQuality + x
        patterns[idx] = value
        total += value
      }
    }

    brightness[index] = total / (clampedQuality * clampedQuality)
  })

  return { glyphs, patterns, brightness, glyphQuality: clampedQuality }
}

function createResources(
  gpu: GpuContext,
  glyphData: GlyphData,
  cellSize: number,
  brightness: number
): RenderResources {
  const paramsBufferSize = 48
  const paramsArrayBuffer = new ArrayBuffer(paramsBufferSize)
  const paramsU32 = new Uint32Array(paramsArrayBuffer)
  const paramsF32 = new Float32Array(paramsArrayBuffer)

  const paramsBuffer = gpu.device.createBuffer({
    size: paramsBufferSize,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
  })

  const renderModule = gpu.device.createShaderModule({ code: renderShaderCode })
  const computeModule = gpu.device.createShaderModule({ code: computeShaderCode })

  const renderPipeline = gpu.device.createRenderPipeline({
    layout: 'auto',
    vertex: {
      module: renderModule,
      entryPoint: 'vsMain'
    },
    fragment: {
      module: renderModule,
      entryPoint: 'fsMain',
      targets: [{ format: 'rgba8unorm' }]
    },
    primitive: { topology: 'triangle-list' }
  })

  const computePipeline = gpu.device.createComputePipeline({
    layout: 'auto',
    compute: {
      module: computeModule,
      entryPoint: 'main'
    }
  })

  const renderBindGroup = gpu.device.createBindGroup({
    layout: renderPipeline.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: paramsBuffer } }]
  })

  const sourceSampler = gpu.device.createSampler({
    magFilter: 'linear',
    minFilter: 'linear'
  })

  const glyphPatternBuffer = createStorageBuffer(gpu, glyphData.patterns)
  const glyphBrightnessBuffer = createStorageBuffer(gpu, glyphData.brightness)

  const initialResources = createRenderTargets(
    gpu,
    renderPipeline,
    computePipeline,
    paramsBuffer,
    renderBindGroup,
    sourceSampler,
    glyphPatternBuffer,
    glyphBrightnessBuffer,
    glyphData,
    cellSize,
    brightness,
    paramsArrayBuffer,
    paramsU32,
    paramsF32
  )

  return initialResources
}

function createRenderTargets(
  gpu: GpuContext,
  renderPipeline: GPURenderPipeline,
  computePipeline: GPUComputePipeline,
  paramsBuffer: GPUBuffer,
  renderBindGroup: GPUBindGroup,
  sourceSampler: GPUSampler,
  glyphPatternBuffer: GPUBuffer,
  glyphBrightnessBuffer: GPUBuffer,
  glyphData: GlyphData,
  cellSize: number,
  brightness: number,
  paramsArrayBuffer: ArrayBuffer,
  paramsU32: Uint32Array,
  paramsF32: Float32Array
): RenderResources {
  const size = asciiEl.getBoundingClientRect()
  const renderWidth = Math.max(1, Math.floor(size.width))
  const renderHeight = Math.max(1, Math.floor(size.height))
  const gridWidth = Math.max(1, Math.floor(renderWidth / cellSize))
  const gridHeight = Math.max(1, Math.floor(renderHeight / cellSize))

  const sourceTexture = gpu.device.createTexture({
    size: { width: renderWidth, height: renderHeight },
    format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING
  })

  const sourceView = sourceTexture.createView()
  const outputBuffer = gpu.device.createBuffer({
    size: gridWidth * gridHeight * 4,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC
  })

  const stagingBuffers = Array.from({ length: STAGING_COUNT }, () =>
    gpu.device.createBuffer({
      size: gridWidth * gridHeight * 4,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ
    })
  )

  const computeBindGroup = gpu.device.createBindGroup({
    layout: computePipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: paramsBuffer } },
      { binding: 1, resource: sourceSampler },
      { binding: 2, resource: sourceView },
      { binding: 3, resource: { buffer: glyphPatternBuffer } },
      { binding: 4, resource: { buffer: glyphBrightnessBuffer } },
      { binding: 5, resource: { buffer: outputBuffer } }
    ]
  })

  const stagingPromises = Array.from({ length: STAGING_COUNT }, () => null)
  const stagingHandlers = Array.from({ length: STAGING_COUNT }, () => false)

  return {
    renderPipeline,
    computePipeline,
    paramsBuffer,
    paramsArrayBuffer,
    paramsU32,
    paramsF32,
    renderBindGroup,
    computeBindGroup,
    sourceTexture,
    sourceView,
    sourceSampler,
    outputBuffer,
    stagingBuffers,
    stagingPromises,
    stagingHandlers,
    glyphPatternBuffer,
    glyphBrightnessBuffer,
    gridWidth,
    gridHeight,
    renderWidth,
    renderHeight,
    glyphCount: glyphData.glyphs.length,
    glyphQuality: glyphData.glyphQuality,
    cellSize,
    brightness
  }
}

function updateRenderSize(
  gpu: GpuContext,
  resources: RenderResources,
  glyphData: GlyphData
): RenderResources {
  resources.sourceTexture.destroy()
  resources.outputBuffer.destroy()
  resources.stagingBuffers.forEach((buffer) => buffer.destroy())

  return createRenderTargets(
    gpu,
    resources.renderPipeline,
    resources.computePipeline,
    resources.paramsBuffer,
    resources.renderBindGroup,
    resources.sourceSampler,
    resources.glyphPatternBuffer,
    resources.glyphBrightnessBuffer,
    glyphData,
    resources.cellSize,
    resources.brightness,
    resources.paramsArrayBuffer,
    resources.paramsU32,
    resources.paramsF32
  )
}

function updateGlyphData(
  gpu: GpuContext,
  resources: RenderResources,
  glyphData: GlyphData
): RenderResources {
  resources.glyphPatternBuffer.destroy()
  resources.glyphBrightnessBuffer.destroy()

  const glyphPatternBuffer = createStorageBuffer(gpu, glyphData.patterns)
  const glyphBrightnessBuffer = createStorageBuffer(gpu, glyphData.brightness)

  return createRenderTargets(
    gpu,
    resources.renderPipeline,
    resources.computePipeline,
    resources.paramsBuffer,
    resources.renderBindGroup,
    resources.sourceSampler,
    glyphPatternBuffer,
    glyphBrightnessBuffer,
    glyphData,
    resources.cellSize,
    resources.brightness,
    resources.paramsArrayBuffer,
    resources.paramsU32,
    resources.paramsF32
  )
}

function createStorageBuffer(gpu: GpuContext, data: Float32Array): GPUBuffer {
  const buffer = gpu.device.createBuffer({
    size: data.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
  })
  gpu.queue.writeBuffer(buffer, 0, data.buffer, data.byteOffset, data.byteLength)
  return buffer
}

function updateParamsBuffer(
  gpu: GpuContext,
  resources: RenderResources,
  timeSeconds: number
): void {
  resources.paramsU32[0] = resources.renderWidth
  resources.paramsU32[1] = resources.renderHeight
  resources.paramsU32[2] = resources.gridWidth
  resources.paramsU32[3] = resources.gridHeight
  resources.paramsU32[4] = resources.cellSize
  resources.paramsU32[5] = resources.glyphQuality
  resources.paramsU32[6] = resources.glyphCount
  resources.paramsU32[7] = 0
  resources.paramsF32[8] = timeSeconds
  resources.paramsF32[9] = resources.brightness
  resources.paramsF32[10] = 0
  resources.paramsF32[11] = 0

  gpu.queue.writeBuffer(resources.paramsBuffer, 0, resources.paramsArrayBuffer)
}

function decodeAscii(data: Uint32Array, width: number, height: number): string {
  let output = ''
  const rowLength = width * height
  const length = Math.min(data.length, rowLength)

  for (let y = 0; y < height; y += 1) {
    const rowStart = y * width
    let line = ''
    for (let x = 0; x < width; x += 1) {
      const idx = rowStart + x
      if (idx >= length) {
        break
      }
      const glyphIndex = data[idx]
      line += glyphs[glyphIndex] ?? ' '
    }
    output += `${line}\n`
  }

  return output
}

init().catch((error) => {
  // eslint-disable-next-line no-console
  console.error(error)
  statusEl.textContent = error instanceof Error ? error.message : 'Unexpected error'
})
