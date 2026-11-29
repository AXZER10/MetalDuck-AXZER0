import CoreMedia
import Foundation
import Metal
import MetalKit
import QuartzCore
import simd

private struct PresentUniforms {
    var contentScale: SIMD2<Float>
    var texelSize: SIMD2<Float>
    var sharpness: Float
    var blendFactor: Float
    /// The part of the picture to show, as a share of it: origin and size.
    var uvOrigin: SIMD2<Float> = SIMD2<Float>(0, 0)
    var uvSize: SIMD2<Float> = SIMD2<Float>(1, 1)
}

struct RendererStats {
    var isRunning: Bool
    var frameGenerationEnabled: Bool
    var sourceFPS: Double
    var captureFPS: Double
    var presentFPS: Double
    var generatedFPS: Double
    var inputSize: CGSize
    var outputSize: CGSize
    var effectiveScale: Float
    /// What the neural stages did in the last second. Nil while none is on.
    var neural: NeuralStats? = nil
}

struct NeuralStats: Equatable {
    /// The stage that redraws each captured frame: "DLSS 5", "RTX VSR 2×", or both. Nil
    /// when only frame generation runs.
    var frameStage: String?
    /// Redrawn frames that came back per second, and the average time one took.
    var framesPerSecond: Double = 0
    var frameMilliseconds: Double = 0
    /// How far behind its capture a redrawn frame reaches the picture.
    var frameLagMilliseconds: Double = 0
    /// DLSS Frame Generation: on, the frames it built that were shown per second, and the
    /// average time one pair took.
    var generationOn = false
    var generatedShownPerSecond: Double = 0
    var pairMilliseconds: Double = 0
}

enum RendererCoordinatorError: LocalizedError {
    case shaderSourceMissing
    case shaderCompilationFailed(String)
    case functionLookupFailed
    case pipelineCreationFailed

    var errorDescription: String? {
        switch self {
        case .shaderSourceMissing:
            return "Present.metal was not found in the app's resources. Reinstall MetalDuck, or rebuild it with `swift build`."
        case .shaderCompilationFailed(let reason):
            return "The Metal shaders did not compile: \(reason)"
        case .functionLookupFailed:
            return "The Metal shaders are missing the present functions."
        case .pipelineCreationFailed:
            return "The Metal render pipeline could not be created."
        }
    }
}

final class RendererCoordinator: NSObject {
    let settingsStore: SettingsStore
    var onStatsUpdate: ((RendererStats) -> Void)?
    var onGeometryUpdate: ((CGRect) -> Void)?
    var onError: ((Error) -> Void)?
    /// Called on the main thread when a session draws its first captured frame.
    var onFirstFrame: (@MainActor @Sendable () -> Void)?
    /// What the neural stages are doing, for the status line. Called off the main thread.
    var onNeuralStatus: (@Sendable (String) -> Void)?

    private let context: MetalContext
    private let captureService: FrameCaptureService

    private var captureConfiguration: CaptureConfiguration
    private var activeCaptureTarget: CaptureTarget

    private let upscaler: MetalFXSpatialUpscaler
    private let frameGenerationEngine: MetalFXFrameGenerationEngine

    private weak var view: MTKView?


    private let statsLock = NSLock()
    /// Frames the source sent, before repeats are skipped and the rate cap is applied.
    private var sourceFrameCounter: Int = 0
    private var rawCaptureFrameCounter: Int = 0
    private var presentFrameCounter: Int = 0
    private var generatedFrameCounter: Int = 0
    private var fpsWindowStart: CFTimeInterval = CACurrentMediaTime()


    private var upscaledScratchTexture: MTLTexture?
    private var secondaryUpscaledScratchTexture: MTLTexture?
    private var currentFrameTexture: MTLTexture?

    /// A capture copied into a staging slot, kept so output can trail capture by a fixed delay.
    private struct BufferedFrame {
        let slot: Int
        let id: UInt64
        let time: CFTimeInterval
        let flowFrame: VisionFlowProvider.FlowFrame?
        /// First frame after a cut: nothing is built between it and the frame before.
        let newShot: Bool
        /// The capture's own key, which the neural stages report results against.
        let stamp: Double
        let stagedAt: CFTimeInterval
    }

    /// The in-between frames the DLSS Frame Generation network built for one pair.
    private struct GeneratedPair {
        let olderStamp: Double
        let newerStamp: Double
        let textures: [MTLTexture]
        /// Kept so the pool the pictures came from does not reuse them while they show.
        let buffers: [CVPixelBuffer]
    }

    private let neuralStage = NeuralStage()
    private var neuralPlan = NeuralPlan()
    /// What the plan was made from, so it is only made again when one of them changes.
    private var neuralPlanInputs: (RenderSettings, NeuralModels)?
    private var neuralPlanCheckedAt: CFTimeInterval = 0
    private var neuralTextureCache: CVMetalTextureCache?
    /// How far behind its capture a frame comes back from the neural stages, smoothed.
    private var neuralFrameLatency: Double = 0
    /// How long after a frame is staged its in-between frames arrive, smoothed.
    private var neuralGenerationLatency: Double = 0
    private var generatedPairs: [GeneratedPair] = []
    // Counted over the stats window, under the stats lock.
    private var neuralFrameCounter = 0
    private var neuralFrameTime: Double = 0
    private var neuralPairCounter = 0
    private var neuralPairTime: Double = 0
    private var neuralShownCounter = 0
    private var heldNeuralBuffers: [CVPixelBuffer] = []

    private static let stagingSlots = 5
    /// Longer gaps mean the source was idle; only the last stretch of them is interpolated.
    private static let maxInterpolationSpan: Double = 0.1
    private var stagedFrameTextures: [MTLTexture?] = Array(repeating: nil, count: stagingSlots)
    private var stagedFrameWriteIndex: Int = 0
    private var bufferedFrames: [BufferedFrame] = []
    private var nextFrameID: UInt64 = 0
    private var captureInterval: Double = 1.0 / 60.0
    private var recentCaptureIntervals: [Double] = []
    private var cadence = CadenceTracker()
    private var presentationDelay: Double = 0
    private var preferredScreenRate = 60
    /// When the frame being drawn will reach the screen.
    private var targetPresentTime: CFTimeInterval = 0

    /// Frames are drawn on a thread of their own, paced by a display link there. MTKView drew
    /// on the main thread and blocked there for a free drawable, about 8 of every 8.3 ms at
    /// 120 Hz, so any other main-thread work made the next frame miss its refresh.
    private let renderLock = NSLock()
    private var displayLink: CAMetalDisplayLink?
    private var firstFrameShown = false
    private var linkFrameRate = 0
    private var screenMaxFPS = 60
    private static let clearColor = MTLClearColor(red: 0.06, green: 0.07, blue: 0.08, alpha: 1.0)
    private var lastShownFrameID: UInt64?
    /// Frames whose pair with the frame before has been judged related or not, for the log.
    private var judgedPairs = Set<UInt64>()
    /// Frames whose pair with the frame before has had its difficulty logged.
    private var measuredPairs = Set<UInt64>()
    private var latestCaptureTime: CFTimeInterval = 0
    /// The source moment the frame being drawn depicts.
    private var presentedContentTime: CFTimeInterval = 0

    private var lastInputTexture: MTLTexture?
    private var lastOutputTexture: MTLTexture?
    private var lastEffectiveScale: Float = 1.0

    private var renderPipelineState: MTLRenderPipelineState
    private var linearSampler: MTLSamplerState
    private var nearestSampler: MTLSamplerState
    private var library: MTLLibrary

    private var running = false
    /// The part of the source's picture the overlay shows (`OverlayPlan.sourceCrop`).
    private var sourceCrop = OverlayPlan.wholePicture
    /// Dynamic resolution: the share of its usual size each side is captured at, when it
    /// last moved, and a running average of the GPU time one drawn frame takes.
    private var dynamicInputScale: Double = 1.0
    private var lastDynamicStepTime: CFTimeInterval = 0
    private var smoothedGPUFrameTime: Double = 0
    private var loggedMetalFXFailure = false

    @MainActor
    init(
        view: MTKView,
        context: MetalContext,
        captureService: FrameCaptureService,
        captureConfiguration: CaptureConfiguration,
        settingsStore: SettingsStore,
        initialTarget: CaptureTarget
    ) throws {
        self.context = context
        self.captureService = captureService
        self.captureConfiguration = captureConfiguration
        self.settingsStore = settingsStore
        self.activeCaptureTarget = initialTarget

        self.upscaler = MetalFXSpatialUpscaler(device: context.device)
        let (pipelineState, linearSampler, nearestSampler, lib) = try Self.buildPresentationResources(
            device: context.device,
            pixelFormat: .bgra8Unorm
        )
        self.frameGenerationEngine = MetalFXFrameGenerationEngine(device: context.device, commandQueue: context.commandQueue, library: lib)

        self.renderPipelineState = pipelineState
        self.linearSampler = linearSampler
        self.nearestSampler = nearestSampler
        self.library = lib

        self.view = view

        super.init()

        configure(view: view)
        installCaptureCallbacks()
        installNeuralCallbacks()
    }

    var isRunning: Bool {
        running
    }

    /// The overlay shows only this part of the source's picture: the source is partly
    /// off screen, or the overlay leaves a strip of it uncovered.
    func setSourceCrop(_ crop: CGRect) {
        renderLock.withLock { sourceCrop = crop }
    }

    var currentCaptureConfiguration: CaptureConfiguration {
        captureConfiguration
    }

    @MainActor
    func start() async throws {
        // Draw the clear colour while the stream spins up, as before.
        startDisplayLink()
        // The capture service keeps the last session's dynamic scale. Reset it before the
        // stream opens, or it opens small and is resized again a moment later.
        captureService.setDynamicInputScale(1.0)
        do {
            try await captureService.start()
        } catch {
            pauseDrawing()
            throw error
        }
        renderLock.withLock {
            running = true
            firstFrameShown = false
            resetFrameState()
            frameGenerationEngine.reset()
            dynamicInputScale = 1.0
            lastDynamicStepTime = CACurrentMediaTime()
        }
        statsLock.withLock { smoothedGPUFrameTime = 0 }
        let settings = settingsStore.snapshot()
        PipelineLog.shared.logSessionRunning(
            settings: settings,
            capture: captureConfiguration,
            target: activeCaptureTarget
        )
    }

    @MainActor
    func stop() async {
        await captureService.stop()
        renderLock.withLock { running = false }
        let settings = settingsStore.snapshot()
        PipelineLog.shared.flush(
            reason: "session stopped",
            settings: settings,
            configuredCaptureFPS: captureConfiguration.framesPerSecond,
            targetPresentFPS: preferredPresentationFPS(for: settings)
        )
        renderLock.withLock {
            resetFrameState()
            frameGenerationEngine.reset()
            neuralPlan = NeuralPlan()
            neuralPlanInputs = nil
        }
        neuralStage.stop()
        pauseDrawing()
    }

    /// The overlay is hidden whenever nothing runs, so its render loop stops too,
    /// instead of drawing the clear colour on the main thread at up to 120 fps.
    @MainActor
    private func pauseDrawing() {
        guard let link = displayLink, let layer = view?.layer as? CAMetalLayer else { return }
        displayLink = nil
        let parts = UncheckedBox((link, layer, context.commandQueue))
        RenderThread.shared.perform {
            let (link, layer, queue) = parts.value
            link.invalidate()
            // Leave a clear frame behind, so the next start does not flash the last picture.
            guard let drawable = layer.nextDrawable(),
                  let commandBuffer = queue.makeCommandBuffer() else { return }
            let pass = Self.renderPass(for: drawable)
            commandBuffer.makeRenderCommandEncoder(descriptor: pass)?.endEncoding()
            commandBuffer.present(drawable)
            commandBuffer.commit()
        }
    }

    @MainActor
    private func startDisplayLink() {
        guard displayLink == nil, let view, let layer = view.layer as? CAMetalLayer else { return }
        let screenFPS = view.window?.screen?.maximumFramesPerSecond ?? NSScreen.main?.maximumFramesPerSecond ?? 60
        renderLock.withLock {
            screenMaxFPS = screenFPS
            linkFrameRate = 0
        }
        updateDrawableSize()
        // CAMetalDisplayLink hands each callback a drawable and the exact time it will be on
        // screen, about 41 ms ahead here whatever latency it is asked for. A plain display
        // link with nextDrawable() got frames out 8 to 17 ms sooner, but blocked on the
        // drawable, let 4 to 17 frames a second slip, and timed motion 5 to 10 times worse.
        let link = CAMetalDisplayLink(metalLayer: layer)
        link.delegate = self
        link.preferredFrameLatency = 1
        Self.apply(frameRate: preferredPresentationFPS(for: settingsStore.snapshot()), to: link)
        displayLink = link
        let box = UncheckedBox(link)
        RenderThread.shared.perform {
            box.value.add(to: .current, forMode: .default)
        }
    }

    private static func apply(frameRate: Int, to link: CAMetalDisplayLink) {
        let rate = Float(max(frameRate, 1))
        link.preferredFrameRateRange = CAFrameRateRange(minimum: min(rate, 30), maximum: rate, preferred: rate)
    }

    private static func renderPass(for drawable: CAMetalDrawable) -> MTLRenderPassDescriptor {
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = drawable.texture
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].clearColor = clearColor
        pass.colorAttachments[0].storeAction = .store
        return pass
    }

    @MainActor
    func reconfigureCapture(target: CaptureTarget) async throws {
        activeCaptureTarget = target
        try await captureService.reconfigure(target: target)
    }

    @MainActor
    func reconfigureCapture(configuration: CaptureConfiguration) async throws {
        renderLock.withLock { captureConfiguration = configuration }
        try await captureService.reconfigure(configuration: configuration)
    }

    @MainActor
    private func configure(view: MTKView) {
        view.device = context.device
        view.colorPixelFormat = .bgra8Unorm
        view.clearColor = Self.clearColor
        view.framebufferOnly = false
        // The view only hosts the Metal layer and keeps its drawable sized to the window.
        // Frames come from the display link (`startDisplayLink`), never from MTKView itself.
        view.enableSetNeedsDisplay = false
        view.isPaused = true
        // MTKView only resizes its drawable while it draws itself. Paused, the drawable stayed
        // at its first size (2560x1600) and the layer stretched it to the window.
        view.autoResizeDrawable = false
        view.postsFrameChangedNotifications = true
        NotificationCenter.default.addObserver(
            self, selector: #selector(viewGeometryChanged(_:)),
            name: NSView.frameDidChangeNotification, object: view
        )
        NotificationCenter.default.addObserver(
            self, selector: #selector(viewGeometryChanged(_:)),
            name: NSWindow.didChangeBackingPropertiesNotification, object: nil
        )
        updateDrawableSize()
    }

    @MainActor @objc
    private func viewGeometryChanged(_ notification: Notification) {
        if let window = notification.object as? NSWindow, window !== view?.window {
            return
        }
        updateDrawableSize()
    }

    /// One drawable pixel per screen pixel of the overlay. Changed under the render lock, so a
    /// frame is never drawn halfway through a resize.
    @MainActor
    private func updateDrawableSize() {
        guard let view else { return }
        let backing = view.convertToBacking(view.bounds).size
        let size = CGSize(width: max(1, backing.width.rounded()), height: max(1, backing.height.rounded()))
        // Set on the layer itself: MTKView passes its own `drawableSize` on only when it draws.
        guard let layer = view.layer as? CAMetalLayer, layer.drawableSize != size else { return }
        renderLock.withLock { layer.drawableSize = size }
        if running {
            PipelineLog.shared.event("output", "drawable \(Int(size.width))x\(Int(size.height)), one pixel per screen pixel")
        }
    }

    private func installCaptureCallbacks() {
        captureService.onFrame = { [weak self] frame in
            guard let self else { return }

            let arrival = CACurrentMediaTime()
            self.statsLock.lock()
            self.rawCaptureFrameCounter += 1
            self.statsLock.unlock()

            self.onGeometryUpdate?(frame.targetRect)
            self.ingest(frame: frame, arrival: arrival)
        }

        captureService.onSourceFrame = { [weak self] in
            guard let self else { return }
            self.statsLock.lock()
            self.sourceFrameCounter += 1
            self.statsLock.unlock()
        }

        captureService.onError = { [weak self] error in
            PipelineLog.shared.event("capture", "stream stopped with error: \(error.localizedDescription)")
            if let self {
                let settings = self.settingsStore.snapshot()
                PipelineLog.shared.flush(
                    reason: "capture error",
                    settings: settings,
                    configuredCaptureFPS: self.captureConfiguration.framesPerSecond,
                    targetPresentFPS: self.preferredPresentationFPS(for: settings)
                )
            }
            if let self {
                self.renderLock.withLock { self.running = false }
            }
            self?.onError?(error)
        }
    }

    /// Stages a captured frame as soon as it arrives, on the capture queue. Its optical flow
    /// then starts up to a refresh sooner than when frames waited for the next draw, and
    /// output can trail capture by that much less.
    ///
    /// With DLSS 5 or RTX VSR on, the frame goes to the neural stages instead, and the
    /// picture they make of it is staged when it comes back.
    private func ingest(frame: CapturedFrame, arrival: CFTimeInterval) {
        renderLock.lock()
        defer { renderLock.unlock() }
        guard running else { return }
        let settings = settingsStore.snapshot()
        updateNeuralPlan(settings: settings)
        if !neuralPlan.isIdle, let pixelBuffer = frame.pixelBuffer {
            let taken = neuralStage.submit(
                pixelBuffer: pixelBuffer,
                source: NeuralSource(stamp: frame.stamp, startsNewShot: frame.startsNewShot, arrival: arrival)
            )
            if taken, neuralPlan.replacesFrames {
                return
            }
        }
        stage(frame: frame, arrival: arrival, settings: settings)
    }

    private func stage(frame: CapturedFrame, arrival: CFTimeInterval, settings: RenderSettings) {
        guard let commandBuffer = context.commandQueue.makeCommandBuffer() else { return }
        if stageCurrentFrameTexture(
            commandBuffer: commandBuffer,
            frame: frame,
            arrival: arrival,
            frameGenerationEnabled: settings.frameGenerationEnabled
        ) != nil {
            lastInputTexture = frame.texture
        }
        commandBuffer.commit()
    }

    /// Works out what the neural stages should run, when the settings or the model files
    /// change. Called with the render lock held.
    private func updateNeuralPlan(settings: RenderSettings) {
        // Looking the files up touches the disk, so only when the settings changed or a
        // second has passed (a model may have been prepared or chosen meanwhile).
        let now = CACurrentMediaTime()
        if let inputs = neuralPlanInputs, inputs.0 == settings, now - neuralPlanCheckedAt < 1 {
            return
        }
        neuralPlanCheckedAt = now
        let models = settingsStore.neuralModels
        neuralPlanInputs = (settings, models)
        let plan = NeuralPlan.make(settings: settings, models: models)
        guard plan != neuralPlan else { return }
        let wasReplacing = neuralPlan.replacesFrames
        neuralPlan = plan
        generatedPairs.removeAll()
        neuralGenerationLatency = 0
        if wasReplacing != plan.replacesFrames {
            // Frames now arrive on a different schedule; start the ring again.
            neuralFrameLatency = 0
            bufferedFrames.removeAll()
            presentationDelay = 0
        }
        neuralStage.apply(plan)
        PipelineLog.shared.event("neural", "plan: \(plan.summary)\(plan.missing.isEmpty ? "" : " (\(plan.missing.joined(separator: "; ")))")")
        if let problem = plan.missing.first {
            onNeuralStatus?("\(problem). Choose it in Settings.")
        } else if !plan.isIdle {
            onNeuralStatus?("Loading \(plan.summary)…")
        }
    }

    private func installNeuralCallbacks() {
        neuralStage.onFrame = { [weak self] buffer, source, milliseconds, flow in
            guard let self else { return }
            self.renderLock.lock()
            defer { self.renderLock.unlock() }
            guard self.running, self.neuralPlan.replacesFrames,
                  let (texture, backing) = self.wrapNeuralBuffer(buffer) else { return }
            let latency = max(CACurrentMediaTime() - source.arrival, 0)
            self.neuralFrameLatency = self.neuralFrameLatency == 0
                ? latency
                : self.neuralFrameLatency * 0.9 + latency * 0.1
            PipelineLog.shared.noteTiming("neural frame", milliseconds: milliseconds)
            self.statsLock.withLock {
                self.neuralFrameCounter += 1
                self.neuralFrameTime += milliseconds
            }
            PipelineLog.shared.noteTiming("neural frame behind capture", milliseconds: latency * 1000)
            self.heldNeuralBuffers.append(buffer)
            if self.heldNeuralBuffers.count > 3 {
                self.heldNeuralBuffers.removeFirst(self.heldNeuralBuffers.count - 3)
            }
            let frame = CapturedFrame(
                texture: texture,
                timestamp: CMTime(seconds: source.stamp, preferredTimescale: 1_000_000_000),
                contentRect: CGRect(x: 0, y: 0, width: texture.width, height: texture.height),
                targetRect: .zero,
                backingTexture: backing,
                startsNewShot: source.startsNewShot,
                sourceStamp: source.stamp,
                sourceArrival: source.arrival,
                neuralFlow: flow
            )
            self.stage(frame: frame, arrival: source.arrival, settings: self.settingsStore.snapshot())
        }

        neuralStage.onGenerated = { [weak self] buffers, olderStamp, newerStamp, milliseconds in
            guard let self else { return }
            self.renderLock.lock()
            defer { self.renderLock.unlock() }
            guard self.running, self.neuralPlan.generatesFrames else { return }
            let textures = buffers.compactMap { self.wrapNeuralBuffer($0)?.0 }
            guard textures.count == buffers.count, !textures.isEmpty else { return }
            self.generatedPairs.append(GeneratedPair(
                olderStamp: olderStamp, newerStamp: newerStamp, textures: textures, buffers: buffers
            ))
            if self.generatedPairs.count > Self.stagingSlots {
                self.generatedPairs.removeFirst(self.generatedPairs.count - Self.stagingSlots)
            }
            PipelineLog.shared.noteTiming("neural in-betweens", milliseconds: milliseconds)
            self.statsLock.withLock {
                self.neuralPairCounter += 1
                self.neuralPairTime += milliseconds
            }
            if let staged = self.bufferedFrames.last(where: { $0.stamp == newerStamp }) {
                let latency = max(CACurrentMediaTime() - staged.stagedAt, 0)
                self.neuralGenerationLatency = self.neuralGenerationLatency == 0
                    ? latency
                    : self.neuralGenerationLatency * 0.9 + latency * 0.1
                PipelineLog.shared.noteTiming("neural in-betweens after frame", milliseconds: latency * 1000)
            }
        }

        neuralStage.onStatus = { [weak self] message, failed in
            PipelineLog.shared.event("neural", failed ? "stopped: \(message)" : message)
            self?.onNeuralStatus?(failed ? "Neural stages stopped: \(message)" : message)
        }
    }

    /// A picture from the neural stages as a texture. Called with the render lock held.
    private func wrapNeuralBuffer(_ buffer: CVPixelBuffer) -> (MTLTexture, CVMetalTexture)? {
        if neuralTextureCache == nil {
            CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, context.device, nil, &neuralTextureCache)
        }
        guard let cache = neuralTextureCache else { return nil }
        var wrapped: CVMetalTexture?
        let status = CVMetalTextureCacheCreateTextureFromImage(
            kCFAllocatorDefault, cache, buffer, nil, .bgra8Unorm,
            CVPixelBufferGetWidth(buffer), CVPixelBufferGetHeight(buffer), 0, &wrapped
        )
        guard status == kCVReturnSuccess, let wrapped, let texture = CVMetalTextureGetTexture(wrapped) else {
            return nil
        }
        return (texture, wrapped)
    }

    /// The network's frame for the moment `t` between two staged frames, when it has one.
    /// It builds frames at fixed steps (halves, thirds or quarters), so the nearest is used.
    private func neuralGeneratedTexture(
        older: BufferedFrame,
        newer: BufferedFrame,
        t: Float,
        matching reference: MTLTexture
    ) -> MTLTexture? {
        guard let pair = generatedPairs.last(where: { $0.olderStamp == older.stamp && $0.newerStamp == newer.stamp }) else {
            return nil
        }
        let steps = pair.textures.count + 1
        let index = min(max(Int((t * Float(steps)).rounded()), 1), steps - 1) - 1
        let texture = pair.textures[index]
        guard texture.width == reference.width, texture.height == reference.height else { return nil }
        return texture
    }

    private func resetFrameState() {
        upscaledScratchTexture = nil
        secondaryUpscaledScratchTexture = nil
        stagedFrameTextures = Array(repeating: nil, count: Self.stagingSlots)
        stagedFrameWriteIndex = 0
        bufferedFrames.removeAll()
        captureInterval = 1.0 / Double(max(captureConfiguration.framesPerSecond, 1))
        recentCaptureIntervals.removeAll()
        cadence.reset()
        presentationDelay = 0
        lastShownFrameID = nil
        currentFrameTexture = nil
        generatedPairs.removeAll()
        heldNeuralBuffers.removeAll()
        neuralFrameLatency = 0
        neuralGenerationLatency = 0
        neuralStage.reset()
        lastInputTexture = nil
        lastOutputTexture = nil
        lastEffectiveScale = 1.0

        statsLock.lock()
        sourceFrameCounter = 0
        rawCaptureFrameCounter = 0
        presentFrameCounter = 0
        generatedFrameCounter = 0
        fpsWindowStart = CACurrentMediaTime()
        statsLock.unlock()
    }

    private static func buildPresentationResources(
        device: MTLDevice,
        pixelFormat: MTLPixelFormat
    ) throws -> (MTLRenderPipelineState, MTLSamplerState, MTLSamplerState, MTLLibrary) {
        let source = try loadPresentShaderSource()

        let library: MTLLibrary
        do {
            library = try device.makeLibrary(source: source, options: nil)
        } catch {
            throw RendererCoordinatorError.shaderCompilationFailed(error.localizedDescription)
        }

        guard let vertexFunction = library.makeFunction(name: "vertexFullscreen"),
              let fragmentFunction = library.makeFunction(name: "fragmentPresent") else {
            throw RendererCoordinatorError.functionLookupFailed
        }

        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = vertexFunction
        descriptor.fragmentFunction = fragmentFunction
        descriptor.colorAttachments[0].pixelFormat = pixelFormat

        let pipelineState: MTLRenderPipelineState
        do {
            pipelineState = try device.makeRenderPipelineState(descriptor: descriptor)
        } catch {
            throw RendererCoordinatorError.pipelineCreationFailed
        }

        let linearSamplerDescriptor = MTLSamplerDescriptor()
        linearSamplerDescriptor.minFilter = .linear
        linearSamplerDescriptor.magFilter = .linear
        linearSamplerDescriptor.mipFilter = .notMipmapped
        linearSamplerDescriptor.sAddressMode = .clampToEdge
        linearSamplerDescriptor.tAddressMode = .clampToEdge

        let nearestSamplerDescriptor = MTLSamplerDescriptor()
        nearestSamplerDescriptor.minFilter = .nearest
        nearestSamplerDescriptor.magFilter = .nearest
        nearestSamplerDescriptor.mipFilter = .notMipmapped
        nearestSamplerDescriptor.sAddressMode = .clampToEdge
        nearestSamplerDescriptor.tAddressMode = .clampToEdge

        guard let linearSampler = device.makeSamplerState(descriptor: linearSamplerDescriptor),
              let nearestSampler = device.makeSamplerState(descriptor: nearestSamplerDescriptor) else {
            throw RendererCoordinatorError.pipelineCreationFailed
        }

        return (pipelineState, linearSampler, nearestSampler, library)
    }

    /// Reads `Present.metal`, which is bundled as source and compiled at launch (see
    /// Package.swift). `.copy("Rendering/Shaders")` puts it in a `Shaders` folder in the
    /// resource bundle; the other places are tried in case the layout differs.
    static func loadPresentShaderSource() throws -> String {
        let resourceLocations: [(name: String, subdirectory: String?)] = [
            ("Present", "Rendering/Shaders"),
            ("Present", "Shaders"),
            ("Present", nil)
        ]

        if let bundle = Bundle.safeModule {
            for location in resourceLocations {
                if let url = bundle.url(
                    forResource: location.name,
                    withExtension: "metal",
                    subdirectory: location.subdirectory
                ),
                   let source = try? String(contentsOf: url, encoding: .utf8) {
                    return source
                }
            }
        }

        // No fallback: a cut-down shader would start the app with frame generation broken.
        throw RendererCoordinatorError.shaderSourceMissing
    }

    private func ensureReusableTexture(
        texture: inout MTLTexture?,
        width: Int,
        height: Int,
        pixelFormat: MTLPixelFormat
    ) -> MTLTexture? {
        if let texture,
           texture.width == width,
           texture.height == height,
           texture.pixelFormat == pixelFormat {
            return texture
        }

        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: pixelFormat,
            width: width,
            height: height,
            mipmapped: false
        )
        descriptor.usage = [.shaderRead, .shaderWrite, .renderTarget]
        descriptor.storageMode = .private

        texture = context.device.makeTexture(descriptor: descriptor)
        return texture
    }

    private func encodeTextureCopy(
        commandBuffer: MTLCommandBuffer,
        from sourceTexture: MTLTexture,
        to destinationTexture: MTLTexture
    ) {
        guard let blit = commandBuffer.makeBlitCommandEncoder() else {
            return
        }

        blit.copy(
            from: sourceTexture,
            sourceSlice: 0,
            sourceLevel: 0,
            sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
            sourceSize: MTLSize(width: sourceTexture.width, height: sourceTexture.height, depth: 1),
            to: destinationTexture,
            destinationSlice: 0,
            destinationLevel: 0,
            destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0)
        )

        blit.endEncoding()
    }

    private func encodeNativeResample(
        commandBuffer: MTLCommandBuffer,
        sourceTexture: MTLTexture,
        destinationTexture: MTLTexture,
        samplingMode: SamplingMode
    ) {
        let renderPass = MTLRenderPassDescriptor()
        renderPass.colorAttachments[0].texture = destinationTexture
        renderPass.colorAttachments[0].loadAction = .dontCare
        renderPass.colorAttachments[0].storeAction = .store

        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: renderPass) else {
            return
        }

        encoder.setRenderPipelineState(renderPipelineState)

        var uniforms = PresentUniforms(
            contentScale: SIMD2<Float>(1.0, 1.0),
            texelSize: SIMD2<Float>(
                1.0 / Float(max(1, sourceTexture.width)),
                1.0 / Float(max(1, sourceTexture.height))
            ),
            sharpness: 0.0,
            blendFactor: 0.0
        )

        encoder.setVertexBytes(&uniforms, length: MemoryLayout<PresentUniforms>.stride, index: 0)
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<PresentUniforms>.stride, index: 0)
        encoder.setFragmentTexture(sourceTexture, index: 0)
        encoder.setFragmentTexture(sourceTexture, index: 1)

        let sampler = samplingMode == .nearest ? nearestSampler : linearSampler
        encoder.setFragmentSamplerState(sampler, index: 0)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        encoder.endEncoding()
    }

    private func stageCurrentFrameTexture(
        commandBuffer: MTLCommandBuffer,
        frame: CapturedFrame,
        arrival: CFTimeInterval,
        frameGenerationEnabled: Bool
    ) -> MTLTexture? {
        let sourceTexture = frame.texture
        latestCaptureTime = captureTime(for: frame.timestamp, arrival: arrival)
        if !frameGenerationEnabled {
            currentFrameTexture = sourceTexture
            bufferedFrames.removeAll()
            return sourceTexture
        }

        let slot = stagedFrameWriteIndex
        bufferedFrames.removeAll { $0.slot == slot }
        if let newest = bufferedFrames.last,
           let newestTexture = stagedFrameTextures[newest.slot],
           newestTexture.width != sourceTexture.width ||
           newestTexture.height != sourceTexture.height ||
           newestTexture.pixelFormat != sourceTexture.pixelFormat {
            bufferedFrames.removeAll()
        }

        guard let writeTexture = ensureStagedTexture(
            index: slot,
            width: sourceTexture.width,
            height: sourceTexture.height,
            pixelFormat: sourceTexture.pixelFormat
        ) else {
            return nil
        }

        encodeTextureCopy(
            commandBuffer: commandBuffer,
            from: sourceTexture,
            to: writeTexture
        )

        var time = cadence.time(for: latestCaptureTime)
        PipelineLog.shared.noteTiming(
            cadence.isLocked ? "frame moved to beat" : "frame off beat",
            milliseconds: (latestCaptureTime - time) * 1000
        )
        PipelineLog.shared.noteTiming("picture behind source", milliseconds: presentationDelay * 1000)
        PipelineLog.shared.noteTiming("flow ready after frame", milliseconds: frameGenerationEngine.flowReadyLatency * 1000)
        if let newest = bufferedFrames.last {
            time = max(time, newest.time + 0.001)
            let delta = time - newest.time
            if delta < Self.maxInterpolationSpan * 2.5 {
                recentCaptureIntervals.append(delta)
                if recentCaptureIntervals.count > 24 {
                    recentCaptureIntervals.removeFirst(recentCaptureIntervals.count - 24)
                }
                // A high percentile, so the next capture has nearly always arrived by the
                // time output reaches it, even when the source cadence wobbles.
                let sorted = recentCaptureIntervals.sorted()
                let upper = sorted[min(sorted.count - 1, Int(Double(sorted.count) * 0.85))]
                captureInterval = min(max(upper, 1.0 / 240.0), Self.maxInterpolationSpan)
            }
        }

        nextFrameID &+= 1
        let flowFrame = frameGenerationEngine.prepareFlowFrame(
            from: writeTexture,
            id: nextFrameID,
            time: time,
            // A frame the neural stages redrew reaches here that much after its capture.
            availableAt: time + (frame.sourceArrival.map { max(CACurrentMediaTime() - $0, 0) } ?? 0),
            commandBuffer: commandBuffer
        )
        if frame.startsNewShot {
            PipelineLog.shared.noteTiming("cuts between shots", milliseconds: 0)
        } else if let flowFrame, let previousFrame = bufferedFrames.last, let previousFlowFrame = previousFrame.flowFrame {
            // Flow the neural stages already computed for this very pair is used as it is.
            let shared = frame.neuralFlow.map { flow in
                flow.olderStamp == previousFrame.stamp
                    && frameGenerationEngine.adoptFlow(flow, previous: previousFlowFrame, next: flowFrame, after: commandBuffer)
            } ?? false
            if !shared {
                frameGenerationEngine.requestFlow(previous: previousFlowFrame, next: flowFrame, after: commandBuffer)
            }
        }

        bufferedFrames.append(BufferedFrame(
            slot: slot,
            id: nextFrameID,
            time: time,
            flowFrame: flowFrame,
            newShot: frame.startsNewShot,
            stamp: frame.stamp,
            stagedAt: CACurrentMediaTime()
        ))
        if bufferedFrames.count > Self.stagingSlots {
            bufferedFrames.removeFirst(bufferedFrames.count - Self.stagingSlots)
        }
        stagedFrameWriteIndex = (slot + 1) % Self.stagingSlots
        currentFrameTexture = writeTexture
        return writeTexture
    }

    /// Capture time on the host clock. ScreenCaptureKit stamps frames with it; anything else
    /// that looks off falls back to when the frame reached us.
    private func captureTime(for timestamp: CMTime, arrival: CFTimeInterval) -> CFTimeInterval {
        let seconds = CMTimeGetSeconds(timestamp)
        if seconds.isFinite, abs(arrival - seconds) < 0.25 {
            return seconds
        }
        return arrival
    }

    private func ensureStagedTexture(
        index: Int,
        width: Int,
        height: Int,
        pixelFormat: MTLPixelFormat
    ) -> MTLTexture? {
        if let texture = stagedFrameTextures[index],
           texture.width == width,
           texture.height == height,
           texture.pixelFormat == pixelFormat {
            return texture
        }

        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: pixelFormat,
            width: width,
            height: height,
            mipmapped: false
        )
        descriptor.usage = [.shaderRead, .shaderWrite, .renderTarget]
        descriptor.storageMode = .private

        let texture = context.device.makeTexture(descriptor: descriptor)
        stagedFrameTextures[index] = texture
        return texture
    }

    /// Dynamic resolution. Frame generation works at capture size, so that is what gives
    /// GPU time back: when a drawn frame takes most of its slot, capture each side 10%
    /// smaller; when it takes under half, 10% larger. One step a second at most, because
    /// each step resizes the stream and empties the frame ring.
    private func updateDynamicResolution(settings: RenderSettings, targetFPS: Int) {
        guard settings.dynamicResolutionActive else {
            if dynamicInputScale != 1.0 {
                dynamicInputScale = 1.0
                captureService.setDynamicInputScale(1.0)
            }
            return
        }
        let now = CACurrentMediaTime()
        guard now - lastDynamicStepTime >= 1.0 else { return }
        lastDynamicStepTime = now

        let gpuTime = statsLock.withLock { smoothedGPUFrameTime }
        guard gpuTime > 0 else { return }
        let slot = 1.0 / Double(max(targetFPS, 1))
        let low = Double(min(settings.dynamicScaleMinimum, settings.dynamicScaleMaximum))
        let high = Double(max(settings.dynamicScaleMinimum, settings.dynamicScaleMaximum))

        var scale = dynamicInputScale
        if gpuTime > slot * 0.8 {
            scale -= 0.1
        } else if gpuTime < slot * 0.45 {
            scale += 0.1
        }
        scale = min(max(scale, low), min(high, 1.0))
        guard abs(scale - dynamicInputScale) > 0.001 else { return }
        dynamicInputScale = scale
        PipelineLog.shared.event("upscale", String(
            format: "dynamic resolution: GPU %.1f ms of a %.1f ms slot, capture now at %d%% per side",
            gpuTime * 1000, slot * 1000, Int((scale * 100).rounded())
        ))
        captureService.setDynamicInputScale(scale)
    }

    private func preferredPresentationFPS(for settings: RenderSettings) -> Int {
        let userTarget = max(settings.targetPresentationFPS, 1)
        let configuredCaptureFPS = max(captureConfiguration.framesPerSecond, 1)

        guard settings.frameGenerationEnabled else {
            return userTarget
        }

        let multiplier: Int
        switch settings.frameGenerationMode {
        case .x2: multiplier = 2
        case .x3: multiplier = 3
        case .x4: multiplier = 4
        }
        
        let fgCeiling = configuredCaptureFPS * multiplier
        return min(userTarget, fgCeiling)
    }

    /// Scales `inputTexture` to `target`. MetalFX only scales up, so a smaller target, or
    /// one that is smaller on one side, takes the plain resample.
    private func upscaleIfNeeded(
        commandBuffer: MTLCommandBuffer,
        inputTexture: MTLTexture,
        scratchBuffer: inout MTLTexture?,
        settings: RenderSettings,
        target: PixelSize
    ) -> (texture: MTLTexture, algorithm: String, fellBack: Bool) {
        let input = PixelSize(width: inputTexture.width, height: inputTexture.height)
        if target == input {
            return (inputTexture, "identity", false)
        }
        guard let outputTexture = ensureReusableTexture(
            texture: &scratchBuffer,
            width: target.width,
            height: target.height,
            pixelFormat: inputTexture.pixelFormat
        ) else {
            return (inputTexture, "identity", true)
        }

        // RTX VSR has already doubled the picture; MetalFX covers the scale that is left.
        if settings.upscalingAlgorithm != .nativeLinear, ScalePlan.canUpscale(from: input, to: target) {
            do {
                try upscaler.encode(
                    commandBuffer: commandBuffer,
                    inputTexture: inputTexture,
                    outputTexture: outputTexture
                )
                return (outputTexture, UpscalingAlgorithm.metalFXSpatial.rawValue, false)
            } catch {
                if !loggedMetalFXFailure {
                    loggedMetalFXFailure = true
                    PipelineLog.shared.event("upscale", "MetalFX failed, using the plain resample: \(error.localizedDescription)")
                }
                encodeNativeResample(
                    commandBuffer: commandBuffer,
                    sourceTexture: inputTexture,
                    destinationTexture: outputTexture,
                    samplingMode: .linear
                )
                return (outputTexture, UpscalingAlgorithm.nativeLinear.rawValue, true)
            }
        }

        encodeNativeResample(
            commandBuffer: commandBuffer,
            sourceTexture: inputTexture,
            destinationTexture: outputTexture,
            // Shrinking with nearest sampling drops rows and columns outright.
            samplingMode: settings.upscalingAlgorithm == .nativeLinear ? settings.samplingMode : .linear
        )
        return (outputTexture, UpscalingAlgorithm.nativeLinear.rawValue, false)
    }

    private func resolvePresentationTextures(
        commandBuffer: MTLCommandBuffer,
        settings: RenderSettings
    ) -> (primary: MTLTexture, secondary: MTLTexture, blendFactor: Float, isGenerated: Bool)? {
        guard let currentTexture = currentFrameTexture else { return nil }
        presentedContentTime = latestCaptureTime

        guard settings.frameGenerationEnabled, bufferedFrames.count >= 2 else {
            PipelineLog.shared.notePresent(.passthrough)
            return (currentTexture, currentTexture, 0.0, false)
        }

        // Output trails capture by one interval plus the time flow takes, so the pair around
        // the displayed moment is already captured and usually already has its own flow.
        // The ring only reaches a few captures back, which caps the delay.
        let flowLatency = min(max(frameGenerationEngine.flowReadyLatency, 0), 0.05)
        // The frame is timed for when it reaches the screen, which is this far from now.
        // Those captures do not exist yet, so the delay also covers the lead.
        let lead = min(max(targetPresentTime - CACurrentMediaTime(), 0), 0.1)
        // The network's in-between frames take longer than flow; wait for whichever is used.
        let generationLatency = neuralPlan.generatesFrames ? min(neuralGenerationLatency, 0.12) : 0
        // Frames the neural stages redraw reach the ring this much after their capture.
        let neuralLag = neuralPlan.replacesFrames ? min(neuralFrameLatency, 0.25) : 0
        let targetDelay = min(captureInterval + max(flowLatency, generationLatency) + 0.004, captureInterval * Double(Self.stagingSlots - 2)) + lead + neuralLag
        // Any change in delay shows up as a change in speed, so it only drifts: up by at most
        // 3% of real time when frames are coming in late, down by 1% when there is room. A
        // jump, which the old rule made whenever the target moved 30 ms, is a visible skip.
        if presentationDelay == 0 || abs(targetDelay - presentationDelay) > 0.15 {
            presentationDelay = targetDelay
        } else {
            presentationDelay += min(max(targetDelay - presentationDelay, -0.0001), 0.00025)
        }
        let displayTime = targetPresentTime - presentationDelay

        guard let index = bufferedFrames.lastIndex(where: { $0.time <= displayTime }),
              index < bufferedFrames.count - 1 else {
            let shown = displayTime < bufferedFrames[0].time ? bufferedFrames[0] : bufferedFrames[bufferedFrames.count - 1]
            presentedContentTime = shown.time
            return presentCapturedFrame(shown) ?? (currentTexture, currentTexture, 0.0, false)
        }

        let older = bufferedFrames[index]
        let newer = bufferedFrames[index + 1]
        guard let olderTexture = stagedFrameTextures[older.slot],
              let newerTexture = stagedFrameTextures[newer.slot] else {
            PipelineLog.shared.notePresent(.passthrough)
            return (currentTexture, currentTexture, 0.0, false)
        }

        // A cut, or two frames the motion search could not relate at all (a flash, a jump, a
        // cut the brightness check missed): hold the old picture until the new one's moment,
        // as the video itself does. Building frames between them only warps two unrelated
        // pictures into each other.
        if startsNewShot(older, newer) {
            presentedContentTime = older.time
            return presentCapturedFrame(older) ?? (olderTexture, olderTexture, 0.0, false)
        }

        presentedContentTime = displayTime
        let start = max(older.time, newer.time - Self.maxInterpolationSpan)
        let t = Float(min(max((displayTime - start) / max(newer.time - start, 0.001), 0), 1))
        if t <= 0.02 {
            return presentCapturedFrame(older) ?? (olderTexture, olderTexture, 0.0, false)
        }
        if t >= 0.98 {
            return presentCapturedFrame(newer) ?? (newerTexture, newerTexture, 0.0, false)
        }
        lastShownFrameID = nil

        if neuralPlan.generatesFrames,
           let generated = neuralGeneratedTexture(older: older, newer: newer, t: t, matching: olderTexture) {
            PipelineLog.shared.notePresent(.neural(t: t))
            statsLock.withLock { neuralShownCounter += 1 }
            return (generated, generated, 0.0, true)
        }

        switch frameGenerationEngine.attemptInterpolation(
            commandBuffer: commandBuffer,
            previous: GenerationFrame(texture: olderTexture, id: older.id),
            next: GenerationFrame(texture: newerTexture, id: newer.id),
            t: t,
            shotStartID: shotStart(atOrBefore: older.id),
            artifactGuard: settings.artifactGuard
        ) {
        case .produced(let interpolated, let flowWidth, let flowHeight, let flowFrameID, let latestCaptureID):
            noteDifficulty(olderID: older.id, newerID: newer.id, artifactGuard: settings.artifactGuard)
            PipelineLog.shared.notePresent(.flow(
                t: t,
                flowWidth: flowWidth,
                flowHeight: flowHeight,
                flowFrameID: flowFrameID,
                latestCaptureID: latestCaptureID
            ))
            return (interpolated, interpolated, 0.0, true)
        case .failed(let reason):
            PipelineLog.shared.notePresent(.blend(t: t, reason: reason))
            return (olderTexture, newerTexture, t, true)
        }
    }

    /// Logs once per pair how much of it no motion fits, and how far the artifact guard drew
    /// its in-betweens toward the real frames (the shader applies the same curve).
    private func noteDifficulty(olderID: UInt64, newerID: UInt64, artifactGuard: ArtifactGuard) {
        guard !measuredPairs.contains(newerID),
              let share = frameGenerationEngine.pairDifficulty(previousID: olderID, nextID: newerID) else { return }
        measuredPairs.insert(newerID)
        if measuredPairs.count > 64 {
            measuredPairs.remove(measuredPairs.min()!)
        }
        PipelineLog.shared.noteTiming("hard-to-follow area %", milliseconds: share * 100)
        if let range = artifactGuard.calmRange {
            let x = min(max((share - Double(range.from)) / Double(range.full - range.from), 0), 1)
            PipelineLog.shared.noteTiming("calmed toward real frames %", milliseconds: x * x * (3 - 2 * x) * 100)
        }
    }

    private func startsNewShot(_ older: BufferedFrame, _ newer: BufferedFrame) -> Bool {
        if newer.newShot {
            return true
        }
        let unrelated = frameGenerationEngine.framesUnrelated(previousID: older.id, nextID: newer.id)
        guard let unrelated else {
            return false
        }
        // Logged once per pair: this runs for every pair each time output looks for a shot start.
        if !judgedPairs.contains(newer.id) {
            judgedPairs.insert(newer.id)
            if judgedPairs.count > 64 {
                judgedPairs.remove(judgedPairs.min()!)
            }
            if let share = frameGenerationEngine.unmatchedShare(previousID: older.id, nextID: newer.id) {
                PipelineLog.shared.noteTiming("unmatched detail %", milliseconds: share * 100)
            }
            if unrelated {
                PipelineLog.shared.noteTiming("frames with nothing in common", milliseconds: 0)
            }
        }
        return unrelated
    }

    /// The first frame of the shot that `id` belongs to, so motion is never borrowed across a cut.
    private func shotStart(atOrBefore id: UInt64) -> UInt64 {
        var start: UInt64 = 0
        for index in bufferedFrames.indices.dropFirst() where bufferedFrames[index].id <= id {
            if startsNewShot(bufferedFrames[index - 1], bufferedFrames[index]) {
                start = bufferedFrames[index].id
            }
        }
        if let first = bufferedFrames.first, first.newShot, first.id <= id {
            start = max(start, first.id)
        }
        return start
    }

    private func presentCapturedFrame(
        _ frame: BufferedFrame
    ) -> (primary: MTLTexture, secondary: MTLTexture, blendFactor: Float, isGenerated: Bool)? {
        guard let texture = stagedFrameTextures[frame.slot] else { return nil }
        PipelineLog.shared.notePresent(lastShownFrameID == frame.id ? .repeated : .passthrough)
        lastShownFrameID = frame.id
        return (texture, texture, 0.0, false)
    }

    private func publishStatsIfNeeded(
        frameGenerationEnabled: Bool,
        isGeneratedFrame: Bool,
        inputTexture: MTLTexture,
        outputTexture: MTLTexture,
        effectiveScale: Float
    ) {
        let now = CACurrentMediaTime()

        statsLock.lock()
        presentFrameCounter += 1
        if isGeneratedFrame {
            generatedFrameCounter += 1
        }

        let elapsed = now - fpsWindowStart
        if elapsed >= 1.0 {
            let captureFPS = Double(rawCaptureFrameCounter) / elapsed
            let presentFPS = Double(presentFrameCounter) / elapsed
            let generatedFPS = Double(generatedFrameCounter) / elapsed
            let sourceFPS = Double(sourceFrameCounter) / elapsed
            var neural: NeuralStats?
            if !neuralPlan.isIdle {
                var stages: [String] = []
                if neuralPlan.rendering != nil {
                    stages.append(
                        (neuralPlan.divisor > 1 ? "DLSS 5 · 1/\(neuralPlan.divisor)" : neuralPlan.scale > 1 ? "DLSS 5 · 2×" : "DLSS 5")
                            + (neuralPlan.alternateFrames ? " · alt" : "")
                    )
                }
                if neuralPlan.superResolution != nil { stages.append("RTX VSR 2×") }
                neural = NeuralStats(
                    frameStage: stages.isEmpty ? nil : stages.joined(separator: " + "),
                    framesPerSecond: Double(neuralFrameCounter) / elapsed,
                    frameMilliseconds: neuralFrameCounter > 0 ? neuralFrameTime / Double(neuralFrameCounter) : 0,
                    frameLagMilliseconds: neuralFrameLatency * 1000,
                    generationOn: neuralPlan.generatesFrames,
                    generatedShownPerSecond: Double(neuralShownCounter) / elapsed,
                    pairMilliseconds: neuralPairCounter > 0 ? neuralPairTime / Double(neuralPairCounter) : 0
                )
            }
            neuralFrameCounter = 0
            neuralFrameTime = 0
            neuralPairCounter = 0
            neuralPairTime = 0
            neuralShownCounter = 0
            sourceFrameCounter = 0
            rawCaptureFrameCounter = 0
            presentFrameCounter = 0
            generatedFrameCounter = 0
            fpsWindowStart = now
            statsLock.unlock()

            onStatsUpdate?(RendererStats(
                isRunning: running,
                frameGenerationEnabled: frameGenerationEnabled,
                sourceFPS: sourceFPS,
                captureFPS: captureFPS,
                presentFPS: presentFPS,
                generatedFPS: generatedFPS,
                inputSize: CGSize(width: inputTexture.width, height: inputTexture.height),
                outputSize: CGSize(width: outputTexture.width, height: outputTexture.height),
                effectiveScale: effectiveScale,
                neural: neural
            ))

            return
        }

        statsLock.unlock()
    }
}

extension RendererCoordinator: CAMetalDisplayLinkDelegate {
    func metalDisplayLink(_ link: CAMetalDisplayLink, needsUpdate update: CAMetalDisplayLink.Update) {
        renderLock.lock()
        defer { renderLock.unlock() }
        render(drawable: update.drawable, targetTime: update.targetPresentationTimestamp, link: link)
    }

    private func render(drawable: CAMetalDrawable, targetTime: CFTimeInterval, link: CAMetalDisplayLink) {
        let drawStart = CACurrentMediaTime()
        defer {
            if running {
                let settings = settingsStore.snapshot()
                PipelineLog.shared.finishFrame(
                    drawMilliseconds: (CACurrentMediaTime() - drawStart) * 1000,
                    settings: settings,
                    configuredCaptureFPS: captureConfiguration.framesPerSecond,
                    targetPresentFPS: preferredPresentationFPS(for: settings)
                )
            }
        }

        guard let commandBuffer = context.commandQueue.makeCommandBuffer() else {
            return
        }
        let renderPassDescriptor = Self.renderPass(for: drawable)
        targetPresentTime = targetTime
        if running {
            // The handler runs on a Metal thread. It only touches `smoothedGPUFrameTime`,
            // under the stats lock.
            let owner = UncheckedWeakBox(self)
            commandBuffer.addCompletedHandler { buffer in
                let gpuTime = buffer.gpuEndTime - buffer.gpuStartTime
                PipelineLog.shared.noteGPUTime(milliseconds: gpuTime * 1000)
                guard let self = owner.value, gpuTime > 0 else { return }
                self.statsLock.withLock {
                    self.smoothedGPUFrameTime = self.smoothedGPUFrameTime == 0
                        ? gpuTime
                        : self.smoothedGPUFrameTime * 0.9 + gpuTime * 0.1
                }
            }
        }

        guard running else {
            if let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: renderPassDescriptor) {
                encoder.endEncoding()
            }
            commandBuffer.present(drawable)
            commandBuffer.commit()
            return
        }

        let settings = settingsStore.snapshot()
        
        let targetFPS = preferredPresentationFPS(for: settings)
        if linkFrameRate != targetFPS {
            linkFrameRate = targetFPS
            Self.apply(frameRate: targetFPS, to: link)
        }
        updateDynamicResolution(settings: settings, targetFPS: targetFPS)

        guard let presentation = resolvePresentationTextures(
            commandBuffer: commandBuffer,
            settings: settings
        ) else {
            PipelineLog.shared.notePresent(.noFrame)
            if let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: renderPassDescriptor) {
                encoder.endEncoding()
            }
            commandBuffer.present(drawable)
            commandBuffer.commit()
            return
        }

        if !firstFrameShown {
            firstFrameShown = true
            PipelineLog.shared.event("output", "first frame drawn, overlay shown")
            let callback = onFirstFrame
            Task { @MainActor in callback?() }
        }

        // Scale the picture that will be shown (a real frame or a generated one).
        let drawablePixels = PixelSize(width: drawable.texture.width, height: drawable.texture.height)
        let inputPixels = PixelSize(width: presentation.primary.width, height: presentation.primary.height)
        let aspectMode = settings.effectiveAspectMode
        // Over the source the overlay may show only part of the picture; elsewhere all of it.
        let crop = settings.effectivePlacement == .overSource ? sourceCrop : OverlayPlan.wholePicture
        let target = settings.limitedOutput(ScalePlan.renderSize(
            input: inputPixels,
            requested: settings.requestedOutput,
            drawable: ScalePlan.drawable(drawablePixels, showing: crop),
            aspect: aspectMode
        ))
        lastEffectiveScale = Float(target.width) / Float(max(inputPixels.width, 1))

        let primaryUpscale = upscaleIfNeeded(
            commandBuffer: commandBuffer,
            inputTexture: presentation.primary,
            scratchBuffer: &upscaledScratchTexture,
            settings: settings,
            target: target
        )
        let finalPrimary = primaryUpscale.texture

        let finalSecondary: MTLTexture
        let secondaryFellBack: Bool
        if presentation.secondary === presentation.primary {
            finalSecondary = finalPrimary
            secondaryFellBack = false
        } else {
            let secondaryUpscale = upscaleIfNeeded(
                commandBuffer: commandBuffer,
                inputTexture: presentation.secondary,
                scratchBuffer: &secondaryUpscaledScratchTexture,
                settings: settings,
                target: target
            )
            finalSecondary = secondaryUpscale.texture
            secondaryFellBack = secondaryUpscale.fellBack
        }

        PipelineLog.shared.noteUpscale(
            algorithm: primaryUpscale.algorithm,
            inputWidth: presentation.primary.width,
            inputHeight: presentation.primary.height,
            outputWidth: finalPrimary.width,
            outputHeight: finalPrimary.height,
            fellBack: primaryUpscale.fellBack || secondaryFellBack
        )

        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: renderPassDescriptor) else {
            commandBuffer.present(drawable)
            commandBuffer.commit()
            return
        }

        encoder.setRenderPipelineState(renderPipelineState)
        lastOutputTexture = finalPrimary

        // The shape of the part that is shown, not of the whole texture.
        let presentScale = ScalePlan.presentScale(
            picture: PixelSize(
                width: max(1, Int((CGFloat(finalPrimary.width) * crop.width).rounded())),
                height: max(1, Int((CGFloat(finalPrimary.height) * crop.height).rounded()))
            ),
            drawable: drawablePixels,
            aspect: aspectMode
        )
        var uniforms = PresentUniforms(
            contentScale: SIMD2<Float>(presentScale.x, presentScale.y),
            texelSize: SIMD2<Float>(
                1.0 / Float(max(1, finalPrimary.width)),
                1.0 / Float(max(1, finalPrimary.height))
            ),
            sharpness: max(0.0, min(settings.sharpness, 1.0)),
            blendFactor: presentation.blendFactor,
            uvOrigin: SIMD2<Float>(Float(crop.minX), Float(crop.minY)),
            uvSize: SIMD2<Float>(Float(crop.width), Float(crop.height))
        )

        encoder.setVertexBytes(&uniforms, length: MemoryLayout<PresentUniforms>.stride, index: 0)
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<PresentUniforms>.stride, index: 0)
        encoder.setFragmentTexture(finalPrimary, index: 0)
        encoder.setFragmentTexture(finalSecondary, index: 1)

        let sampler = settings.samplingMode == .nearest ? nearestSampler : linearSampler
        encoder.setFragmentSamplerState(sampler, index: 0)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        encoder.endEncoding()

        let inputForStats = lastInputTexture ?? presentation.primary
        let outputForStats = lastOutputTexture ?? presentation.primary
        publishStatsIfNeeded(
            frameGenerationEnabled: settings.frameGenerationEnabled,
            isGeneratedFrame: presentation.isGenerated,
            inputTexture: inputForStats,
            outputTexture: outputForStats,
            effectiveScale: lastEffectiveScale
        )

        let contentTime = presentedContentTime
        let screenFPS = screenMaxFPS
        preferredScreenRate = min(targetFPS, screenFPS)
        let expectedInterval = 1.0 / Double(max(1, preferredScreenRate))
        drawable.addPresentedHandler { presented in
            if presented.presentedTime > 0 {
                PipelineLog.shared.noteTiming("drawn to screen", milliseconds: (presented.presentedTime - drawStart) * 1000)
            }
            PipelineLog.shared.notePresented(
                presentedTime: presented.presentedTime,
                contentTime: contentTime,
                expectedInterval: expectedInterval
            )
        }
        commandBuffer.present(drawable)
        commandBuffer.commit()
    }
}

/// One thread with a run loop, where the display link fires and frames are drawn.
private final class RenderThread: @unchecked Sendable {
    static let shared = RenderThread()

    private let runLoop: CFRunLoop

    private init() {
        final class Box: @unchecked Sendable { var loop: CFRunLoop? }
        let box = Box()
        let ready = DispatchSemaphore(value: 0)
        let thread = Thread {
            box.loop = CFRunLoopGetCurrent()
            // A source with nothing to do keeps the run loop alive between display links.
            var context = CFRunLoopSourceContext()
            let keepAlive = CFRunLoopSourceCreate(nil, 0, &context)
            CFRunLoopAddSource(CFRunLoopGetCurrent(), keepAlive, .defaultMode)
            ready.signal()
            while true {
                CFRunLoopRunInMode(.defaultMode, 1.0e10, false)
            }
        }
        thread.name = "MetalDuck render"
        thread.qualityOfService = .userInteractive
        thread.start()
        ready.wait()
        runLoop = box.loop!
    }

    func perform(_ block: @escaping @Sendable () -> Void) {
        CFRunLoopPerformBlock(runLoop, CFRunLoopMode.defaultMode.rawValue, block)
        CFRunLoopWakeUp(runLoop)
    }
}

/// Hands Metal and Core Animation objects to the render thread. Each is used there only.
private final class UncheckedBox<Value>: @unchecked Sendable {
    let value: Value
    init(_ value: Value) { self.value = value }
}

/// A weak reference handed to a Metal completion handler. What the handler reads through
/// it has to be guarded by a lock.
private final class UncheckedWeakBox<Value: AnyObject>: @unchecked Sendable {
    weak var value: Value?
    init(_ value: Value) { self.value = value }
}

/// Video plays at a fixed rate, but a browser puts its frames on screen a little early or late:
/// Firefox showed a 24 fps video 27 to 69 ms apart. Each frame still moves the picture by one
/// frame period, so timing frames by their capture stamps made the motion speed up and slow
/// down. While the stamps fit a steady beat, frames are placed on it instead, and the beat
/// follows the stamps slowly. Sources without a steady rate keep their own stamps.
struct CadenceTracker {
    private(set) var period: Double = 0
    private(set) var isLocked = false
    private var intervals: [Double] = []
    private var lastRaw: Double?
    private var lastTime: Double?

    mutating func reset() {
        self = CadenceTracker()
    }

    mutating func time(for raw: Double) -> Double {
        defer { lastRaw = raw }
        guard let previousRaw = lastRaw, let previousTime = lastTime else {
            lastTime = raw
            return raw
        }
        let interval = raw - previousRaw
        // A long gap means the source was idle; start the beat again from this frame.
        guard interval > 0, interval < 0.25 else {
            intervals.removeAll()
            isLocked = false
            lastTime = max(raw, previousTime + 0.001)
            return lastTime!
        }
        intervals.append(interval)
        if intervals.count > 48 {
            intervals.removeFirst(intervals.count - 48)
        }
        updatePeriod()

        guard isLocked else {
            lastTime = max(raw, previousTime + 0.001)
            return lastTime!
        }
        // Whole frame periods since the last frame. Up to 0.75 of a period late still counts
        // as the next frame; more than that means the source skipped one.
        let steps = max(1, ((raw - previousTime) / period + 0.25).rounded(.down))
        let predicted = previousTime + steps * period
        let error = raw - predicted
        var time = predicted + error * 0.1
        if error < -period * 0.5 {
            time = raw
        }
        time = max(time, previousTime + 0.001)
        lastTime = time
        return time
    }

    private mutating func updatePeriod() {
        guard intervals.count >= 8 else {
            isLocked = false
            return
        }
        let median = intervals.sorted()[intervals.count / 2]
        var total = 0.0
        var steps = 0.0
        for interval in intervals {
            total += interval
            steps += max(1, (interval / median + 0.25).rounded(.down))
        }
        let estimate = total / steps
        var deviation = 0.0
        for interval in intervals {
            let k = max(1, (interval / estimate + 0.25).rounded(.down))
            deviation += abs(interval - k * estimate)
        }
        let spread = deviation / Double(intervals.count) / estimate
        period = estimate
        // Hysteresis, so a source near the limit does not flip between the two timings.
        let limit = isLocked ? 0.3 : 0.22
        isLocked = spread < limit && estimate > 1.0 / 250.0 && estimate < 0.1
    }
}
