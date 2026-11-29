import CoreVideo
import DLSSCore
import DLSSMLX
import DLSSMedia
import Foundation
import MLX
import QuartzCore
import Vision

/// What the pipeline should run. Every stage is optional; a nil URL leaves it out.
public struct NeuralConfiguration: Equatable, Sendable {
    /// DLSS 5 neural rendering: a `.dlssmodel` package prepared with `mlxdlss-weights`.
    public var renderingModel: URL?
    /// Overall strength of the effect, 0...2. Zero returns the source colours.
    public var renderingIntensity: Float
    /// Strength of fine changes, 0...8.
    public var renderingDetail: Float
    /// Strength of broad colour changes, 0...4.
    public var renderingColour: Float
    /// Keep history between frames. Off renders every frame on its own: no optical flow
    /// to pay for, at the price of some flicker.
    public var temporal: Bool
    /// The network sees the capture at one over this per side (1, 2 or 3). Above 1, what
    /// it changed is laid back over the full-size capture.
    public var renderingDivisor: Int
    /// MLX-DLSS's look: "standard", "natural", "cinematic" or "neutral".
    public var renderingLook: String
    /// The network's own two controls, which NVIDIA calls Tone (lighting and colour) and
    /// Structure (occlusion, reflections, scattering in skin and cloth), 0...1. 1 is the
    /// look's own strength and 0 turns that part off. The network was not trained past 1:
    /// on a test render 1.5 and 2 changed the picture less than 1 did, so they are not
    /// offered.
    public var renderingTone: Float
    public var renderingStructure: Float
    /// The network reads the frame enlarged this much per side (1...4) and its result is
    /// brought back down: more detail, at that many times squared the work. Only at
    /// divisor 1.
    public var renderingScale: Float
    /// Left half untouched, right half rendered, for comparing.
    public var splitView: Bool
    /// Run the network on every other frame. The frames between reuse what it changed
    /// last time, moved along the optical flow. Needs a reduced network or Compare, and
    /// Vision's pixel-unit flow; without them every frame runs the network.
    public var alternateFrames: Bool
    /// DLSS Frame Generation: a `framegen.safetensors` file.
    public var frameGenerationWeights: URL?
    /// Frames shown per captured frame, 2...4.
    public var frameGenerationFactor: Int
    /// RTX Video Super Resolution 2×: a `vsr.safetensors` file.
    public var superResolutionWeights: URL?

    public init(
        renderingModel: URL? = nil,
        renderingIntensity: Float = 1,
        renderingDetail: Float = 1,
        renderingColour: Float = 1,
        temporal: Bool = true,
        renderingDivisor: Int = 1,
        renderingLook: String = "standard",
        renderingTone: Float = 1,
        renderingStructure: Float = 1,
        renderingScale: Float = 1,
        splitView: Bool = false,
        alternateFrames: Bool = false,
        frameGenerationWeights: URL? = nil,
        frameGenerationFactor: Int = 2,
        superResolutionWeights: URL? = nil
    ) {
        self.renderingModel = renderingModel
        self.renderingIntensity = renderingIntensity
        self.renderingDetail = renderingDetail
        self.renderingColour = renderingColour
        self.temporal = temporal
        self.renderingDivisor = renderingDivisor
        self.renderingLook = renderingLook
        self.renderingTone = renderingTone
        self.renderingStructure = renderingStructure
        self.renderingScale = renderingScale
        self.splitView = splitView
        self.alternateFrames = alternateFrames
        self.frameGenerationWeights = frameGenerationWeights
        self.frameGenerationFactor = frameGenerationFactor
        self.superResolutionWeights = superResolutionWeights
    }

    /// The pipeline hands back a new picture for every frame it takes.
    public var replacesFrames: Bool { renderingModel != nil || superResolutionWeights != nil }
    public var generatesFrames: Bool { frameGenerationWeights != nil }
    public var isIdle: Bool { !replacesFrames && !generatesFrames }

    /// Changing any of these means loading models again; the rest apply to the next frame.
    fileprivate var modelIdentity: [URL?] { [renderingModel, frameGenerationWeights, superResolutionWeights] }
}

/// One captured frame. The buffer must be BGRA8, backed by an IOSurface, and not written
/// to again.
public struct NeuralFrame: @unchecked Sendable {
    public let pixelBuffer: CVPixelBuffer
    /// The frame's own key: results are reported against it.
    public let stamp: Double
    public let startsNewShot: Bool
    /// When the frame reached the app, on the `CACurrentMediaTime` clock.
    public let arrival: CFTimeInterval

    public init(pixelBuffer: CVPixelBuffer, stamp: Double, startsNewShot: Bool, arrival: CFTimeInterval) {
        self.pixelBuffer = pixelBuffer
        self.stamp = stamp
        self.startsNewShot = startsNewShot
        self.arrival = arrival
    }
}

public enum NeuralOutput: @unchecked Sendable {
    /// The picture that replaces a submitted frame (neural rendering and/or VSR applied).
    /// `flow` is the optical flow from the previous replaced frame to this one, when the
    /// pipeline computed it anyway and the app can use it instead of computing its own.
    case frame(CVPixelBuffer, source: NeuralFrame, milliseconds: Double, flow: NeuralFlow?)
    /// The in-between frames of two consecutive submitted frames, oldest first.
    case generated([CVPixelBuffer], olderStamp: Double, newerStamp: Double, milliseconds: Double)
    /// Models are loaded and the first frame is about to run.
    case ready(String)
    /// The pipeline cannot run with this configuration. It stops taking frames.
    case failed(String)
}

/// Runs the neural stages off the render thread, newest frame first: a frame that arrives
/// while the pipeline is busy replaces any frame still waiting.
///
/// The work is two steps on two tasks. The first readies a frame for DLSS 5: its reduced
/// copy and its optical flow, neither of which needs the networks. The second runs the
/// networks. While the networks work on one frame, the next is being readied, so the
/// flow's time overlaps the network's instead of adding to it.
public final class NeuralPipeline: @unchecked Sendable {
    private let lock = NSLock()
    private var configuration: NeuralConfiguration
    private var continuation: AsyncStream<Job>.Continuation?
    private var tasks: [Task<Void, Never>] = []
    private var handoff: Handoff<Readied>?
    private var failed = false
    private let onOutput: @Sendable (NeuralOutput) -> Void

    private enum Job: @unchecked Sendable {
        case frame(NeuralFrame)
        case reset
    }

    public init(configuration: NeuralConfiguration, onOutput: @escaping @Sendable (NeuralOutput) -> Void) {
        self.configuration = configuration
        self.onOutput = onOutput
    }

    deinit { stop() }

    /// False once the pipeline has reported `.failed`; frames are then refused.
    public var isHealthy: Bool { lock.withLock { !failed } }

    public func update(_ newConfiguration: NeuralConfiguration) {
        lock.lock()
        let reload = newConfiguration.modelIdentity != configuration.modelIdentity
        configuration = newConfiguration
        if reload { failed = false }
        lock.unlock()
        if reload { stop() }
    }

    /// Hands a frame to the pipeline. False when it was not taken.
    @discardableResult
    public func submit(_ frame: NeuralFrame) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard !failed, !configuration.isIdle else { return false }
        if continuation == nil { startLocked() }
        continuation?.yield(.frame(frame))
        return true
    }

    /// Forgets history: the next frame starts a new sequence.
    public func reset() {
        lock.withLock { _ = continuation?.yield(.reset) }
    }

    public func stop() {
        lock.lock()
        let oldTasks = tasks
        let oldHandoff = handoff
        continuation?.finish()
        continuation = nil
        tasks = []
        handoff = nil
        lock.unlock()
        oldTasks.forEach { $0.cancel() }
        if let oldHandoff {
            Task { await oldHandoff.finish() }
        }
    }

    private func startLocked() {
        let (stream, continuation) = AsyncStream<Job>.makeStream(bufferingPolicy: .bufferingNewest(1))
        self.continuation = continuation
        let handoff = Handoff<Readied>()
        self.handoff = handoff
        let box = WeakBox(self)
        let onOutput = self.onOutput

        @Sendable func fail(_ error: any Error) {
            guard let owner = box.value else { return }
            let first = owner.lock.withLock { () -> Bool in
                defer { owner.failed = true }
                return !owner.failed
            }
            if first { onOutput(.failed(Self.describe(error))) }
        }

        // Step one: ready each frame. It waits at the handoff while the networks are busy,
        // and meanwhile newer captures replace the one waiting in the stream.
        let readying = Task.detached(priority: .userInitiated) {
            let preparer = Preparer()
            for await job in stream {
                guard !Task.isCancelled, let owner = box.value else { break }
                let configuration = owner.lock.withLock { owner.configuration }
                do {
                    let readied: Readied
                    switch job {
                    case .reset:
                        preparer.reset()
                        readied = .reset
                    case .frame(let frame):
                        readied = .frame(try preparer.ready(frame, configuration: configuration))
                    }
                    guard await handoff.put(readied) else { break }
                } catch {
                    fail(error)
                    break
                }
            }
            await handoff.finish()
        }

        // Step two: the networks.
        let working = Task.detached(priority: .userInitiated) {
            var worker: Worker?
            while let readied = await handoff.take() {
                guard !Task.isCancelled, let owner = box.value else { break }
                let configuration = owner.lock.withLock { owner.configuration }
                do {
                    switch readied {
                    case .reset:
                        await worker?.reset()
                    case .frame(let frame):
                        if worker == nil {
                            worker = try Worker(configuration: configuration)
                            onOutput(.ready(worker!.summary))
                        }
                        try await worker!.process(frame, configuration: configuration, onOutput: onOutput)
                    }
                } catch {
                    fail(error)
                    break
                }
            }
            await handoff.finish()
        }
        tasks = [readying, working]
    }

    private static func describe(_ error: any Error) -> String {
        (error as? LocalizedError)?.errorDescription ?? String(describing: error)
    }
}

/// One place for one item between two tasks: `put` waits while it is taken up, `take`
/// waits while it is empty. One task puts and one takes.
private actor Handoff<Item: Sendable> {
    private var item: Item?
    private var finished = false
    private var putWaiter: CheckedContinuation<Void, Never>?
    private var takeWaiter: CheckedContinuation<Item?, Never>?

    /// False when the handoff has finished and the item was not taken.
    func put(_ new: Item) async -> Bool {
        while item != nil, !finished {
            await withCheckedContinuation { putWaiter = $0 }
        }
        guard !finished else { return false }
        if let waiter = takeWaiter {
            takeWaiter = nil
            waiter.resume(returning: new)
        } else {
            item = new
        }
        return true
    }

    /// Nil once the handoff has finished.
    func take() async -> Item? {
        if let current = item {
            item = nil
            putWaiter?.resume()
            putWaiter = nil
            return current
        }
        if finished { return nil }
        return await withCheckedContinuation { takeWaiter = $0 }
    }

    func finish() {
        finished = true
        item = nil
        putWaiter?.resume()
        putWaiter = nil
        takeWaiter?.resume(returning: nil)
        takeWaiter = nil
    }
}

/// A capture with what DLSS 5 needs made ready.
private struct ReadiedFrame: @unchecked Sendable {
    let capture: NeuralFrame
    /// What the network reads: the capture itself at divisor 1, or a reduced copy.
    let reducedBuffer: CVPixelBuffer
    let divisor: Int
    /// Whether history was asked for when the frame was readied.
    let temporal: Bool
    /// Flow from the frame readied before this one. Nil for the first of a sequence, where
    /// nothing needs it, and where Vision's pixel-unit flow is not offered.
    let flow: NeuralFlow?
    /// Whether the network should run on this frame. False for the frames between when it
    /// runs on every other one; `flow` then says how the last result has moved.
    let runsNetwork: Bool
    /// Flow from the last frame the network ran on, for its history, when that is not the
    /// frame before this one.
    let historyFlow: NeuralFlow?
    let milliseconds: Double
}

private enum Readied: @unchecked Sendable {
    case frame(ReadiedFrame)
    case reset
}

/// Step one. Metal and Vision only: nothing here touches MLX, which the networks' task
/// has to itself.
private final class Preparer {
    private var tools: FrameTools?
    private var previous: (flowBuffer: CVPixelBuffer, stamp: Double, width: Int, height: Int)?
    /// The last frame the network was asked to run on, and whether the frame readied
    /// before this one was such a frame.
    private var lastNetwork: (flowBuffer: CVPixelBuffer, stamp: Double)?
    private var previousRanNetwork = false
    private static let pixelFlow = VNGenerateOpticalFlowRequest.supportedRevisions
        .contains(VNGenerateOpticalFlowRequestRevision1)

    func reset() {
        previous = nil
        lastNetwork = nil
        previousRanNetwork = false
    }

    func ready(_ capture: NeuralFrame, configuration: NeuralConfiguration) throws -> ReadiedFrame {
        let start = CACurrentMediaTime()
        guard configuration.renderingModel != nil else {
            return ReadiedFrame(
                capture: capture, reducedBuffer: capture.pixelBuffer, divisor: 1, temporal: false, flow: nil,
                runsNetwork: true, historyFlow: nil, milliseconds: 0
            )
        }
        if tools == nil { tools = try FrameTools() }
        let tools = tools!
        let width = CVPixelBufferGetWidth(capture.pixelBuffer), height = CVPixelBufferGetHeight(capture.pixelBuffer)
        // Smaller than 320 on a side and the network would only be working on padding.
        var divisor = min(max(configuration.renderingDivisor, 1), 3)
        while divisor > 1, min(width, height) / divisor < 320 { divisor -= 1 }
        let reducedBuffer = divisor == 1
            ? capture.pixelBuffer
            : try tools.scaled(capture.pixelBuffer, width: width / divisor, height: height / divisor, sharp: true)

        // The frames between only work where the change is laid over the capture.
        let alternate = configuration.alternateFrames && (divisor > 1 || configuration.splitView)
        var flow: NeuralFlow?
        var historyFlow: NeuralFlow?
        var runsNetwork = true
        if (configuration.temporal || alternate), Self.pixelFlow {
            let target = FrameTools.flowSize(width: width, height: height)
            let flowBuffer: CVPixelBuffer
            if target.width == width, target.height == height {
                flowBuffer = capture.pixelBuffer
            } else if target.width == width / divisor, target.height == height / divisor, divisor > 1 {
                flowBuffer = reducedBuffer
            } else {
                flowBuffer = try tools.scaled(capture.pixelBuffer, width: target.width, height: target.height, sharp: false)
            }
            let continues = !capture.startsNewShot && previous.map { $0.width == width && $0.height == height } == true
            if continues, let previous {
                flow = try FrameTools.flow(older: previous.flowBuffer, newer: flowBuffer, olderStamp: previous.stamp)
            }
            // Rest only straight after a frame the network ran on, and only with the flow
            // that says how that frame's result has moved.
            runsNetwork = !(alternate && continues && previousRanNetwork && flow != nil)
            if runsNetwork {
                if configuration.temporal, continues, let lastNetwork, lastNetwork.stamp != previous?.stamp {
                    historyFlow = try FrameTools.flow(older: lastNetwork.flowBuffer, newer: flowBuffer, olderStamp: lastNetwork.stamp)
                }
                lastNetwork = (flowBuffer, capture.stamp)
            }
            previous = (flowBuffer, capture.stamp, width, height)
        } else {
            previous = nil
            lastNetwork = nil
        }
        previousRanNetwork = runsNetwork
        return ReadiedFrame(
            capture: capture, reducedBuffer: reducedBuffer, divisor: divisor, temporal: configuration.temporal,
            flow: flow, runsNetwork: runsNetwork, historyFlow: historyFlow,
            milliseconds: (CACurrentMediaTime() - start) * 1000
        )
    }
}

private final class WeakBox<T: AnyObject>: @unchecked Sendable {
    weak var value: T?
    init(_ value: T) { self.value = value }
}

/// Owns the models. Only ever used from the pipeline's one task.
private final class Worker: @unchecked Sendable {
    private let renderer: MLXNeuralRenderingDeviceTemporalBackend?
    private let generator: MLXNativeFrameGenerator?
    private let resolver: MLXNativeSuperResolver?
    let summary: String

    private var flow: NativeOpticalFlow?
    private var tools: FrameTools?
    private var writers: [String: MLXPixelBufferWriter] = [:]
    private var size = (width: 0, height: 0, divisor: 0)
    private var frameIndex: UInt64 = 0
    private var streamID: UInt64 = 1
    private var needsReset = true
    /// The last frame handed back, for frame generation.
    private var previous: (frame: MLXVideoFrame, stamp: Double)?
    /// The last frame the network read, for the next frame's motion.
    private var previousReduced: (frame: MLXVideoFrame, stamp: Double)?
    /// The last frame the network ran on, as read and as rendered, for the frames between.
    private var lastRendered: (reduced: CVPixelBuffer, rendered: CVPixelBuffer, stamp: Double)?

    /// On chips with Neural Accelerators in the GPU (M5 and later), MLX-DLSS can run DLSS
    /// 5's feed-forward layers there. It is off by default upstream because nobody had
    /// measured it on such a chip; on an M5 Pro it gave the same bytes out and about 10%
    /// less time per frame (59 → 53 ms at 1152×720). An explicit setting is left alone.
    private static let useNeuralAccelerators: Void = {
        guard MLXGPUProfile.current?.mlxUsesNeuralAccelerators == true else { return }
        setenv("MLXDLSS_TENSOR_OPS_FFN", "1", 0)
    }()

    /// MLX keeps freed GPU buffers to reuse, by default up to a large share of the Mac's
    /// memory. METALDUCK_MLX_CACHE_MB sets another limit, for measuring.
    private static let cacheLimit: Void = {
        if let text = ProcessInfo.processInfo.environment["METALDUCK_MLX_CACHE_MB"], let megabytes = Int(text) {
            Memory.cacheLimit = megabytes << 20
        }
    }()

    /// What MLX holds on the GPU, in megabytes: in use, kept for reuse, and the most in use so far.
    static var memory: (active: Int, cache: Int, peak: Int) {
        (Memory.activeMemory >> 20, Memory.cacheMemory >> 20, Memory.peakMemory >> 20)
    }

    init(configuration: NeuralConfiguration) throws {
        _ = Self.useNeuralAccelerators
        _ = Self.cacheLimit
        var parts: [String] = []
        if let url = configuration.renderingModel {
            renderer = try MLXNeuralRenderingDeviceTemporalBackend(
                packageURL: url, executionMode: .metalFused, computePrecision: .float16
            )
            parts.append("DLSS 5 (\(url.lastPathComponent))")
        } else {
            renderer = nil
        }
        if let url = configuration.frameGenerationWeights {
            generator = try MLXNativeFrameGenerator(weightsURL: url, precision: .float16)
            parts.append("DLSS FG")
        } else {
            generator = nil
        }
        if let url = configuration.superResolutionWeights {
            resolver = try MLXNativeSuperResolver(weightsURL: url)
            parts.append("RTX VSR 2×")
        } else {
            resolver = nil
        }
        summary = parts.joined(separator: " + ")
    }

    func reset() async {
        needsReset = true
        previous = nil
        previousReduced = nil
        lastRendered = nil
        await flow?.reset()
    }

    /// METALDUCK_NEURAL_PROFILE=1 prints where each frame's time went.
    private static let profiling = ProcessInfo.processInfo.environment["METALDUCK_NEURAL_PROFILE"] == "1"
    private var marks: [(String, Double)] = []
    private var lastMark: CFTimeInterval = 0
    private func mark(_ name: String) {
        guard Self.profiling else { return }
        let now = CACurrentMediaTime()
        marks.append((name, (now - lastMark) * 1000))
        lastMark = now
    }

    func process(
        _ readied: ReadiedFrame,
        configuration: NeuralConfiguration,
        onOutput: @Sendable (NeuralOutput) -> Void
    ) async throws {
        let input = readied.capture
        // The frame's own time: readying it, then the networks. Waiting at the handoff
        // for the frame before is not part of it.
        let start = CACurrentMediaTime() - readied.milliseconds / 1000
        lastMark = start
        marks.removeAll(keepingCapacity: true)
        defer {
            if Self.profiling {
                let memory = Self.memory
                print("PROFILE " + marks.map { String(format: "%@ %.1f", $0.0, $0.1) }.joined(separator: " | ")
                    + " | MLX memory MB: active \(memory.active) cache \(memory.cache) peak \(memory.peak)")
            }
        }
        let width = CVPixelBufferGetWidth(input.pixelBuffer), height = CVPixelBufferGetHeight(input.pixelBuffer)
        let divisor = renderer == nil ? 1 : readied.divisor
        if width != size.width || height != size.height || divisor != size.divisor {
            size = (width, height, divisor)
            flow = nil
            writers.removeAll()
            needsReset = true
            previous = nil
            previousReduced = nil
            lastRendered = nil
            streamID &+= 1
            frameIndex = 0
        }
        if input.startsNewShot {
            needsReset = true
            previous = nil
            previousReduced = nil
            lastRendered = nil
            await flow?.reset()
        }

        // 1. DLSS 5 neural rendering.
        var shownBuffer: CVPixelBuffer?
        var picture: MLXVideoFrame?
        var sharedFlow: NeuralFlow?
        if let renderer {
            if tools == nil { tools = try FrameTools() }
            let tools = tools!
            let reducedBuffer = readied.reducedBuffer
            // The flow from the frame before goes back with every frame, so the app does
            // not compute it again for its own frame generation.
            sharedFlow = readied.flow
            if !readied.runsNetwork, let last = lastRendered, let flow = readied.flow, flow.olderStamp == last.stamp {
                // A frame between: what the network changed last time, moved to where
                // the picture is now.
                shownBuffer = try tools.composite(
                    full: input.pixelBuffer, reduced: last.reduced, rendered: last.rendered,
                    split: configuration.splitView, movedBy: flow.backward
                )
                mark("ready+carry over")
            } else {
                let reduced = try MLXVideoFrame(pixelBuffer: MLXPixelBuffer(reducedBuffer))
                mark("ready+import")

                // The motion DLSS 5's history needs, from the last frame it read to this
                // one. The flow was computed while the network was busy, in the form the
                // app's own frame generation uses.
                var motion: MLXVideoMotion?
                if readied.temporal {
                    let flow = readied.historyFlow ?? readied.flow
                    if let flow, let older = previousReduced, older.stamp == flow.olderStamp,
                       older.frame.width == reduced.width, older.frame.height == reduced.height {
                        motion = try MLXVideoMotion(
                            current: reduced, previous: older.frame,
                            backward: MLXPixelBuffer(flow.backward), forward: MLXPixelBuffer(flow.forward),
                            units: .flowPixels, sceneCutThreshold: 0.3
                        )
                    } else if !VNGenerateOpticalFlowRequest.supportedRevisions.contains(VNGenerateOpticalFlowRequestRevision1) {
                        // No pixel-unit flow from Vision: MLX-DLSS's own estimator.
                        if self.flow == nil {
                            self.flow = try NativeOpticalFlow(width: reduced.width, height: reduced.height)
                        }
                        motion = try await self.flow!.prepare(reduced, index: Int(frameIndex), sceneCutThreshold: 0.3)
                    } else if previousReduced != nil {
                        // History with no motion to place it by: start it again.
                        needsReset = true
                    }
                    mark("motion")
                }
                previousReduced = (reduced, input.stamp)
                let options = try MLXVideoOutputOptions(
                    width: reduced.width, height: reduced.height,
                    detailStrength: min(max(configuration.renderingDetail, 0), 8),
                    colourStrength: min(max(configuration.renderingColour, 0), 4)
                )
                let look = NeuralRenderingControlProfile(rawValue: configuration.renderingLook) ?? .standard
                // The look sets the style and whether tone and structure are on at all;
                // the two strengths scale them from there.
                let controls = NeuralRenderingFeatureControls(
                    normalizedStyle: Float(look.styleIndex) / 128,
                    localToneStrength: look.localToneStrength * min(max(configuration.renderingTone, 0), 1),
                    localStructureStrength: look.localStructureStrength * min(max(configuration.renderingStructure, 0), 1)
                )
                // Enlarging is for a network that reads the whole capture; a reduced one
                // is better served by reducing less.
                let scale = divisor == 1 ? min(max(configuration.renderingScale, 1), 4) : 1
                let rendered = try await renderer.renderVideoFrame(
                    reduced, motion: motion,
                    context: NeuralRenderFrameContext(
                        streamID: streamID, frameIndex: frameIndex,
                        discontinuity: needsReset ? .sceneCut : nil
                    ),
                    processingScale: scale,
                    temporal: readied.temporal,
                    outputOptions: options,
                    featureControls: controls,
                    intensity: min(max(configuration.renderingIntensity, 0), 2)
                )
                mark("network")
                frameIndex &+= 1
                needsReset = false
                if divisor > 1 || configuration.splitView {
                    // Lay what the network changed over the capture at its own size.
                    let renderedBuffer = try await writer(for: rendered).write(rendered)
                    mark("write")
                    shownBuffer = try tools.composite(
                        full: input.pixelBuffer, reduced: reducedBuffer, rendered: renderedBuffer.buffer,
                        split: configuration.splitView
                    )
                    lastRendered = (reducedBuffer, renderedBuffer.buffer, input.stamp)
                    mark("composite")
                } else {
                    picture = rendered
                }
            }
        }

        // The later stages work on MLX frames; make one only when a stage will read it.
        func currentPicture() throws -> MLXVideoFrame {
            if let picture { return picture }
            let made = try MLXVideoFrame(pixelBuffer: MLXPixelBuffer(shownBuffer ?? input.pixelBuffer))
            picture = made
            return made
        }

        // 2. The real frame goes back first, so the picture is never held up by the
        // in-between frames.
        if configuration.replacesFrames {
            let buffer: CVPixelBuffer
            if let resolver {
                let upscaled = try await resolver.upscale(try currentPicture())
                buffer = try await writer(for: upscaled).write(upscaled).buffer
            } else if let shownBuffer {
                buffer = shownBuffer
            } else {
                let frame = try currentPicture()
                buffer = try await writer(for: frame).write(frame).buffer
            }
            onOutput(.frame(
                buffer, source: input, milliseconds: (CACurrentMediaTime() - start) * 1000, flow: sharedFlow
            ))
        }

        // 3. DLSS Frame Generation between the previous picture and this one.
        if let generator {
            let generateStart = CACurrentMediaTime()
            let current = try currentPicture()
            if let previous, !input.startsNewShot {
                let factor = min(max(configuration.frameGenerationFactor, 2), 4)
                let frames = try await generator.interpolate(previous.frame, current, factor: factor)
                var buffers: [CVPixelBuffer] = []
                for frame in frames {
                    let shown = try await resolver?.upscale(frame) ?? frame
                    buffers.append(try await writer(for: shown).write(shown).buffer)
                }
                onOutput(.generated(
                    buffers, olderStamp: previous.stamp, newerStamp: input.stamp,
                    milliseconds: (CACurrentMediaTime() - generateStart) * 1000
                ))
            }
            previous = (current, input.stamp)
        }
    }

    private func writer(for frame: MLXVideoFrame) throws -> MLXPixelBufferWriter {
        let key = "\(frame.width)x\(frame.height)"
        if let writer = writers[key] { return writer }
        let writer = try MLXPixelBufferWriter(width: frame.width, height: frame.height)
        writers[key] = writer
        return writer
    }
}
