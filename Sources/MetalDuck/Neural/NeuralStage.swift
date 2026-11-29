import CoreVideo
import Foundation
import QuartzCore
#if canImport(MetalDuckNeural)
import MetalDuckNeural
#endif

/// What the settings ask of the neural stages, with the model files resolved. A stage
/// whose option is on but whose file is missing is left out and named in `missing`.
struct NeuralPlan: Equatable {
    var rendering: URL?
    var intensity: Float = 1
    var detail: Float = 1
    var temporal = true
    var divisor = 1
    var look = "standard"
    var colour: Float = 1
    var splitView = false
    var alternateFrames = false
    var tone: Float = 1
    var structure: Float = 1
    var scale: Float = 1
    var frameGeneration: URL?
    var factor = 2
    var superResolution: URL?
    /// Options that are on but cannot run, as the user should read them.
    var missing: [String] = []

    /// Each captured frame is replaced by a picture the stages produce.
    var replacesFrames: Bool { rendering != nil || superResolution != nil }
    var generatesFrames: Bool { frameGeneration != nil }
    var isIdle: Bool { !replacesFrames && !generatesFrames }

    var summary: String {
        var parts: [String] = []
        if rendering != nil {
            let size = divisor > 1 ? "DLSS 5 at 1/\(divisor) size" : scale > 1 ? "DLSS 5 at 2× size" : "DLSS 5"
            parts.append(size + (alternateFrames ? ", every 2nd frame" : ""))
        }
        if frameGeneration != nil { parts.append("DLSS Frame Gen \(factor)×") }
        if superResolution != nil { parts.append("RTX VSR 2×") }
        return parts.isEmpty ? "off" : parts.joined(separator: " + ")
    }

    static func make(settings: RenderSettings, models: NeuralModels) -> NeuralPlan {
        var plan = NeuralPlan()
        let wantsRendering = settings.neuralRendering == .dlss5
        let wantsGeneration = settings.frameGenerationEnabled && settings.frameGenerationEngine == .dlss
        let wantsSuperResolution = settings.upscalingAlgorithm == .rtxVSR
        guard wantsRendering || wantsGeneration || wantsSuperResolution else { return plan }
        guard NeuralStage.isAvailable else {
            plan.missing = ["This build has no neural stages (built with METALDUCK_NEURAL=0)"]
            return plan
        }

        plan.intensity = settings.neuralIntensity
        plan.detail = settings.neuralDetail
        plan.temporal = settings.neuralTemporal
        plan.divisor = settings.neuralResolution.divisor
        plan.look = settings.neuralLook.identifier
        plan.colour = settings.neuralColour
        plan.splitView = settings.neuralSplitView
        plan.alternateFrames = settings.neuralCadence == .alternate
        plan.tone = settings.neuralTone
        plan.structure = settings.neuralStructure
        plan.scale = settings.neuralResolution.scale
        plan.factor = settings.frameGenerationMode.multiplier
        if wantsRendering {
            plan.rendering = NeuralModels.url(models.rendering, as: .rendering)
            if plan.rendering == nil { plan.missing.append("DLSS 5 needs its model file") }
        }
        if wantsGeneration {
            plan.frameGeneration = NeuralModels.url(models.frameGeneration, as: .frameGeneration)
            if plan.frameGeneration == nil { plan.missing.append("DLSS Frame Gen needs its weights file") }
        }
        if wantsSuperResolution {
            plan.superResolution = NeuralModels.url(models.superResolution, as: .superResolution)
            if plan.superResolution == nil { plan.missing.append("RTX VSR needs its weights file") }
        }
        return plan
    }
}

/// Optical flow the neural stages computed for their own use, in the form the app's frame
/// generation takes: half-float vectors in pixels of the buffer.
struct NeuralSharedFlow: @unchecked Sendable {
    let forward: CVPixelBuffer
    let backward: CVPixelBuffer
    /// The capture the flow starts from.
    let olderStamp: Double
}

/// The capture a neural result belongs to.
struct NeuralSource {
    let stamp: Double
    let startsNewShot: Bool
    let arrival: CFTimeInterval
}

/// The app's side of the neural stages. Everything that touches MLX is in the
/// `MetalDuckNeural` module; a build without it keeps this type and reports itself
/// unavailable. Callbacks arrive on the stages' own thread.
final class NeuralStage: @unchecked Sendable {
    var onFrame: ((CVPixelBuffer, NeuralSource, Double, NeuralSharedFlow?) -> Void)?
    var onGenerated: (([CVPixelBuffer], _ olderStamp: Double, _ newerStamp: Double, _ milliseconds: Double) -> Void)?
    /// Loading finished, or the stages gave up. The Bool is true for a failure.
    var onStatus: ((String, Bool) -> Void)?

    #if canImport(MetalDuckNeural)
    static let isAvailable = true
    private let lock = NSLock()
    private var pipeline: NeuralPipeline?

    func apply(_ plan: NeuralPlan) {
        let configuration = NeuralConfiguration(
            renderingModel: plan.rendering,
            renderingIntensity: plan.intensity,
            renderingDetail: plan.detail,
            renderingColour: plan.colour,
            temporal: plan.temporal,
            renderingDivisor: plan.divisor,
            renderingLook: plan.look,
            renderingTone: plan.tone,
            renderingStructure: plan.structure,
            renderingScale: plan.scale,
            splitView: plan.splitView,
            alternateFrames: plan.alternateFrames,
            frameGenerationWeights: plan.frameGeneration,
            frameGenerationFactor: plan.factor,
            superResolutionWeights: plan.superResolution
        )
        lock.lock()
        defer { lock.unlock() }
        if plan.isIdle {
            pipeline?.stop()
            pipeline = nil
            return
        }
        if let pipeline {
            pipeline.update(configuration)
            return
        }
        pipeline = NeuralPipeline(configuration: configuration) { [weak self] output in
            guard let self else { return }
            switch output {
            case .frame(let buffer, let source, let milliseconds, let flow):
                self.onFrame?(
                    buffer,
                    NeuralSource(stamp: source.stamp, startsNewShot: source.startsNewShot, arrival: source.arrival),
                    milliseconds,
                    flow.map { NeuralSharedFlow(forward: $0.forward, backward: $0.backward, olderStamp: $0.olderStamp) }
                )
            case .generated(let buffers, let olderStamp, let newerStamp, let milliseconds):
                self.onGenerated?(buffers, olderStamp, newerStamp, milliseconds)
            case .ready(let summary):
                self.onStatus?("\(summary) running", false)
            case .failed(let message):
                self.onStatus?(message, true)
            }
        }
    }

    /// True while frames are being taken. False before `apply`, and after a failure.
    var isHealthy: Bool { lock.withLock { pipeline?.isHealthy ?? false } }

    @discardableResult
    func submit(pixelBuffer: CVPixelBuffer, source: NeuralSource) -> Bool {
        let pipeline = lock.withLock { self.pipeline }
        return pipeline?.submit(NeuralFrame(
            pixelBuffer: pixelBuffer,
            stamp: source.stamp,
            startsNewShot: source.startsNewShot,
            arrival: source.arrival
        )) ?? false
    }

    func reset() {
        lock.withLock { pipeline }?.reset()
    }

    func stop() {
        lock.lock()
        let old = pipeline
        pipeline = nil
        lock.unlock()
        old?.stop()
    }
    #else
    static let isAvailable = false
    func apply(_ plan: NeuralPlan) {}
    var isHealthy: Bool { false }
    @discardableResult
    func submit(pixelBuffer: CVPixelBuffer, source: NeuralSource) -> Bool { false }
    func reset() {}
    func stop() {}
    #endif
}
