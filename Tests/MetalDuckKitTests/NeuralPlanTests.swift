import Foundation
import Testing
@testable import MetalDuckKit

@Suite struct NeuralPlanTests {
    /// A folder holding files shaped like prepared models, standing in for the user's own.
    private func preparedModels() throws -> (folder: URL, models: NeuralModels) {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("metalduck-plan-\(UUID())")
        let package = folder.appendingPathComponent("NeuralRendering.dlssmodel")
        try FileManager.default.createDirectory(at: package, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: package.appendingPathComponent("manifest.json"))
        let weights = folder.appendingPathComponent("framegen.safetensors")
        try Data([1]).write(to: weights)
        let upscaler = folder.appendingPathComponent("vsr.safetensors")
        try Data([1]).write(to: upscaler)
        return (folder, NeuralModels(rendering: package.path, frameGeneration: weights.path, superResolution: upscaler.path))
    }

    @Test func defaultsLeaveTheNeuralStagesOff() {
        let plan = NeuralPlan.make(settings: RenderSettings(), models: NeuralModels())
        #expect(plan.isIdle)
        #expect(plan.missing.isEmpty)
    }

    /// Profiles saved before the neural options existed keep MetalDuck's own pipeline.
    @Test func olderProfilesLoadWithTheNeuralOptionsOff() throws {
        let data = try JSONEncoder().encode(RenderSettings())
        var object = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
        for key in ["frameGenerationEngine", "neuralRendering", "neuralIntensity", "neuralDetail", "neuralTemporal",
                    "neuralResolution", "neuralLook", "neuralColour", "neuralSplitView", "neuralCadence",
                    "neuralTone", "neuralStructure"] {
            #expect(object.removeValue(forKey: key) != nil)
        }
        let settings = try JSONDecoder().decode(RenderSettings.self, from: JSONSerialization.data(withJSONObject: object))
        #expect(settings.frameGenerationEngine == .metalDuck)
        #expect(settings.neuralRendering == .off)
        #expect(settings.neuralIntensity == 1)
        #expect(settings.neuralTemporal)
    }

    @Test func neuralSettingsRoundTrip() throws {
        var settings = RenderSettings()
        settings.neuralRendering = .dlss5
        settings.frameGenerationEngine = .dlss
        settings.upscalingAlgorithm = .rtxVSR
        settings.neuralIntensity = 0.6
        settings.neuralTemporal = false
        let data = try JSONEncoder().encode(settings)
        #expect(try JSONDecoder().decode(RenderSettings.self, from: data) == settings)
    }

    @Test func anOptionWithoutItsFileIsLeftOutAndNamed() {
        var settings = RenderSettings()
        settings.neuralRendering = .dlss5
        settings.frameGenerationEngine = .dlss
        settings.upscalingAlgorithm = .rtxVSR
        let plan = NeuralPlan.make(settings: settings, models: NeuralModels(rendering: "/nonexistent/model.dlssmodel"))
        #expect(plan.isIdle)
        #expect(plan.missing.count == (NeuralStage.isAvailable ? 3 : 1))
    }

    @Test func eachOptionTurnsOnItsOwnStage() throws {
        guard NeuralStage.isAvailable else { return }
        let (folder, models) = try preparedModels()
        defer { try? FileManager.default.removeItem(at: folder) }

        var settings = RenderSettings()
        settings.neuralRendering = .dlss5
        settings.neuralIntensity = 0.5
        var plan = NeuralPlan.make(settings: settings, models: models)
        #expect(plan.rendering != nil && plan.frameGeneration == nil && plan.superResolution == nil)
        #expect(plan.replacesFrames && !plan.generatesFrames)
        #expect(plan.intensity == 0.5)
        #expect(plan.divisor == 2 && plan.look == "standard" && !plan.splitView)
        #expect(plan.tone == 1 && plan.structure == 1 && plan.scale == 1)
        settings.neuralTone = 0.4
        settings.neuralStructure = 0.8
        settings.neuralResolution = .double
        plan = NeuralPlan.make(settings: settings, models: models)
        #expect(plan.tone == 0.4 && plan.structure == 0.8 && plan.scale == 2 && plan.divisor == 1)
        #expect(plan.summary == "DLSS 5 at 2× size")
        settings.neuralResolution = .third
        settings.neuralLook = .cinematic
        settings.neuralSplitView = true
        plan = NeuralPlan.make(settings: settings, models: models)
        #expect(plan.divisor == 3 && plan.look == "cinematic" && plan.splitView)
        #expect(plan.summary == "DLSS 5 at 1/3 size")
        #expect(!plan.alternateFrames)
        settings.neuralCadence = .alternate
        plan = NeuralPlan.make(settings: settings, models: models)
        #expect(plan.alternateFrames)
        #expect(plan.summary == "DLSS 5 at 1/3 size, every 2nd frame")

        settings = RenderSettings()
        settings.frameGenerationEngine = .dlss
        settings.frameGenerationMode = .x3
        plan = NeuralPlan.make(settings: settings, models: models)
        #expect(plan.generatesFrames && !plan.replacesFrames)
        #expect(plan.factor == 3)

        // The engine choice does nothing while frame generation is off.
        settings.frameGenerationEnabled = false
        #expect(NeuralPlan.make(settings: settings, models: models).isIdle)

        settings = RenderSettings()
        settings.upscalingAlgorithm = .rtxVSR
        plan = NeuralPlan.make(settings: settings, models: models)
        #expect(plan.superResolution != nil && plan.replacesFrames)
        #expect(plan.summary == "RTX VSR 2×")
    }

    /// What happened on first use: the NVIDIA library was chosen instead of the model
    /// extracted from it.
    @Test func theNVIDIALibraryItselfIsRefusedWithAReason() throws {
        let dll = FileManager.default.temporaryDirectory.appendingPathComponent("nvngx_dlssnr-\(UUID()).dll")
        try Data([1]).write(to: dll)
        defer { try? FileManager.default.removeItem(at: dll) }
        for kind in NeuralModels.Kind.allCases {
            #expect(NeuralModels.url(dll.path, as: kind) == nil)
            #expect(NeuralModels.problem(with: dll.path, as: kind)?.contains("NVIDIA library") == true)
        }
    }

    @Test func eachKindOnlyTakesItsOwnShapeOfFile() throws {
        let (folder, models) = try preparedModels()
        defer { try? FileManager.default.removeItem(at: folder) }
        #expect(NeuralModels.problem(with: models.rendering, as: .rendering) == nil)
        #expect(NeuralModels.problem(with: models.frameGeneration, as: .frameGeneration) == nil)
        #expect(NeuralModels.problem(with: models.frameGeneration, as: .rendering) != nil)
        #expect(NeuralModels.problem(with: models.rendering, as: .frameGeneration) != nil)
        #expect(NeuralModels.problem(with: folder.path, as: .rendering) != nil)
        #expect(NeuralModels.problem(with: nil, as: .rendering) != nil)
    }

    @Test func unusableChoicesFallBackToPreparedModelsInTheDefaultFolder() throws {
        let (folder, prepared) = try preparedModels()
        defer { try? FileManager.default.removeItem(at: folder) }
        let chosen = NeuralModels(rendering: "/Users/someone/Downloads/nvngx_dlssnr.dll", frameGeneration: nil)
        let resolved = chosen.resolved(lookingIn: folder)
        #expect(resolved == prepared)
        // A usable choice is kept, and an empty folder changes nothing.
        #expect(prepared.resolved(lookingIn: FileManager.default.temporaryDirectory) == prepared)
        let empty = FileManager.default.temporaryDirectory.appendingPathComponent("metalduck-none-\(UUID())")
        #expect(chosen.resolved(lookingIn: empty) == chosen)
    }

    /// DLSS 5 at a window's own size would take most of a second per frame.
    @Test func neuralRenderingCapturesSmallUnlessManualSaysOtherwise() {
        var settings = RenderSettings()
        #expect(settings.requestedInput == nil)
        settings.neuralRendering = .dlss5
        // A reduced network (the default) captures inside 1080p; Full inside 720p.
        #expect(settings.neuralResolution == .half)
        #expect(settings.requestedInput == PixelSize(width: 1920, height: 1080))
        settings.neuralResolution = .full
        #expect(settings.requestedInput == PixelSize(width: 1280, height: 720))
        settings.resolutionMode = .native
        #expect(settings.requestedInput == PixelSize(width: 1280, height: 720))
        // 2× reads four times what it is given, so it is given less.
        settings.neuralResolution = .double
        #expect(settings.requestedInput == PixelSize(width: 960, height: 540))
        #expect(settings.neuralResolution.divisor == 1 && settings.neuralResolution.scale == 2)
        #expect(NeuralResolution.allCases.map(\.rawValue) == ["2×", "Full", "Half", "Third"])
        settings.resolutionMode = .manual
        settings.inputResolution = PixelSize(width: 640, height: 384)
        #expect(settings.requestedInput == PixelSize(width: 640, height: 384))
    }

    @MainActor @Test func theOverlayShowsRateAndTimeOrThatItIsWaiting() {
        var stats = NeuralStats(frameStage: "DLSS 5", generationOn: true)
        #expect(OutputViewController.neuralFrameText(stats) == "waiting")
        #expect(OutputViewController.neuralGenerationText(stats) == "waiting")
        stats.framesPerSecond = 18.64
        stats.frameMilliseconds = 53.3
        stats.generatedShownPerSecond = 30
        stats.pairMilliseconds = 9.6
        #expect(OutputViewController.neuralFrameText(stats) == "18.6 fps · 53 ms")
        #expect(OutputViewController.neuralGenerationText(stats) == "30.0 fps · 10 ms")
    }

    @Test func neuralRenderingKeepsTheScalerInside1080p() {
        var settings = RenderSettings()
        let window = PixelSize(width: 3600, height: 2264)
        #expect(settings.limitedOutput(window) == window)
        settings.neuralRendering = .dlss5
        #expect(RenderSettings.neuralInput == PixelSize(width: 1280, height: 720))
        // The window's shape is kept; the taller side meets the limit.
        #expect(settings.limitedOutput(window) == PixelSize(width: 1717, height: 1080))
        #expect(settings.limitedOutput(PixelSize(width: 3840, height: 2160)) == PixelSize(width: 1920, height: 1080))
        // Smaller pictures are left alone, and Manual is the user's call.
        #expect(settings.limitedOutput(PixelSize(width: 1280, height: 720)) == PixelSize(width: 1280, height: 720))
        settings.resolutionMode = .manual
        #expect(settings.limitedOutput(window) == window)
    }

    @Test func aFileThatWasDeletedCountsAsMissing() throws {
        let (folder, models) = try preparedModels()
        #expect(NeuralModels.url(models.frameGeneration, as: .frameGeneration) != nil)
        try FileManager.default.removeItem(at: folder)
        #expect(NeuralModels.url(models.frameGeneration, as: .frameGeneration) == nil)
        #expect(NeuralModels.url(nil, as: .frameGeneration) == nil)
        #expect(NeuralModels.url("", as: .frameGeneration) == nil)
    }
}
