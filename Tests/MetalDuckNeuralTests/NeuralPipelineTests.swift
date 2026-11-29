import CoreVideo
import DLSSMLX
import Foundation
import QuartzCore
import XCTest
@testable import MetalDuckNeural

/// Drives the pipeline with stand-in weights: random numbers in the right shapes. That
/// checks the plumbing (buffers in, buffers out, keys, sizes, order) and gives honest
/// timings, since a network costs the same whatever its weights are. It says nothing
/// about picture quality.
final class NeuralPipelineTests: XCTestCase {
    func testFrameGenerationReportsEveryInBetweenOfAPair() async throws {
        let weights = try StandIn.frameGenerationWeights()
        let collector = Collector()
        let pipeline = NeuralPipeline(
            configuration: NeuralConfiguration(frameGenerationWeights: weights, frameGenerationFactor: 3),
            onOutput: collector.add
        )
        defer { pipeline.stop() }

        for index in 0..<4 {
            let frame = try StandIn.frame(width: 640, height: 360, index: index)
            XCTAssertTrue(pipeline.submit(frame))
            if index > 0 {
                try await collector.wait(for: index) { $0.generated }
            } else {
                try await collector.wait(for: 1) { $0.ready }
            }
        }

        let generated = collector.generatedPairs
        XCTAssertEqual(generated.count, 3)
        for (index, pair) in generated.enumerated() {
            XCTAssertEqual(pair.older, Double(index))
            XCTAssertEqual(pair.newer, Double(index + 1))
            XCTAssertEqual(pair.buffers.count, 2, "3× shows two built frames between each pair")
            for buffer in pair.buffers {
                XCTAssertEqual(CVPixelBufferGetWidth(buffer), 640)
                XCTAssertEqual(CVPixelBufferGetHeight(buffer), 360)
                XCTAssertEqual(CVPixelBufferGetPixelFormatType(buffer), kCVPixelFormatType_32BGRA)
                XCTAssertNotNil(CVPixelBufferGetIOSurface(buffer))
            }
        }
        // Frame generation alone leaves the captured frames as they are.
        XCTAssertTrue(collector.frames.isEmpty)
        XCTAssertNil(collector.failure)
    }

    func testANewShotIsNotBridged() async throws {
        let weights = try StandIn.frameGenerationWeights()
        let collector = Collector()
        let pipeline = NeuralPipeline(
            configuration: NeuralConfiguration(frameGenerationWeights: weights, frameGenerationFactor: 2),
            onOutput: collector.add
        )
        defer { pipeline.stop() }

        pipeline.submit(try StandIn.frame(width: 320, height: 192, index: 0))
        try await collector.wait(for: 1) { $0.ready }
        pipeline.submit(try StandIn.frame(width: 320, height: 192, index: 1))
        try await collector.wait(for: 1) { $0.generated }
        // A cut: nothing is built between frame 1 and frame 2.
        pipeline.submit(try StandIn.frame(width: 320, height: 192, index: 2, startsNewShot: true))
        pipeline.submit(try StandIn.frame(width: 320, height: 192, index: 3))
        try await collector.wait(for: 2) { $0.generated }

        XCTAssertEqual(collector.generatedPairs.map(\.older), [0, 2])
        XCTAssertEqual(collector.generatedPairs.map(\.newer), [1, 3])
    }

    func testSuperResolutionHandsBackEveryFrameAtTwiceTheSize() async throws {
        let weights = try StandIn.superResolutionWeights()
        let collector = Collector()
        let pipeline = NeuralPipeline(
            configuration: NeuralConfiguration(superResolutionWeights: weights),
            onOutput: collector.add
        )
        defer { pipeline.stop() }

        for index in 0..<2 {
            pipeline.submit(try StandIn.frame(width: 320, height: 192, index: index))
            try await collector.wait(for: index + 1) { $0.frame }
        }

        XCTAssertEqual(collector.frames.map(\.stamp), [0, 1])
        for frame in collector.frames {
            XCTAssertEqual(CVPixelBufferGetWidth(frame.buffer), 640)
            XCTAssertEqual(CVPixelBufferGetHeight(frame.buffer), 384)
        }
        XCTAssertNil(collector.failure)
    }

    func testAnUnreadableWeightsFileStopsThePipelineWithAMessage() async throws {
        let bogus = FileManager.default.temporaryDirectory.appendingPathComponent("metalduck-bogus-\(UUID()).safetensors")
        try Data("not weights".utf8).write(to: bogus)
        defer { try? FileManager.default.removeItem(at: bogus) }
        let collector = Collector()
        let pipeline = NeuralPipeline(
            configuration: NeuralConfiguration(frameGenerationWeights: bogus),
            onOutput: collector.add
        )
        defer { pipeline.stop() }

        XCTAssertTrue(pipeline.submit(try StandIn.frame(width: 320, height: 192, index: 0)))
        try await collector.wait(for: 1) { $0.failed }
        XCTAssertNotNil(collector.failure)
        XCTAssertFalse(pipeline.isHealthy)
        XCTAssertFalse(pipeline.submit(try StandIn.frame(width: 320, height: 192, index: 1)))
    }

    func testAnIdleConfigurationTakesNoFrames() throws {
        let pipeline = NeuralPipeline(configuration: NeuralConfiguration()) { _ in }
        XCTAssertFalse(pipeline.submit(try StandIn.frame(width: 320, height: 192, index: 0)))
    }

    /// How long the frame generation network takes on this Mac. Printed, not asserted:
    /// the numbers depend on the machine and on what else the GPU is doing.
    func testFrameGenerationTimings() async throws {
        let weights = try StandIn.frameGenerationWeights()
        for (width, height, factor) in [(960, 540, 2), (960, 540, 4), (1920, 1080, 2), (1920, 1080, 4)] {
            let collector = Collector()
            let pipeline = NeuralPipeline(
                configuration: NeuralConfiguration(frameGenerationWeights: weights, frameGenerationFactor: factor),
                onOutput: collector.add
            )
            pipeline.submit(try StandIn.frame(width: width, height: height, index: 0))
            try await collector.wait(for: 1) { $0.ready }
            let runs = 12
            for index in 1...runs {
                pipeline.submit(try StandIn.frame(width: width, height: height, index: index))
                try await collector.wait(for: index) { $0.generated }
            }
            pipeline.stop()
            // The first pairs compile kernels.
            let warm = collector.generatedPairs.dropFirst(4).map(\.milliseconds).sorted()
            let median = warm[warm.count / 2]
            print(String(format: "TIMING frame generation %dx%d %d×: median %.1f ms per pair (min %.1f, max %.1f), buffers in and out included",
                         width, height, factor, median, warm.first!, warm.last!))
        }
    }

    /// The real frame generation weights, which only the user can prepare. Set
    /// METALDUCK_FG_WEIGHTS to a `framegen.safetensors` to run this. Frames 0 and 2 of a
    /// square moving 12 px a frame go in; the frame built between them is compared with
    /// the real frame 1.
    func testFrameGenerationWithTheUsersWeights() async throws {
        guard let path = ProcessInfo.processInfo.environment["METALDUCK_FG_WEIGHTS"] else {
            throw XCTSkip("Set METALDUCK_FG_WEIGHTS to a prepared framegen.safetensors to run DLSS Frame Gen")
        }
        let (width, height) = (960, 540)
        let collector = Collector()
        var configuration = NeuralConfiguration(frameGenerationWeights: URL(fileURLWithPath: path), frameGenerationFactor: 2)
        configuration.renderingModel = ProcessInfo.processInfo.environment["METALDUCK_DLSS5_MODEL"].map { URL(fileURLWithPath: $0) }
        let pipeline = NeuralPipeline(configuration: configuration, onOutput: collector.add)
        defer { pipeline.stop() }

        let pairs = 8
        for step in 0...pairs {
            pipeline.submit(try StandIn.frame(width: width, height: height, index: step * 2))
            if step == 0 {
                try await collector.wait(for: 1, timeout: 120) { $0.ready }
            } else {
                try await collector.wait(for: step, timeout: 120) { $0.generated }
            }
        }
        XCTAssertNil(collector.failure)
        let generated = collector.generatedPairs
        XCTAssertEqual(generated.count, pairs)
        let warm = generated.dropFirst(3).map(\.milliseconds).sorted()
        print(String(format: "TIMING real frame generation %dx%d 2×%@: median %.1f ms per pair",
                     width, height, configuration.renderingModel == nil ? "" : " after DLSS 5", warm[warm.count / 2]))
        if configuration.renderingModel != nil {
            let frames = collector.frames.dropFirst(3).map(\.milliseconds).sorted()
            print(String(format: "TIMING DLSS 5 %dx%d with frame generation on: median %.1f ms per frame", width, height, frames[frames.count / 2]))
            return
        }

        // Without DLSS 5 the built frame can be held against the true middle frame.
        let last = generated[pairs - 1]
        let truth = try StandIn.frame(width: width, height: height, index: pairs * 2 - 1).pixelBuffer
        let older = try StandIn.frame(width: width, height: height, index: pairs * 2 - 2).pixelBuffer
        let built = StandIn.meanDifference(last.buffers[0], truth)
        let held = StandIn.meanDifference(older, truth)
        print(String(format: "QUALITY built in-between vs true middle frame: %.3f of 255 (holding the older frame instead: %.3f)", built, held))
        XCTAssertLessThan(built, held, "the built frame should be closer to the true middle than a held frame is")
    }

    /// DLSS 5 needs a real model, which only the user can prepare. Set
    /// METALDUCK_DLSS5_MODEL to a `.dlssmodel` package to run this.
    func testNeuralRenderingWithTheUsersModel() async throws {
        guard let path = ProcessInfo.processInfo.environment["METALDUCK_DLSS5_MODEL"] else {
            throw XCTSkip("Set METALDUCK_DLSS5_MODEL to a prepared .dlssmodel package to run DLSS 5")
        }
        // METALDUCK_DLSS5_SIZES=1152x720,640x384 and METALDUCK_DLSS5_TEMPORAL=0 time other set-ups.
        let environment = ProcessInfo.processInfo.environment
        let sizes = environment["METALDUCK_DLSS5_SIZES"]?.split(separator: ",").compactMap { text -> (Int, Int)? in
            let parts = text.split(separator: "x").compactMap { Int($0) }
            return parts.count == 2 ? (parts[0], parts[1]) : nil
        } ?? [(640, 384), (1024, 576), (1280, 704)]
        let temporal = environment["METALDUCK_DLSS5_TEMPORAL"] != "0"
        let divisor = environment["METALDUCK_DLSS5_DIVISOR"].flatMap { Int($0) } ?? 1
        for (width, height) in sizes {
            let collector = Collector()
            let pipeline = NeuralPipeline(
                configuration: NeuralConfiguration(
                    renderingModel: URL(fileURLWithPath: path), temporal: temporal, renderingDivisor: divisor
                ),
                onOutput: collector.add
            )
            let runs = 16
            for index in 0..<runs {
                pipeline.submit(try StandIn.frame(width: width, height: height, index: index))
                try await collector.wait(for: index + 1, timeout: 120) { $0.frame }
            }
            pipeline.stop()
            XCTAssertNil(collector.failure)
            XCTAssertEqual(collector.frames.count, runs)
            XCTAssertEqual(CVPixelBufferGetWidth(collector.frames[0].buffer), width)
            // The network changed the picture, and not into noise or a blank.
            let source = try StandIn.frame(width: width, height: height, index: runs - 1).pixelBuffer
            let change = StandIn.meanDifference(source, collector.frames[runs - 1].buffer)
            print(String(format: "CHANGE DLSS 5 %dx%d: mean difference from the source %.2f of 255", width, height, change))
            XCTAssertGreaterThan(change, 0.05)
            XCTAssertLessThan(change, 60)
            let warm = collector.frames.dropFirst(3).map(\.milliseconds).sorted()
            print(String(format: "TIMING DLSS 5 %dx%d network 1/%d temporal %@: median %.1f ms per frame (min %.1f, max %.1f), buffers included",
                         width, height, divisor, temporal ? "on" : "off", warm[warm.count / 2], warm.first!, warm.last!))
            // With history on, every frame after the first carries the flow it was given.
            XCTAssertEqual(collector.frames.dropFirst().allSatisfy { $0.flow != nil }, temporal)
            if let flow = collector.frames.last?.flow {
                let expected = FrameTools.flowSize(width: width, height: height)
                XCTAssertEqual(CVPixelBufferGetWidth(flow.forward), expected.width)
                XCTAssertEqual(CVPixelBufferGetHeight(flow.backward), expected.height)
                XCTAssertEqual(flow.olderStamp, Double(runs - 2))
            }
            XCTAssertEqual(CVPixelBufferGetHeight(collector.frames[0].buffer), height)
        }
    }
}

// MARK: - Flow cost

import Vision

extension NeuralPipelineTests {
    /// What Vision's optical flow costs at each accuracy and size, and how far the cheaper
    /// settings' vectors are from the costliest. Printed, not asserted.
    func testOpticalFlowCost() throws {
        guard ProcessInfo.processInfo.environment["METALDUCK_FLOW_COST"] == "1" else {
            throw XCTSkip("Set METALDUCK_FLOW_COST=1 to time Vision's optical flow")
        }
        func vectors(_ older: CVPixelBuffer, _ newer: CVPixelBuffer, _ accuracy: VNGenerateOpticalFlowRequest.ComputationAccuracy) throws -> (CVPixelBuffer, Double) {
            var times: [Double] = []
            var last: CVPixelBuffer?
            for _ in 0..<8 {
                let start = CACurrentMediaTime()
                let request = VNGenerateOpticalFlowRequest(targetedCVPixelBuffer: newer)
                request.revision = VNGenerateOpticalFlowRequestRevision1
                request.computationAccuracy = accuracy
                request.outputPixelFormat = kCVPixelFormatType_TwoComponent32Float
                try VNImageRequestHandler(cvPixelBuffer: older, options: [:]).perform([request])
                last = request.results?.first?.pixelBuffer
                times.append((CACurrentMediaTime() - start) * 1000)
            }
            return (try XCTUnwrap(last), times.sorted()[times.count / 2])
        }
        func meanVector(_ buffer: CVPixelBuffer, columns: Range<Int>, rows: Range<Int>, scale: Float) -> (Float, Float) {
            CVPixelBufferLockBaseAddress(buffer, .readOnly)
            defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
            let base = CVPixelBufferGetBaseAddress(buffer)!, row = CVPixelBufferGetBytesPerRow(buffer)
            var x: Float = 0, y: Float = 0, n: Float = 0
            for r in rows { for c in columns {
                let p = (base + r * row).assumingMemoryBound(to: Float.self) + c * 2
                x += p[0]; y += p[1]; n += 1
            } }
            return (x / n * scale, y / n * scale)
        }
        // A square that moves 12 px a frame at 1600 px wide: 6 px at 800, 3.6 at 480.
        for (width, height) in [(800, 504), (640, 404), (480, 302)] {
            let scale = Float(1600) / Float(width)
            let older = try StandIn.frame(width: 1600, height: 1008, index: 4).pixelBuffer
            let newer = try StandIn.frame(width: 1600, height: 1008, index: 5).pixelBuffer
            let tools = try FrameTools()
            let a = try tools.scaled(older, width: width, height: height, sharp: false)
            let b = try tools.scaled(newer, width: width, height: height, sharp: false)
            for (name, accuracy) in [("high", VNGenerateOpticalFlowRequest.ComputationAccuracy.high), ("medium", .medium), ("low", .low)] {
                let (flow, time) = try vectors(a, b, accuracy)
                // Inside the square (it sits at x 68...116 + motion, y 40...88 at full size).
                let s = Float(width) / 1600
                let inside = meanVector(flow, columns: Int(90 * s)..<Int(108 * s), rows: Int(50 * s)..<Int(80 * s), scale: scale)
                let outside = meanVector(flow, columns: Int(900 * s)..<Int(1100 * s), rows: Int(500 * s)..<Int(700 * s), scale: scale)
                print(String(format: "FLOWCOST %dx%d %@: %.1f ms one direction; square moves %.1f,%.1f px (true 12,0), background %.2f,%.2f (true 0,0)",
                             width, height, name, time, inside.0, inside.1, outside.0, outside.1))
            }
        }
    }
}

// MARK: - Throughput

extension NeuralPipelineTests {
    /// Frames offered faster than they can be done, as a live source does: how many come
    /// back a second. Readying the next frame overlaps the network on the current one,
    /// so with history on this is higher than one over the per-frame time.
    func testNeuralRenderingThroughput() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard let path = environment["METALDUCK_DLSS5_MODEL"] else {
            throw XCTSkip("Set METALDUCK_DLSS5_MODEL to a prepared .dlssmodel package")
        }
        let divisor = environment["METALDUCK_DLSS5_DIVISOR"].flatMap { Int($0) } ?? 2
        let alternate = environment["METALDUCK_DLSS5_ALTERNATE"] == "1"
        let (width, height) = (1716, 1080)
        for temporal in [false, true] {
            let collector = Collector()
            var configuration = NeuralConfiguration(
                renderingModel: URL(fileURLWithPath: path), temporal: temporal, renderingDivisor: divisor,
                alternateFrames: alternate
            )
            configuration.frameGenerationWeights = environment["METALDUCK_FG_WEIGHTS"].map { URL(fileURLWithPath: $0) }
            let pipeline = NeuralPipeline(configuration: configuration, onOutput: collector.add)
            // Frames made ahead, so making them does not pace the offer.
            let frames = try (0..<12).map { try StandIn.frame(width: width, height: height, index: $0).pixelBuffer }
            pipeline.submit(NeuralFrame(pixelBuffer: frames[0], stamp: 0, startsNewShot: false, arrival: CACurrentMediaTime()))
            try await collector.wait(for: 1, timeout: 120) { $0.frame }
            var offered = 1
            let began = CACurrentMediaTime()
            while CACurrentMediaTime() - began < 4 {
                pipeline.submit(NeuralFrame(
                    pixelBuffer: frames[offered % frames.count], stamp: Double(offered), startsNewShot: false,
                    arrival: CACurrentMediaTime()
                ))
                offered += 1
                try await Task.sleep(nanoseconds: 8_000_000)
            }
            try await Task.sleep(nanoseconds: 300_000_000)
            pipeline.stop()
            XCTAssertNil(collector.failure)
            // Skip the first second: kernels compile and history fills.
            let done = collector.frames.filter { $0.finishedAt - began > 1 && $0.finishedAt - began <= 4 }
            let times = done.map(\.milliseconds).sorted()
            let shared = done.filter { $0.flow != nil }.count
            print(String(format: "THROUGHPUT DLSS 5 %dx%d network 1/%d%@ temporal %@%@: %.1f frames a second, median %.1f ms each, flow shared for %d of %d",
                         width, height, divisor, alternate ? " every 2nd frame" : "", temporal ? "on" : "off",
                         configuration.frameGenerationWeights == nil ? "" : " + DLSS FG",
                         Double(done.count) / 3, times.isEmpty ? 0 : times[times.count / 2], shared, done.count))
            // Results come back in the order their frames were offered.
            XCTAssertEqual(collector.frames.map(\.stamp), collector.frames.map(\.stamp).sorted())
            if temporal { XCTAssertGreaterThan(shared, done.count / 2) }
        }
    }
}

// MARK: - Picture tools

extension NeuralPipelineTests {
    /// Laying a change over the full-size capture: nothing changed gives the capture back,
    /// a uniform change is added everywhere, and Compare leaves the left half alone.
    func testCompositeAddsOnlyWhatTheNetworkChanged() throws {
        let tools = try FrameTools()
        let full = try StandIn.frame(width: 640, height: 360, index: 3).pixelBuffer
        let reduced = try tools.scaled(full, width: 320, height: 180, sharp: true)
        XCTAssertEqual(CVPixelBufferGetWidth(reduced), 320)
        XCTAssertEqual(CVPixelBufferGetHeight(reduced), 180)

        let unchanged = try tools.composite(full: full, reduced: reduced, rendered: reduced, split: false)
        XCTAssertEqual(CVPixelBufferGetWidth(unchanged), 640)
        XCTAssertEqual(StandIn.meanDifference(full, unchanged), 0, accuracy: 0.01)

        // The reduced copy 20 levels brighter in every channel.
        let brighter = try StandIn.frame(width: 320, height: 180, index: 0).pixelBuffer
        StandIn.copy(reduced, into: brighter, adding: 20)
        let lifted = try tools.composite(full: full, reduced: reduced, rendered: brighter, split: false)
        // Channels already near white clip, so the mean lands a little under 20.
        let lift = StandIn.meanDifference(full, lifted)
        XCTAssertGreaterThan(lift, 17)
        XCTAssertLessThanOrEqual(lift, 20.01)

        let compared = try tools.composite(full: full, reduced: reduced, rendered: brighter, split: true)
        XCTAssertEqual(StandIn.meanDifference(full, compared, columns: 0..<300), 0, accuracy: 0.01)
        XCTAssertGreaterThan(StandIn.meanDifference(full, compared, columns: 340..<640), 17)
    }

    func testFlowIsComputedAtTheSizeTheAppUses() throws {
        XCTAssertTrue(FrameTools.flowSize(width: 1920, height: 1080) == (800, 450))
        XCTAssertTrue(FrameTools.flowSize(width: 1145, height: 720) == (800, 502))
        XCTAssertTrue(FrameTools.flowSize(width: 640, height: 360) == (640, 360))
        let older = try StandIn.frame(width: 640, height: 360, index: 0).pixelBuffer
        let newer = try StandIn.frame(width: 640, height: 360, index: 1).pixelBuffer
        let flow = try XCTUnwrap(FrameTools.flow(older: older, newer: newer, olderStamp: 7))
        XCTAssertEqual(CVPixelBufferGetPixelFormatType(flow.forward), kCVPixelFormatType_TwoComponent16Half)
        XCTAssertNotNil(CVPixelBufferGetIOSurface(flow.forward))
        XCTAssertNotNil(CVPixelBufferGetIOSurface(flow.backward))
        XCTAssertEqual(flow.olderStamp, 7)
    }
}

// MARK: - Every other frame

extension NeuralPipelineTests {
    /// The published game render sliding sideways, through the network on every frame and
    /// on every other frame. A frame between should look like the frame the network would
    /// have made: the difference between the two is printed against how much the network
    /// changes the picture at all, and against carrying the change over without moving it.
    func testFramesBetweenFollowTheNetwork() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard let model = environment["METALDUCK_DLSS5_MODEL"], let reference = environment["METALDUCK_DLSS5_REFERENCE"] else {
            throw XCTSkip("Set METALDUCK_DLSS5_MODEL and METALDUCK_DLSS5_REFERENCE")
        }
        let source = try XCTUnwrap(CGImageSourceCreateWithURL(URL(fileURLWithPath: reference) as CFURL, nil))
        let sheet = try XCTUnwrap(CGImageSourceCreateImageAtIndex(source, 0, nil))
        let crop = try XCTUnwrap(sheet.cropping(to: CGRect(x: 0, y: 40, width: 600, height: 600)))
        // A 1200 px capture; the picture moves 10 px a frame.
        func capture(_ index: Int) throws -> CVPixelBuffer {
            try Picture.buffer(from: crop, side: 1200, shiftedBy: index * 10)
        }
        func run(alternate: Bool, temporal: Bool) async throws -> [CVPixelBuffer] {
            let collector = Collector()
            let pipeline = NeuralPipeline(
                configuration: NeuralConfiguration(
                    renderingModel: URL(fileURLWithPath: model), temporal: temporal,
                    renderingDivisor: 2, alternateFrames: alternate
                ),
                onOutput: collector.add
            )
            defer { pipeline.stop() }
            for index in 0..<6 {
                pipeline.submit(NeuralFrame(pixelBuffer: try capture(index), stamp: Double(index), startsNewShot: false, arrival: CACurrentMediaTime()))
                try await collector.wait(for: index + 1, timeout: 120) { $0.frame }
            }
            XCTAssertNil(collector.failure)
            return collector.frames.map(\.buffer)
        }
        for temporal in [false, true] {
            let every = try await run(alternate: false, temporal: temporal)
            let alternate = try await run(alternate: true, temporal: temporal)
            // Frames 1, 3 and 5 are the ones between. Frame 5's change, had it not been moved,
            // would be frame 4's laid over frame 5's capture.
            let tools = try FrameTools()
            var between: [Double] = [], onNetwork: [Double] = [], effect: [Double] = []
            for index in 1..<6 {
                let difference = StandIn.meanDifference(every[index], alternate[index], columns: 100..<1100)
                if index % 2 == 1 { between.append(difference) } else { onNetwork.append(difference) }
                effect.append(StandIn.meanDifference(try capture(index), every[index], columns: 100..<1100))
            }
            let reduced4 = try tools.scaled(try capture(4), width: 600, height: 600, sharp: true)
            let rendered4 = try tools.scaled(every[4], width: 600, height: 600, sharp: true)
            let unmoved = try tools.composite(full: try capture(5), reduced: reduced4, rendered: rendered4, split: false)
            print(String(format: "BETWEEN temporal %@: frames between differ from the network's own by %.2f of 255 (network frames: %.2f); the network changes the picture by %.2f; carried over without moving: %.2f",
                         temporal ? "on" : "off", between.reduce(0, +) / Double(between.count),
                         onNetwork.reduce(0, +) / Double(max(onNetwork.count, 1)),
                         effect.reduce(0, +) / Double(effect.count),
                         StandIn.meanDifference(every[5], unmoved, columns: 100..<1100)))
            if let output = environment["METALDUCK_DLSS5_OUTPUT"] {
                try Picture.write(every[5], to: URL(fileURLWithPath: output).appendingPathComponent("between-\(temporal ? "t" : "s")-every.png"))
                try Picture.write(alternate[5], to: URL(fileURLWithPath: output).appendingPathComponent("between-\(temporal ? "t" : "s")-alternate.png"))
            }
            // A frame between is much closer to the network's frame than the network's
            // change is large.
            XCTAssertLessThan(between.max() ?? 0, (effect.min() ?? 0) * 0.6)
        }
    }
}

// MARK: - Reference picture

import CoreGraphics
import ImageIO
import UniformTypeIdentifiers

extension NeuralPipelineTests {
    /// Runs DLSS 5 on a real game render and writes what comes out, to judge the effect by
    /// eye and against MLX-DLSS's own published result. METALDUCK_DLSS5_REFERENCE is its
    /// docs/assets/neural-rendering-control.png: three 600×600 panels under a 40 px title
    /// strip (input, their output at defaults, their output at scale 2 and detail 2).
    func testNeuralRenderingAgainstThePublishedPicture() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard let model = environment["METALDUCK_DLSS5_MODEL"], let reference = environment["METALDUCK_DLSS5_REFERENCE"],
              let output = environment["METALDUCK_DLSS5_OUTPUT"] else {
            throw XCTSkip("Set METALDUCK_DLSS5_MODEL, METALDUCK_DLSS5_REFERENCE and METALDUCK_DLSS5_OUTPUT")
        }
        let source = try XCTUnwrap(CGImageSourceCreateWithURL(URL(fileURLWithPath: reference) as CFURL, nil))
        let sheet = try XCTUnwrap(CGImageSourceCreateImageAtIndex(source, 0, nil))
        // `enlarged` stands in for a capture that many times the panel's size, so a
        // reduced network still reads 600×600.
        func panel(_ index: Int, enlarged: Int = 1) throws -> CVPixelBuffer {
            let crop = try XCTUnwrap(sheet.cropping(to: CGRect(x: index * 600, y: 40, width: 600, height: 600)))
            return try Picture.buffer(from: crop, side: 600 * enlarged)
        }
        let input = try panel(0)
        let published = try panel(1)

        // Tone and structure strengths, and the 2× enlarged network, on their own.
        for (name, tone, structure, scale, detail) in [
            ("tone0", Float(0), Float(1), Float(1), Float(1)), ("structure0", 1, 0, 1, 1),
            ("tone0.5", 0.5, 1, 1, 1), ("structure0.5", 1, 0.5, 1, 1),
            ("tone0.5-detail2", 0.5, 1, 1, 2), ("scale2", 1, 1, 2, 1), ("scale2-detail2", 1, 1, 2, 2),
        ] {
            let collector = Collector()
            let pipeline = NeuralPipeline(
                configuration: NeuralConfiguration(
                    renderingModel: URL(fileURLWithPath: model), renderingDetail: detail, temporal: false,
                    renderingTone: tone, renderingStructure: structure, renderingScale: scale
                ),
                onOutput: collector.add
            )
            pipeline.submit(NeuralFrame(pixelBuffer: try panel(0), stamp: 0, startsNewShot: false, arrival: CACurrentMediaTime()))
            try await collector.wait(for: 1, timeout: 180) { $0.frame }
            pipeline.submit(NeuralFrame(pixelBuffer: try panel(0), stamp: 1, startsNewShot: false, arrival: CACurrentMediaTime()))
            try await collector.wait(for: 2, timeout: 180) { $0.frame }
            pipeline.stop()
            XCTAssertNil(collector.failure)
            let result = try XCTUnwrap(collector.frames.last)
            try Picture.write(result.buffer, to: URL(fileURLWithPath: output).appendingPathComponent("dlss5-\(name).png"))
            print(String(format: "REFERENCE %@: differs from the capture by %.2f of 255, %.0f ms warm",
                         name, StandIn.meanDifference(input, result.buffer), result.milliseconds))
        }

        let variants: [(String, Float, Float, Bool, Int, String, Bool)] = [
            ("defaults", 1, 1, false, 1, "standard", false),
            ("strongest", 2, 4, false, 1, "standard", false),
            ("defaults-temporal", 1, 1, true, 1, "standard", false),
            ("half", 1, 1, false, 2, "standard", false),
            ("third", 1, 1, false, 3, "standard", false),
            ("half-split", 1, 1, false, 2, "standard", true),
            ("natural", 1, 1, false, 1, "natural", false),
            ("cinematic", 1, 1, false, 1, "cinematic", false),
            ("neutral", 1, 1, false, 1, "neutral", false),
        ]
        for (name, intensity, detail, temporal, divisor, look, split) in variants {
            let collector = Collector()
            let pipeline = NeuralPipeline(
                configuration: NeuralConfiguration(
                    renderingModel: URL(fileURLWithPath: model),
                    renderingIntensity: intensity, renderingDetail: detail, temporal: temporal,
                    renderingDivisor: divisor, renderingLook: look, splitView: split
                ),
                onOutput: collector.add
            )
            // The same still picture a few times over: with history on, later frames lean on it.
            let frames = temporal ? 4 : 1
            for index in 0..<frames {
                pipeline.submit(NeuralFrame(pixelBuffer: try panel(0, enlarged: divisor), stamp: Double(index), startsNewShot: false, arrival: CACurrentMediaTime()))
                try await collector.wait(for: index + 1, timeout: 120) { $0.frame }
            }
            pipeline.stop()
            let result = try XCTUnwrap(collector.frames.last).buffer
            try Picture.write(result, to: URL(fileURLWithPath: output).appendingPathComponent("dlss5-\(name).png"))
            XCTAssertEqual(CVPixelBufferGetWidth(result), 600 * divisor)
            let capture = try panel(0, enlarged: divisor)
            print(String(format: "REFERENCE %@: %d px capture, differs from it by %.2f of 255",
                         name, 600 * divisor, StandIn.meanDifference(capture, result)))
            _ = published
        }
        try Picture.write(input, to: URL(fileURLWithPath: output).appendingPathComponent("dlss5-input.png"))
    }
}

private enum Picture {
    static func buffer(from image: CGImage, side: Int, shiftedBy shift: Int = 0) throws -> CVPixelBuffer {
        var buffer: CVPixelBuffer?
        CVPixelBufferCreate(kCFAllocatorDefault, side, side, kCVPixelFormatType_32BGRA, [
            kCVPixelBufferIOSurfacePropertiesKey: [:], kCVPixelBufferMetalCompatibilityKey: true,
        ] as CFDictionary, &buffer)
        let pixels = try XCTUnwrap(buffer)
        CVPixelBufferLockBaseAddress(pixels, [])
        defer { CVPixelBufferUnlockBaseAddress(pixels, []) }
        let context = try XCTUnwrap(CGContext(
            data: CVPixelBufferGetBaseAddress(pixels), width: side, height: side,
            bitsPerComponent: 8, bytesPerRow: CVPixelBufferGetBytesPerRow(pixels),
            space: CGColorSpace(name: CGColorSpace.sRGB)!,
            bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue
        ))
        context.interpolationQuality = .high
        if shift != 0 {
            // The picture's own edge colour behind it, so the uncovered strip is not black.
            context.draw(image, in: CGRect(x: 0, y: 0, width: side, height: side))
        }
        context.draw(image, in: CGRect(x: shift, y: 0, width: side, height: side))
        return pixels
    }

    static func write(_ buffer: CVPixelBuffer, to url: URL) throws {
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        let context = try XCTUnwrap(CGContext(
            data: CVPixelBufferGetBaseAddress(buffer), width: CVPixelBufferGetWidth(buffer), height: CVPixelBufferGetHeight(buffer),
            bitsPerComponent: 8, bytesPerRow: CVPixelBufferGetBytesPerRow(buffer),
            space: CGColorSpace(name: CGColorSpace.sRGB)!,
            bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue
        ))
        let image = try XCTUnwrap(context.makeImage())
        let destination = try XCTUnwrap(CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(destination, image, nil)
        XCTAssertTrue(CGImageDestinationFinalize(destination))
    }
}

// MARK: - Support

private final class Collector: @unchecked Sendable {
    struct Counts {
        var ready = 0, frame = 0, generated = 0, failed = 0
    }
    struct Pair {
        let buffers: [CVPixelBuffer]
        let older: Double
        let newer: Double
        let milliseconds: Double
    }
    struct Frame {
        let buffer: CVPixelBuffer
        let stamp: Double
        let milliseconds: Double
        let flow: NeuralFlow?
        var finishedAt = CACurrentMediaTime()
    }

    private let lock = NSLock()
    private var counts = Counts()
    private var pairs: [Pair] = []
    private var shown: [Frame] = []
    private var message: String?

    var generatedPairs: [Pair] { lock.withLock { pairs } }
    var frames: [Frame] { lock.withLock { shown } }
    var failure: String? { lock.withLock { message } }

    var add: @Sendable (NeuralOutput) -> Void {
        { [self] output in
            lock.lock()
            defer { lock.unlock() }
            switch output {
            case .ready:
                counts.ready += 1
            case .frame(let buffer, let source, let milliseconds, let flow):
                counts.frame += 1
                shown.append(Frame(buffer: buffer, stamp: source.stamp, milliseconds: milliseconds, flow: flow))
            case .generated(let buffers, let older, let newer, let milliseconds):
                counts.generated += 1
                pairs.append(Pair(buffers: buffers, older: older, newer: newer, milliseconds: milliseconds))
            case .failed(let text):
                counts.failed += 1
                message = text
            }
        }
    }

    func wait(for count: Int, timeout: Double = 60, _ value: (Counts) -> Int) async throws {
        let deadline = CACurrentMediaTime() + timeout
        while CACurrentMediaTime() < deadline {
            let (reached, failed) = lock.withLock { (value(counts) >= count, counts.failed > 0 && value(counts) < count) }
            if reached { return }
            if failed, value(Counts(failed: 1)) == 0 {
                throw XCTSkip("pipeline failed: \(failure ?? "?")")
            }
            try await Task.sleep(nanoseconds: 2_000_000)
        }
        XCTFail("timed out waiting for output \(count); failure: \(failure ?? "none")")
        throw CancellationError()
    }
}

private enum StandIn {
    /// A BGRA frame on an IOSurface: a gradient with a square that moves 12 px a frame.
    static func frame(width: Int, height: Int, index: Int, startsNewShot: Bool = false) throws -> NeuralFrame {
        var buffer: CVPixelBuffer?
        let status = CVPixelBufferCreate(kCFAllocatorDefault, width, height, kCVPixelFormatType_32BGRA, [
            kCVPixelBufferIOSurfacePropertiesKey: [:],
            kCVPixelBufferMetalCompatibilityKey: true,
        ] as CFDictionary, &buffer)
        guard status == kCVReturnSuccess, let buffer else { throw XCTSkip("could not make a pixel buffer") }
        CVPixelBufferLockBaseAddress(buffer, [])
        let rowBytes = CVPixelBufferGetBytesPerRow(buffer)
        let base = CVPixelBufferGetBaseAddress(buffer)!.assumingMemoryBound(to: UInt8.self)
        let squareX = 20 + index * 12
        for y in 0..<height {
            for x in 0..<width {
                let inside = x >= squareX && x < squareX + 48 && y >= 40 && y < 88
                let pixel = base + y * rowBytes + x * 4
                pixel[0] = inside ? 30 : UInt8(x * 255 / width)
                pixel[1] = inside ? 220 : UInt8(y * 255 / height)
                pixel[2] = inside ? 240 : 90
                pixel[3] = 255
            }
        }
        CVPixelBufferUnlockBaseAddress(buffer, [])
        return NeuralFrame(
            pixelBuffer: buffer, stamp: Double(index), startsNewShot: startsNewShot, arrival: CACurrentMediaTime()
        )
    }

    /// Mean absolute difference per colour channel, 0...255.
    /// `source` copied into `destination` with `amount` added to each colour channel.
    static func copy(_ source: CVPixelBuffer, into destination: CVPixelBuffer, adding amount: Int) {
        CVPixelBufferLockBaseAddress(source, .readOnly)
        CVPixelBufferLockBaseAddress(destination, [])
        defer {
            CVPixelBufferUnlockBaseAddress(destination, [])
            CVPixelBufferUnlockBaseAddress(source, .readOnly)
        }
        let width = CVPixelBufferGetWidth(source), height = CVPixelBufferGetHeight(source)
        let from = CVPixelBufferGetBaseAddress(source)!.assumingMemoryBound(to: UInt8.self)
        let to = CVPixelBufferGetBaseAddress(destination)!.assumingMemoryBound(to: UInt8.self)
        let fromRow = CVPixelBufferGetBytesPerRow(source), toRow = CVPixelBufferGetBytesPerRow(destination)
        for y in 0..<height {
            for x in 0..<width {
                for c in 0..<3 {
                    to[y * toRow + x * 4 + c] = UInt8(min(255, Int(from[y * fromRow + x * 4 + c]) + amount))
                }
                to[y * toRow + x * 4 + 3] = 255
            }
        }
    }

    static func meanDifference(_ a: CVPixelBuffer, _ b: CVPixelBuffer) -> Double {
        meanDifference(a, b, columns: 0..<CVPixelBufferGetWidth(a))
    }

    static func meanDifference(_ a: CVPixelBuffer, _ b: CVPixelBuffer, columns: Range<Int>) -> Double {
        CVPixelBufferLockBaseAddress(a, .readOnly)
        CVPixelBufferLockBaseAddress(b, .readOnly)
        defer {
            CVPixelBufferUnlockBaseAddress(a, .readOnly)
            CVPixelBufferUnlockBaseAddress(b, .readOnly)
        }
        let width = CVPixelBufferGetWidth(a), height = CVPixelBufferGetHeight(a)
        let pa = CVPixelBufferGetBaseAddress(a)!.assumingMemoryBound(to: UInt8.self)
        let pb = CVPixelBufferGetBaseAddress(b)!.assumingMemoryBound(to: UInt8.self)
        let ra = CVPixelBufferGetBytesPerRow(a), rb = CVPixelBufferGetBytesPerRow(b)
        var total = 0
        for y in 0..<height {
            for x in columns {
                for c in 0..<3 {
                    total += abs(Int(pa[y * ra + x * 4 + c]) - Int(pb[y * rb + x * 4 + c]))
                }
            }
        }
        _ = width
        return Double(total) / Double(columns.count * height * 3)
    }

    static func frameGenerationWeights() throws -> URL {
        var shapes: [(String, [Int])] = []
        var layers: [(String, Int, Int)] = [
            ("block0.stem0", 32, 16), ("block0.stem1", 32, 32), ("block0.stem2", 64, 32),
            ("block1.stem0", 16, 18), ("block1.stem1", 32, 16),
        ]
        for i in 0..<8 { layers += [("block0.res\(i)", 64, 64), ("block1.res\(i)", 32, 32)] }
        for i in 0..<3 { layers += [("block0.bot0.head\(i)", 32, 64), ("block1.bot0.head\(i)", 16, 32)] }
        layers += [("block0.bot1", 8, 32), ("block1.bot1", 8, 16)]
        for (name, output, input) in layers {
            shapes.append(("\(name).weight", [output, input, 3, 3]))
            shapes.append(("\(name).bias", [output]))
        }
        XCTAssertEqual(Set(shapes.map(\.0)), Set(FrameGenerator.tensorNames))
        return try write(shapes, name: "framegen")
    }

    static func superResolutionWeights() throws -> URL {
        try write(VideoSuperResolver.weightShapes.sorted { $0.key < $1.key }.map { ($0.key, $0.value) }, name: "vsr")
    }

    /// A safetensors file of small random float16 values in the given shapes.
    private static func write(_ tensors: [(String, [Int])], name: String) throws -> URL {
        var header: [String: Any] = [:]
        var body = Data()
        var state: UInt64 = 0x9E37_79B9_7F4A_7C15
        for (tensorName, shape) in tensors {
            let count = shape.reduce(1, *)
            let fanIn = Float(shape.dropFirst().reduce(1, *))
            let start = body.count
            var values = [Float16](repeating: 0, count: count)
            for index in 0..<count {
                state = state &* 6364136223846793005 &+ 1442695040888963407
                let unit = Float(state >> 40) / Float(1 << 24) - 0.5
                values[index] = Float16(unit * 0.1 / max(fanIn, 1).squareRoot())
            }
            values.withUnsafeBytes { body.append(contentsOf: $0) }
            header[tensorName] = ["dtype": "F16", "shape": shape, "data_offsets": [start, body.count]]
        }
        var json = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        while json.count % 8 != 0 { json.append(0x20) }
        var file = Data()
        withUnsafeBytes(of: UInt64(json.count).littleEndian) { file.append(contentsOf: $0) }
        file.append(json)
        file.append(body)
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("metalduck-standin-\(name)-\(ProcessInfo.processInfo.processIdentifier).safetensors")
        try file.write(to: url)
        return url
    }
}
